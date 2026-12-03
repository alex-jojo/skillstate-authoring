"""Target-first authoring from a public solver interface and visible training records."""
import hashlib
import json
import re

from . import grid_edits
from .authoring import decision_units, exact_keys
from .expressions import Unobserved, canonical, describe, evaluate, json_type
from .patch_wire import clauses, packet
from .thinking_patch import complete_structured
from .vllm_client import complete


TEXT = {"type": "string", "pattern": r"^[^\r\n]{1,180}$"}
PRIMARY = "target"


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def request(config, episode_id, stage, instruction, data, schema, check):
    """Retry semantic errors locally; transport failures leave the round resumable."""
    feedback = ""
    for attempt in range(1, 4):
        profile = getattr(config, "bench_prompt", None)
        system = profile.system if profile else instruction
        user = canonical(data)
        if profile:
            user = (f"Intermediate {stage} step in producing the requested Skill. {instruction}\n"
                    f"Return the structured result for this step.\n\n{user}")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if feedback:
            messages.append({"role": "user", "content": feedback})
        audit = {"episode": episode_id, "stage": stage, "attempt": attempt, "accepted": False,
                 "thinking_requested": getattr(config, "thinking", False)}
        if stage == "membership_rule":
            audit["member"] = data["member"]
        if profile:
            audit["system_prompt_sha256"] = hashlib.sha256(messages[0]["content"].encode("utf-8")).hexdigest()
        try:
            if getattr(config, "thinking", False):
                response = complete_structured(config.endpoint.rstrip("/"), config.model, messages, schema, attempt)
                audit["thinking_metadata"] = response["thinking_metadata"]
            else:
                fmt = {"type": "json_schema", "json_schema": {"name": stage, "schema": schema}}
                response = complete(config.endpoint.rstrip("/"), config.model, messages, 2048, fmt, attempt)
            choice = response["choices"][0]
            audit.update(model=response["model"], response_id=response.get("id"), finish_reason=choice["finish_reason"],
                         reasoning_chars=len((choice["message"].get("reasoning_content") or "").strip()), usage=response.get("usage"))
            if response["model"] != config.model:
                raise RuntimeError("Endpoint changed model")
            if choice["finish_reason"] != "stop":
                raise ValueError("Incomplete structured output")
            proposal = json.loads(choice["message"]["content"])
            audit["proposal"] = proposal
            result = check(proposal)
            audit["accepted"] = True
            return result, None
        except (ValueError, KeyError, TypeError) as exc:
            audit["error"] = str(exc)
            feedback = f"Repair the {stage} selection. {exc}. Previous selection: {canonical(audit.get('proposal'))[:1200]}"
        finally:
            with (config.out / "calls.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(canonical(audit) + "\n")
    return None, feedback


def field_catalog(episode):
    """Keep paths local to their actual list. Show types and bounded example values."""
    scopes = {None: {}}
    def walk(value, path, fields, episode_level):
        row = fields.setdefault(path, {"types": [], "example": canonical(value)[:96]})
        kind = json_type(value)
        if kind not in row["types"]:
            row["types"].append(kind)
        if isinstance(value, dict):
            for key, child in value.items():
                if re.fullmatch(r"[A-Za-z0-9_-]+", key):
                    walk(child, path + "." + key, fields, episode_level)
        elif episode_level and isinstance(value, list):
            events = scopes.setdefault(path, {})
            for event in value:
                walk(event, "$event", events, False)
    walk(episode, "$episode", scopes[None], True)
    return scopes


def reader_options(target, episode, contract):
    catalog = field_catalog(episode)
    excerpts = clauses(contract)
    choices, schemas = {}, []
    for scope, event_fields in catalog.items():
        if (scope is None) != (target["unit"] == "episode") or not event_fields:
            continue
        fields = {**catalog[None], **event_fields}
        paths = [p for p in fields if p not in ("$episode", "$episode.id")]
        outputs = [p for p in paths if scope is None or p.startswith("$event")]
        if not outputs:
            continue
        enums = {"enum": paths}
        props = {"each": {"enum": [scope]}, "inputs": obj({name: enums for name in target["inputs"]}),
                 "observed": {"enum": outputs}, "basis": {"enum": list(excerpts)}}
        if target["feedback"] == "graded":
            verdicts = [p for p in paths if "boolean" in fields[p]["types"]]
            if not verdicts:
                continue
            props["verdict"] = {"enum": verdicts}
        schemas.append(obj(props))
        choices[scope] = fields
    data = {"target": target, "contract_clauses": excerpts,
            "catalog": [{"each": s, "fields": f} for s, f in choices.items()]}
    return choices, data, {"anyOf": schemas}


def reader_patch(selection, choices, target, contract, number):
    required = ["each", "inputs", "observed", "basis"]
    if target["feedback"] == "graded":
        required.append("verdict")
    exact_keys(selection, required)
    fields = choices[selection["each"]]
    inputs, observed = selection["inputs"], selection["observed"]
    exact_keys(inputs, target["inputs"])
    if selection["each"] is not None and not observed.startswith("$event"):
        raise ValueError("The target needs a result from the selected event")
    for name, path in [*inputs.items(), (None, observed)]:
        spec = target["output"] if name is None else target["inputs"][name]
        if spec["type"] not in fields[path]["types"]:
            raise ValueError(f"{path} has type {fields[path]['types']}; expected {spec['type']} for {name or 'output'}")
        if name and selection["each"] and spec.get("scope") == "unit" and not path.startswith("$event."):
            raise ValueError(f"{name} must be read from the current decision unit")
        if name and spec.get("scope") == "episode" and not path.startswith("$episode."):
            raise ValueError(f"{name} must be read from the episode")
        parts = set(path.lower().split(".")[1:])
        if name and parts.intersection({"after", "feedback", "outcome", "terminal_reward"}):
            raise ValueError(f"{name} must be available before the decision: {path}")
        if name is None and target["feedback"] == "transition" and parts.intersection({"before", "action", "previous"}):
            raise ValueError(f"Select the resulting state after the action: {path}")
    reader = {"id": f"r{number}", "question": PRIMARY, "basis": clauses(contract)[selection["basis"]],
              "context": inputs, "observed": observed}
    if selection["each"] is not None:
        reader["each"] = selection["each"]
    if target["feedback"] == "graded":
        verdict = selection["verdict"]
        if selection["each"] is not None and not verdict.startswith("$event."):
            raise ValueError("An episode verdict cannot grade every event. Select the verdict recorded on this action.")
        if "boolean" not in fields[verdict]["types"] or verdict in inputs.values() or verdict == observed:
            raise ValueError("Use a separate Boolean grading verdict")
        reader["relation"] = ["if", verdict, "eq", "ne"]
    return {"readers": [reader]}


def coverage(state, row, target):
    seen = {key: set() for key in state.episodes}
    for o in row["evidence"]:
        seen[o["episode_id"]].add((o["iterator"], o["event_index"]))
    readers = [r for r in state.readers.values() if r["question"] == PRIMARY]
    result = {}
    for key, episode in state.episodes.items():
        expected = 1 if target["unit"] == "episode" else None
        eligible = set()
        total = {}
        for reader in readers:
            scope = reader.get("each")
            if scope is None:
                continue
            try:
                events = evaluate(scope, {"episode": episode})
                if not isinstance(events, list):
                    continue
                total[scope] = len(events)
                eligible.update((scope, i-1) for i, _, _ in decision_units(reader, episode))
            except Unobserved:
                continue
        if total:
            expected = len(eligible)
        count = len(seen[key])
        status = "covered" if count and count == expected else "out_of_scope" if total and not expected else "partial" if count else "pending"
        result[key] = {"status": status, "observed": count, "expected": expected}
        if total:
            result[key]["total_events"] = sum(total.values())
    return result


def select_reader(config, state, episode, target, previous_error, existing):
    choices, data, schema = reader_options(target, episode, state.contract)
    if not choices:
        return {}, "No selectable fields for this decision unit"
    data["last_diagnostic"] = previous_error
    def check(selection):
        patch = reader_patch(selection, choices, target, state.contract, len(state.readers) + 1)
        if any({k: v for k, v in r.items() if k not in ("id", "basis")} ==
               {k: v for k, v in patch["readers"][0].items() if k not in ("id", "basis")}
               for r in state.readers.values()):
            raise ValueError("This field selection is already in use")
        _, checked = state.apply(episode, patch)
        reader_id = patch["readers"][0]["id"]
        row = checked[PRIMARY]
        if row["reader_health"][reader_id]["status"] != "active":
            raise ValueError("No recorded target observations")
        def units(evidence):
            return {(o["iterator"], o["event_index"]) for o in evidence if o["episode_id"] == episode["id"]}
        if not units(row["evidence"]) - units(existing):
            raise ValueError("Selection adds no uncovered decision units in this episode")
        return patch
    patch, error = request(config, episode["id"], "reader", "Select real fields for the fixed public prediction target. "
                           "Use the state immediately before this decision and the action actually requested. Select "
                           "the measured answer at the same decision, not a goal, verdict or final reward. Copy paths "
                           "from one catalog. Cite the applicable public clause ID. Return the selection only.",
                           data, schema, check)
    return patch or {}, error


def propose_edits(config, state, episode, row, layout, summary, goal=None):
    board_key, button_key, records, missing = summary
    if missing:
        return {}, "Waiting for in-bounds examples of every conditional edit: " + canonical(missing)
    if any(isinstance(c["predict"], list) and c["predict"][0] == "grid_edits"
           and len(c["matches"]) == len(row["evidence"]) for c in row["live"]):
        return {}, None
    schema = obj({"group_by": {"enum": ["all_buttons", "glyph"]},
                  "condition": {"enum": ["unconditional", "original_clicked_bit"]}})
    data = {"public_layout": layout, "public_contract": state.contract, "edit_observations": records,
            "available_choices": {k: v["enum"] for k, v in schema["properties"].items()}}
    if goal:
        data["skill_goal"] = goal

    def check(selection):
        exact_keys(selection, ("group_by", "condition"))
        program = grid_edits.fit_edits(layout, records, selection["group_by"], selection["condition"])
        grid_edits.validate_program(program)
        for o in row["evidence"]:
            board, button = o["context"][board_key], o["context"][button_key]
            predicted = grid_edits.execute(board, button, program)
            if predicted != o["value"]:
                index = layout["buttons"].index(button)
                edits = grid_edits.offsets(layout, index)
                expected = [off for off, i in edits.items() if o["value"][i] != board[i]]
                got = [off for off, i in edits.items() if predicted[i] != board[i]]
                raise ValueError(f"{o['source']}: {button}, glyph {layout['groups'][index]}, old bit "
                                 f"{board[index]}. Recorded flips {expected}, your in-bounds flips {got}")
        expr = ["grid_edits", "$context." + board_key, "$context." + button_key, ["literal", program]]
        patch = {"candidates": [{"question": PRIMARY, "predict": expr}]}
        state.apply(episode, patch)
        return patch

    patch, error = request(config, episode["id"], "procedure",
                           "Author a reusable procedure for the public grid. Decide which examples should share "
                           "an edit rule: pool all buttons or pool by glyph; use the same rule for both bits "
                           "or branch on the original clicked bit. Choose the simplest arrangement compatible "
                           "with the measured edits. Offsets are row,column displacements from the button, "
                           "with clipping at the edge. The fitter fills each operation from in-bounds evidence "
                           "and reports conflicting examples. Return the grouping and condition only.",
                           data, schema, check)
    return patch or {}, error


def propose_rule(config, state, episode, target, row, goal=None):
    if target["feedback"] == "transition" and target["output"]["type"] == "string":
        layout = grid_edits.public_layout(state.contract)
        if layout:
            summary = grid_edits.observations(layout, row["evidence"], row.get("transition_input"))
            if summary:
                return propose_edits(config, state, episode, row, layout, summary, goal)
    # Reuse the writer's bounded prediction grammar, narrowing references to actual bindings.
    _, original = packet({"contract": state.contract, "new_episode": episode, "questions": [], "readers": []})
    defs = {k: v for k, v in original["$defs"].items() if k.startswith("pred")}
    defs["pred0"]["anyOf"][0] = {"enum": ["$context." + name for name in row["bindings"]]}
    expr = {"$ref": "#/$defs/pred3"}
    if goal:
        if target["feedback"] == "direct" and target["output"]["type"] == "number":
            return {}, "A numeric measurement needs an interpretation licensed by the skill goal."
        return scoped_rule(config, state, episode, target, row, goal, defs, expr)
    schema = {"anyOf": [obj({"op": {"enum": ["predict"]}, "predict": expr}),
                        obj({"op": {"enum": ["retain"]}})], "$defs": defs}
    samples = row["evidence"]
    data = {"target": target, "contract": state.contract, "bindings": list(row["bindings"]),
            "observations": samples[:2] + samples[-3:] if len(samples) > 5 else samples,
            "current_predictions": [c["predict"] for c in row["live"][:4]]}
    if "feedback_frames" in row:
        data["feedback_by_owner"] = row["feedback_frames"]
    def check(proposal):
        if proposal == {"op": "retain"}:
            return {}
        exact_keys(proposal, ("op", "predict"))
        if proposal["op"] != "predict":
            raise ValueError("Choose predict or retain")
        patch = {"candidates": [{"question": PRIMARY, "predict": proposal["predict"]}]}
        _, checked = state.apply(episode, patch)
        if not any(c["matches"] and canonical(c["predict"]) == canonical(proposal["predict"])
                   for c in checked[PRIMARY]["live"]):
            raise ValueError("This prediction has no positive support or contradicts a recorded target answer")
        return patch
    patch, error = request(config, episode["id"], "rule", "Predict the fixed public output using only bound "
                           "$context inputs and JSON expressions (if, eq, contains, at, plus, minus, swap, list). "
                           "The observations are verified training examples. Choose retain if no rule is supported.",
                           data, schema, check)
    return patch or {}, error


def scoped_rule(config, state, episode, interface, row, goal, defs, expr):
    """Ask for a local operational rule; its consequence and applicability must replay together."""
    from .authoring import candidate_id
    grouped = {}
    for o in row["evidence"]:
        key = canonical([o["relation"], o["value"]])
        grouped.setdefault(key, []).append(o)
    examples = []
    buckets = [bucket if len(bucket)<=4 else bucket[:2]+bucket[-2:] for bucket in grouped.values()]
    remaining_chars = 26000
    for i in range(4):
        for bucket in buckets:
            if i >= len(bucket):
                continue
            o = bucket[i]
            sample = {"source":o["source"],"inputs":{k:canonical(v)[:1100] for k,v in o["context"].items()},
                      "observed":o["value"],"relation":o["relation"]}
            size = len(canonical(sample))
            if size <= remaining_chars:
                examples.append(sample)
                remaining_chars -= size
    schema = {"anyOf":[obj({"op":{"enum":["local_rule"]},"applies_when":expr,"consequence":expr}),
                       obj({"op":{"enum":["unresolved"]},"missing_evidence":TEXT})], "$defs":defs}
    data = {"skill_goal":goal, "feedback_semantics":interface["feedback"], "evidence_field":interface["output"],
            "bindings":list(row["bindings"]),"contrasting_examples":examples,
            "outcome_counts":{k:len(v) for k,v in grouped.items()},
            "established_rules":[{"when":c["when"],"consequence":c["predict"]} for c in row["live"]]}
    def check(p):
        if p.get("op")=="unresolved":
            exact_keys(p,("op","missing_evidence"))
            return {},p["missing_evidence"]
        exact_keys(p,("op","applies_when","consequence"))
        candidate = {"question":PRIMARY,"when":p["applies_when"],"predict":p["consequence"]}
        patch = {"candidates":[candidate]}
        _, checked = state.apply(episode,patch)
        key = candidate_id(PRIMARY,candidate["when"],candidate["predict"])
        if not any(candidate_id(PRIMARY,c["when"],c["predict"])==key and c["matches"] for c in checked[PRIMARY]["live"]):
            raise ValueError("The scoped rule lacks a positive witness or contradicts a historical case.")
        return patch,None
    answer,error = request(config,episode["id"],"local_rule",
        "Advance the requested operational skill. Propose a reusable condition and its supported decision or "
        "action consequence. Use the verified outcome as a test of the claim. Compare positive and contrary "
        "cases. Scope the rule to where it applies using bound inputs; partial applicability is welcome. "
        "If the records do not distinguish alternatives, identify the missing evidence.",
        data,schema,check)
    return answer if answer is not None else ({},error)


def render_local(goal, interface, row):
    lines = ["# "+goal["objective"], "", "## Supported local rules", ""]
    for c in row["live"]:
        if not c["matches"]:
            continue
        condition = "For the observed cases" if c["when"] is True else "When "+describe(c["when"])
        outcome = describe(c["predict"])
        action = ("choose "+outcome if interface["feedback"]=="graded" else
                  f"expect {interface['output']['description']} to be {outcome}")
        refs = list(dict.fromkeys([c["matches"][0],c["matches"][-1]]))
        lines.append(f"- {condition}, {action}. Evidence: {', '.join(refs)}.")
    lines.extend(["","Cases outside the verified conditions remain unresolved."])
    return "\n".join(lines)+"\n"


def write_procedure(config, goal, skill, report, state, episode):
    """Let the final writing step select public instructions; verified decisions stay executable."""
    if any(not check["matches"] for check in report.get("terminal_checks",[])):
        return {"steps":[],"diagnostic":"Conflicting whole-submission evidence"}
    public = {k:v for k,v in clauses(state.contract).items() if not v.startswith("#")
              and not re.search(r"\b(skill|markdown|trajectory|trajectories|cite)\b",v,re.I)}
    if not public:
        return {"steps":[],"diagnostic":None}
    plan = report.get("plan")
    actions = set()
    if plan and report.get("labels"):
        reader = state.readers[plan["reader"]]
        for ep in state.episodes.values():
            try:
                events = evaluate(plan["each"], {"episode":ep})
            except Unobserved:
                continue
            for event in events:
                try:
                    evaluate(reader["first_by"], {"episode":ep,"event":event})
                    name = evaluate(plan["action"], {"episode":ep,"event":event})
                except Unobserved:
                    continue
                if isinstance(name,str):
                    actions.add(name)
        closing = plan["closing_value"]
        # Only operative clauses can be inserted into a solver-facing procedure.
        # The chronology comes from the verified action/closing binding.
        tools = actions | {closing}
        action_clauses = {
            k:v for k,v in public.items() if any(re.search(r"\b"+re.escape(a)+r"\b",v,re.I) for a in tools)
        }
        place = {k:v for k,v in action_clauses.items() if any(re.search(r"\b"+re.escape(a)+r"\b",v,re.I)
                                                               for a in actions)}
        finish = {k:v for k,v in action_clauses.items() if re.search(r"\b"+re.escape(closing)+r"\b",v,re.I)}
        if place and finish:
            def signatures(options, names):
                return {k:v for k,v in options.items() if any(re.search(r"\b"+re.escape(a)+r"\(",v,re.I)
                                                               for a in names)} or options
            place, finish = signatures(place, actions), signatures(finish, [closing])
            schema = obj({"selection_instruction":{"enum":list(place)}, "completion_instruction":{"enum":list(finish)}})
            def compose(p):
                selection = place[p["selection_instruction"]]
                completion = finish[p["completion_instruction"]]
                def command(name, clause):
                    match = re.search(r"\b"+re.escape(name)+r"\([^()\n]*\)",clause,re.I)
                    return match[0] if match else name
                chosen = sorted(a for a in actions if re.search(r"\b"+re.escape(a)+r"\b",selection,re.I))
                if len(chosen)!=1:
                    raise ValueError("Select an instruction that identifies one operation for placing a member.")
                final_name = command(closing,completion)
                quantity = plan["quantity_basis"]
                if re.search(r"\b"+re.escape(closing)+r"\b",quantity,re.I):
                    last_step = re.sub(r"\b"+re.escape(closing)+r"\b(?:\(\))?",lambda _: "`"+final_name+"`",
                                       quantity,count=1,flags=re.I)
                else:
                    last_step = quantity + f" Submit using `{final_name}`."
                return ["Read the current attributes and evaluate each member's inclusion condition.",
                        f"For each included member, use `{command(chosen[0],selection)}` once with its identifier.",
                        last_step]
            steps,error = request(config,episode["id"],"write_skill",
                "Finalize the requested skill using the verified per-member entries and their evidence. "
                "Select the public instruction for the operation that adds a member and the instruction for the "
                "operation that submits the completed collection. Prefer exact tool signatures. The writer combines "
                "your selections with the verified table and the public quantity requirement in execution order.",
                {"skill_goal":goal,"verified_draft":skill,"selection_clauses":place,"completion_clauses":finish},
                schema,compose)
            return {"steps":steps or [],"diagnostic":error}
    schema = obj({"procedure_clauses":{"type":"array","items":{"enum":list(public)},"minItems":0,"maxItems":6}})
    def check(p):
        exact_keys(p,("procedure_clauses",))
        steps = list(dict.fromkeys(public[k].lstrip("- ") for k in p["procedure_clauses"]))
        return steps
    steps,error = request(config,episode["id"],"write_skill",
        "Finalize the English Markdown skill requested by the public author instructions. The verified entries "
        "and their citations are already in the draft. Select public operational clauses in execution order to "
        "complete its procedure, including exact tool names, quantities and completion conditions where applicable. "
        "Select no clauses if the goal or existing draft needs no additional procedure.",
        {"skill_goal":goal,"verified_draft":skill,"public_clauses":public,"actions":sorted(actions)},schema,check)
    return {"steps":steps or [],"diagnostic":error}


def advance(config, state, episode, target, last_error, initial_patch=None, signals=None, goal=None, induction=None):
    patch = dict(initial_patch or {})
    if PRIMARY not in state.questions:
        patch["questions"] = [{"id": PRIMARY, "question": target["question"], "target": target}]
    state, checked = state.apply(episode, patch)
    progress = coverage(state, checked[PRIMARY], target)
    waiting = [k for k, item in progress.items() if item["status"] in ("partial", "pending")]
    action = "acquired" if initial_patch else "reused"
    if waiting and not initial_patch:
        key = episode["id"] if episode["id"] in waiting else waiting[0]
        if signals is None:
            change, error = select_reader(config, state, state.episodes[key], target, last_error, checked[PRIMARY]["evidence"])
        else:
            from .acquisition import discover
            existing = {(o["iterator"], o["event_index"]) for o in checked[PRIMARY]["evidence"] if o["episode_id"] == key}
            result, error = discover(config, state, state.episodes[key], target, last_error, existing)
            change = result[1] if result else {}
            if result and result[2] not in signals:
                signals = [*signals, result[2]]
        if change:
            state, checked = state.apply(episode, change)
            patch.update(change)
            progress = coverage(state, checked[PRIMARY], target)
            action, last_error = "acquired", None
        else:
            action, last_error = "deferred", error
    rule_error = None
    if checked[PRIMARY]["evidence"] and not getattr(config, "evidence_only", False):
        row = checked[PRIMARY]
        if signals:
            from .acquisition import feedback_frames
            row = {**row, "feedback_frames": [frame for signal in signals for frame in feedback_frames(episode, signal)]}
            row["transition_input"] = signals[0].get("transition_input")
        from . import membership
        previous = induction or {}
        plan = previous.get("plan")
        if goal and not plan:
            plan, rule_error = membership.interpret(config, state, episode, goal)
        if plan:
            try:
                induction = membership.update(config,state,episode,row,goal,plan,previous)
                rule_error = induction.get("diagnostic")
            except (Unobserved, ValueError) as exc:
                # Withdraw earlier exports when new records invalidate the interpretation.
                induction = {"plan":plan, "diagnostic":str(exc), "rules":{}}
                rule_error = str(exc)
            change = {}
        else:
            change, rule_error = propose_rule(config, state, episode, target, row, goal)
        if change:
            state, checked = state.apply(episode, change)
            patch.update(change)
    return patch, state, checked, {"reader_action": action, "coverage": progress, "reader_error": last_error,
                                   "rule_error": rule_error, **({"signals": signals} if signals is not None else {}),
                                   **({"induction":induction} if induction else {})}
