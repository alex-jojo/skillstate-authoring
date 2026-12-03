"""Target-first authoring from a public solver interface and visible training records."""
import json
import re

from . import grid_edits
from .authoring import TARGET_TYPES, exact_keys, validate_target
from .expressions import Unobserved, canonical, evaluate, json_type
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
        messages = [{"role": "system", "content": instruction},
                    {"role": "user", "content": canonical(data)}]
        if feedback:
            messages.append({"role": "user", "content": feedback})
        audit = {"episode": episode_id, "stage": stage, "attempt": attempt, "accepted": False,
                 "thinking_requested": getattr(config, "thinking", False)}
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


def infer_target(config, contract):
    field = {"type": {"enum": TARGET_TYPES}, "description": TEXT}
    schema = obj({"question": TEXT, "unit": {"enum": ["event", "episode"]},
                  "inputs": {"type": "array", "items": obj({"name": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_-]{0,39}$"}, **field}),
                             "minItems": 1, "maxItems": 5}, "output": obj(field),
                  "feedback": {"enum": ["direct", "transition", "graded"]}})
    def check(proposal):
        inputs = {i["name"]: {"description": i["description"], "type": i["type"]} for i in proposal["inputs"]}
        if len(inputs) != len(proposal["inputs"]):
            raise ValueError("Input names must be distinct")
        return validate_target({**proposal, "inputs": inputs})
    target, error = request(config, None, "target", "Specify the solver's decision unit, pre-decision inputs and "
                            "required output using only the public task. A trajectory reward is a target only if the "
                            "solver must predict that reward. Use graded for verdicts on a submitted answer.",
                            {"public_task": contract}, schema, check)
    if error:
        raise ValueError(f"Could not freeze a prediction target from the public task: {error}")
    return target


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
        if "boolean" not in fields[verdict]["types"] or verdict in inputs.values() or verdict == observed:
            raise ValueError("Use a separate Boolean grading verdict")
        reader["relation"] = ["if", verdict, "eq", "ne"]
    return {"readers": [reader]}


def coverage(state, row, target):
    seen = {key: set() for key in state.episodes}
    for o in row["evidence"]:
        seen[o["episode_id"]].add((o["iterator"], o["event_index"]))
    scopes = {r.get("each") for r in state.readers.values() if r["question"] == PRIMARY}
    result = {}
    for key, episode in state.episodes.items():
        expected = 1 if target["unit"] == "episode" else None
        for scope in scopes - {None}:
            try:
                events = evaluate(scope, {"episode": episode})
            except Unobserved:
                continue
            if isinstance(events, list):
                expected = (expected or 0) + len(events)
        count = len(seen[key])
        status = "covered" if count and count == expected else "partial" if count else "pending"
        result[key] = {"status": status, "observed": count, "expected": expected}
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


def propose_edits(config, state, episode, row, layout, summary):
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


def propose_rule(config, state, episode, target, row):
    if target["feedback"] == "transition" and target["output"]["type"] == "string":
        layout = grid_edits.public_layout(state.contract)
        if layout:
            summary = grid_edits.observations(layout, row["evidence"])
            if summary:
                return propose_edits(config, state, episode, row, layout, summary)
    # Reuse the writer's bounded prediction grammar, narrowing references to actual bindings.
    _, original = packet({"contract": state.contract, "new_episode": episode, "questions": [], "readers": []})
    defs = {k: v for k, v in original["$defs"].items() if k.startswith("pred")}
    defs["pred0"]["anyOf"][0] = {"enum": ["$context." + name for name in row["bindings"]]}
    expr = {"$ref": "#/$defs/pred3"}
    schema = {"anyOf": [obj({"op": {"enum": ["predict"]}, "predict": expr}),
                        obj({"op": {"enum": ["retain"]}})], "$defs": defs}
    samples = row["evidence"]
    data = {"target": target, "contract": state.contract, "bindings": list(row["bindings"]),
            "observations": samples[:2] + samples[-3:] if len(samples) > 5 else samples,
            "current_predictions": [c["predict"] for c in row["live"][:4]]}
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


def advance(config, state, episode, target, last_error):
    patch = {}
    if PRIMARY not in state.questions:
        patch["questions"] = [{"id": PRIMARY, "question": target["question"], "target": target}]
    state, checked = state.apply(episode, patch)
    progress = coverage(state, checked[PRIMARY], target)
    waiting = [k for k, item in progress.items() if item["status"] != "covered"]
    action = "reused"
    if waiting:
        key = episode["id"] if episode["id"] in waiting else waiting[0]
        change, error = select_reader(config, state, state.episodes[key], target, last_error, checked[PRIMARY]["evidence"])
        if change:
            state, checked = state.apply(episode, change)
            patch.update(change)
            progress = coverage(state, checked[PRIMARY], target)
            action, last_error = "acquired", None
        else:
            action, last_error = "deferred", error
    rule_error = None
    if checked[PRIMARY]["evidence"] and not getattr(config, "evidence_only", False):
        change, rule_error = propose_rule(config, state, episode, target, checked[PRIMARY])
        if change:
            state, checked = state.apply(episode, change)
            patch.update(change)
    return patch, state, checked, {"reader_action": action, "coverage": progress, "reader_error": last_error,
                                   "rule_error": rule_error}
