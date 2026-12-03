"""Ground an observation interface in one public record, then replay it on the prefix."""
import re

from . import targeted
from .authoring import exact_keys, field_pointer, validate_target
from .expressions import Unobserved, canonical, evaluate
from .patch_wire import clauses


BEFORE = {"initial", "initial_observation", "before", "input", "pre_state", "state_before"}
ACTION = {"action", "submitted", "command", "decision"}
RESULT = {"after", "feedback", "observation", "result", "reward", "post_state", "state_after"}
END = {"terminal", "outcome", "final", "end"}


def phase(path):
    head = path.split(".")[1].lower()
    if head in BEFORE:
        return "before"
    if head in ACTION:
        return "action"
    if head in RESULT:
        return "result"
    if head.split("_")[0] in END:
        return "close"
    return None


def usable(path, field):
    key = path.split(".")[-1].lower()
    return (len(field["types"]) == 1 and field["types"][0] != "null" and key != "id"
            and not key.endswith("_id") and key not in ("step", "step_number"))


def catalog(episode):
    raw = targeted.field_catalog(episode)
    shared = {p: f for p, f in raw[None].items() if "." in p and usable(p, f)}
    catalogs = []
    for scope, events in raw.items():
        if scope is None:
            continue
        fields = {p: f for p, f in events.items() if "." in p and usable(p, f)}
        if any(phase(p) in ("action", "before") for p in fields):
            catalogs.append((scope, fields))
    if not catalogs and any(phase(p) == "result" for p in shared):
        catalogs.append((None, shared))
    for scope, fields in catalogs:
        actions = [p for p in fields if phase(p) == "action" and fields[p]["types"] != ["object"]]
        results = [p for p in fields if phase(p) == "result"]
        leaves = [p for p in results if fields[p]["types"] != ["object"]]
        inputs = {p: f for p, f in shared.items() if phase(p) == "before" and p.count(".") <= 2}
        inputs.update({p: fields[p] for p in fields if phase(p) == "before" or p in actions})
        if scope:
            for p in leaves:
                if fields[p]["types"] == ["array"]:
                    inputs[p.replace("$event.", "$past.", 1)] = {
                        "types": ["array"], "example": "Ordered earlier recorded values; empty at the first action."}
        close = [p for p, f in shared.items() if phase(p) == "close" and f["types"] != ["object"]]
        plans = {}
        def add(mode, output, verdict=None, before=None, item=None, success=None, first=False):
            unit = "first_successful_per_argument" if first else "per_argument" if item else mode
            label = " ".join(x for x in (unit, output, verdict, item) if x)
            plans[label] = dict(mode=mode, observed=output, verdict=verdict, before=before,
                                item=item, success=success, first=first)
        flags = [p for p in leaves if fields[p]["types"] == ["boolean"]]
        execution = next((p for p in flags if p.split(".")[-1] in ("ok", "executed", "succeeded")), None)
        for p in leaves:
            after_key = p.split(".")[1]
            if after_key in ("after", "post_state", "state_after"):
                prior = next((q for q in inputs if q.split(".")[0] == p.split(".")[0]
                              and q.split(".")[1] in BEFORE and q.split(".")[2:] == p.split(".")[2:]
                              and inputs[q]["types"] == fields[p]["types"]), None)
                if prior:
                    add("transition", p, before=prior)
            key = p.split(".")[-1].lower()
            if p in flags and (key in ("correct", "accepted", "verdict", "grade", "judgment", "judgement")
                               or (len(leaves) == 1 and p != execution)) and actions:
                for a in actions:
                    add("graded", a, verdict=p)
                continue
            add("direct", p)
            if fields[p]["types"] == ["number"] and execution and key in ("reward", "points", "score"):
                for a in actions:
                    if a.count(".") > 2:
                        add("direct", p, item=a, success=execution, first=True)
                        add("direct", p, item=a, success=execution)
        paired = {name: plan for name, plan in plans.items() if plan["before"]}
        if paired:
            plans = paired
        else:
            plans = dict(sorted(plans.items(), key=lambda entry: (not bool(entry[1]["item"]), entry[0])))
        if not plans or not inputs:
            continue
        filters = {}
        records = evaluate(scope, {"episode": episode}) if scope else [episode]
        for p in actions:
            if p.count(".") > 2 or p.split(".")[-1] not in ("tool", "name", "kind", "type", "op", "command"):
                continue
            for record in records:
                try:
                    value = evaluate(p, {"event": record, "episode": episode})
                except Unobserved:
                    continue
                filters[p + " = " + canonical(value)] = ["eq", p, ["literal", value]]
        # Sparse measurements remain selectable as auxiliary signals. Prefer a primary
        # outcome available on every eligible action when such an outcome exists.
        def covers(plan):
            rows = (r for r in records if not plan["item"] or present(plan["item"], r))
            return all(present(plan["verdict"] or plan["observed"], r) for r in rows)
        dense = {name: plan for name, plan in plans.items() if covers(plan)}
        if dense:
            plans = dense
        yield dict(scope=scope, fields=fields, inputs=inputs, actions=actions, leaves=leaves, close=close,
                   plans=plans, filters=filters, records=records)


def array(values, low, high):
    return {"type": "array", "minItems": low, "maxItems": high, "items": {"enum": list(values)}}


def options(c, excerpts, objective):
    props = {"plan": {"enum": list(c["plans"])}, "inputs": array(c["inputs"], 1, 5),
             "local_signals": array(c["leaves"], 0, 5), "basis": {"enum": list(excerpts)}}
    if c["close"]:
        props["episode_signals"] = array(c["close"], 1, 4)
    if objective is None:
        props["question"] = targeted.TEXT
    return targeted.obj(props)


def distinct(values, choices):
    if len(set(values)) != len(values) or not set(values) <= set(choices):
        raise ValueError("Select distinct entries from the catalog")


def compile_selection(selection, c, contract, objective, number):
    excerpts = clauses(contract)
    exact_keys(selection, options(c, excerpts, objective)["required"])
    plan = c["plans"][selection["plan"]]
    paths, output, verdict = list(selection["inputs"]), plan["observed"], plan["verdict"]
    paths = list(dict.fromkeys(paths))
    distinct(paths, c["inputs"])
    local = list(dict.fromkeys(selection["local_signals"]))
    terminal = list(dict.fromkeys(selection.get("episode_signals", [])))
    distinct(local, c["leaves"])
    distinct(terminal, c["close"])
    if not paths or len(paths) > 5 or not c["inputs"].keys() >= set(paths):
        raise ValueError("Select one to five available pre-decision fields")
    if any(q.startswith(p + ".") for p in paths for q in paths):
        raise ValueError("Select the complete input or its components once")
    if any(p == output or output.startswith(p + ".") for p in paths):
        raise ValueError("The answer cannot be an input")
    if plan["mode"] == "graded" and any(p in c["actions"] for p in paths):
        raise ValueError("Use the facts available before the submitted answer")
    if plan["item"] and plan["item"] not in paths:
        paths.append(plan["item"])
    if plan["before"] and plan["before"] not in paths:
        paths.append(plan["before"])
    if plan["mode"] != "graded" and len(c["actions"]) == 1 and c["actions"][0] not in paths:
        paths.append(c["actions"][0])
    if plan["mode"] != "graded" and c["actions"] and not set(c["actions"]).intersection(paths):
        raise ValueError("Bind the actual action or its relevant argument as an input")
    histories = [p for p in c["inputs"] if p.startswith("$past.")]
    if (len(c["actions"]) == 1 and plan["mode"] == "direct" and len(c["records"]) > 1
            and histories and not any(p.startswith("$past.") for p in paths)
            and not any(p.startswith("$event.") and phase(p) == "before" for p in paths)):
        if len(histories) == 1:
            paths.extend(histories)
        else:
            raise ValueError("The action has a changing prior state. Select a $past measurement alongside the initial state.")
    if any(p.startswith("$past.") for p in paths):
        # A history starts empty even when the episode starts with a nonempty state.
        # Preserve that recorded state alongside the selected projections.
        for p in c["inputs"]:
            if p.startswith("$episode.") and p.count(".") == 1 and phase(p) == "before" and p not in paths:
                paths.append(p)
    if plan["before"] and c["actions"]:
        variable_args = [p for p in c["actions"] if len({canonical(evaluate(p, {"event": r}))
                         for r in c["records"] if present(p, r)}) > 1]
        if variable_args and not set(variable_args).intersection(paths):
            raise ValueError("Bind the changing action argument: " + ", ".join(variable_args))
    if not any(phase(p) == "before" or p.startswith("$past.") for p in paths) and any(
            phase(p) == "before" for p in c["inputs"]):
        raise ValueError("Include the pre-decision state that can change the answer")
    names = {}
    for path in paths:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", path.split(".")[-1])
        if path.startswith("$past."):
            name = "prior_" + name
        if not name[0].isalpha() or name in names:
            name = "input_" + str(len(names) + 1)
        names[name] = path
    target = validate_target({"question": objective or selection["question"], "unit": "event" if c["scope"] else "episode",
                              "feedback": plan["mode"], "inputs": {k: {"type": c["inputs"][p]["types"][0],
                              "description": p} for k, p in names.items()},
                              "output": {"type": c["fields"][output]["types"][0], "description": output}})
    reader = {"id": f"r{number}", "question": targeted.PRIMARY, "basis": excerpts[selection["basis"]],
              "context": names, "observed": output}
    if c["scope"]:
        reader["each"] = c["scope"]
    guards = []
    # Scope optional action arguments by the recorded command discriminator.
    for path in sorted(set(paths + [output]).intersection(c["actions"])):
        present_rows = [present(path, r) for r in c["records"]]
        if all(present_rows):
            continue
        for guard in c["filters"].values():
            if [evaluate(guard, {"event": r}) if present(guard[1], r) else False for r in c["records"]] == present_rows:
                if guard not in guards:
                    guards.append(guard)
                break
    if plan["success"]:
        guards.append(plan["success"])
    if guards:
        reader["when"] = guards[0]
        for guard in guards[1:]:
            reader["when"] = ["and", reader["when"], guard]
    if plan["first"]:
        reader["first_by"] = plan["item"]
    if verdict:
        reader["relation"] = ["if", verdict, "eq", "ne"]
    signals = {"each": c["scope"], "local": list(dict.fromkeys([verdict or output, *local])),
               "episode": terminal}
    if plan["before"]:
        signals["transition_input"] = next(k for k, p in names.items() if p == plan["before"])
    return target, reader, signals


def present(path, record):
    try:
        evaluate(path, {"event": record, "episode": record})
        return True
    except Unobserved:
        return False


INSTRUCTION = """Choose a plan that measures the public objective on real ordered records. A graded plan pairs a submitted answer with its correctness verdict. A transition pairs a changing state with the effective action argument and the resulting state. If a score reveals a property only on the first successful call for an argument, choose first_successful_per_argument. Per_argument includes repeated successful calls. Direct records the measured outcome (for example the operation status), without translating execution success into answer correctness. Select sufficient pre-decision inputs: prefer the complete task object, the varying action argument, and for stateful operations both the initial stock and prior inventory snapshots. $past contains earlier measurements only. For graded answers use the task input alone. Preserve related local measurements (for example the updated collection) under local_signals and final task or submission grades under episode_signals. Episode feedback stays at episode close. Cite the clause that explicitly explains what the measured feedback means."""


def discover(config, state, episode, frozen=None, previous_error=None, existing=()):
    profile = getattr(config, "bench_prompt", None)
    objective = frozen["question"] if frozen else profile.objective if profile else None
    excerpts = clauses(state.contract)
    error = "No supported public decision and result fields in this record"
    for c in catalog(episode):
        data = {"objective": objective, "clauses": excerpts, "iterator": c["scope"], "input_fields": c["inputs"],
                "plans": list(c["plans"]), "local_fields": {p: c["fields"][p] for p in c["leaves"]},
                "episode_fields": c["close"], "diagnostic": previous_error,
                "signal_guidance": "Use action-specific categorical outcomes for operations. Prefer these to a cumulative progress score. Keep measurements of resulting state as supporting evidence.",
                "ordered_samples": [dict(index=i, record=canonical(c["records"][i])[:2100])
                                    for i in sorted({0, len(c["records"])//2, len(c["records"])-1})]}
        if len(c["plans"]) > 1:
            instruction = ("Choose one primary observation plan to learn the public objective. First identify what "
                "a solver must learn, then choose the most specific evidence about it. For transition rules select "
                "the changing task state. For scores that reveal a property, use the eligible occurrence "
                "specified by the public scoring rule. When explaining why actions succeed or fail, choose the "
                "categorical outcome that distinguishes the possible results of the attempt. A countdown, "
                "a cumulative progress score and a generic execution flag provide weaker evidence. Other measurements "
                "can be retained separately. Return just the plan name.")
            plan_schema = targeted.obj({"plan": {"enum": list(c["plans"])}})
            def choose(answer):
                exact_keys(answer, ("plan",))
                if answer["plan"] not in c["plans"]:
                    raise ValueError("Choose a plan from the trace catalog")
                return answer["plan"]
            chosen, error = targeted.request(config, episode["id"], "signal", instruction, data, plan_schema, choose)
            if not chosen:
                continue
            c["plans"] = {chosen: c["plans"][chosen]}
            data["plans"] = [chosen]
        schema = options(c, excerpts, objective)
        def check(selection):
            target, reader, signals = compile_selection(selection, c, state.contract, objective, len(state.readers)+1)
            patch = {"readers": [reader]}
            if frozen:
                if target != frozen:
                    raise ValueError("The replacement must preserve the established input and output interface")
            else:
                patch["questions"] = [{"id": targeted.PRIMARY, "question": target["question"], "target": target}]
            _, rows = state.apply(episode, patch)
            fresh = [o for o in rows[targeted.PRIMARY]["evidence"] if o["episode_id"] == episode["id"]
                     and o["source"].startswith(episode["id"] + "/" + reader["id"] + "/")]
            if c["scope"] is None:
                fresh = [o for o in rows[targeted.PRIMARY]["evidence"] if o["source"] == episode["id"] + "/" + reader["id"]]
            if not any((o["iterator"], o["event_index"]) not in existing for o in fresh):
                raise ValueError("This selection yields no new replayable evidence in the supplied record")
            if target["feedback"] == "graded":
                confirmed = {}
                for o in rows[targeted.PRIMARY]["evidence"]:
                    if o["relation"] == "eq":
                        confirmed.setdefault(canonical(o["context"]), set()).add(canonical(o["value"]))
                if any(len(values) > 1 for values in confirmed.values()):
                    raise ValueError("The same decision has multiple supposedly exact submitted answers. Check the verdict and context.")
            if any(g["source"].startswith(episode["id"] + "/" + reader["id"] + "/") for g in rows[targeted.PRIMARY]["gaps"]):
                raise ValueError("A selected field is missing on eligible actions. Bind the matching action type or choose a consistently present field.")
            return target, patch, signals
        result, error = targeted.request(config, episode["id"], "acquisition", INSTRUCTION, data, schema, check)
        if result:
            return result, None
    return None, error


def feedback_frames(episode, signals):
    def frame(scope, index, paths, event):
        values = {}
        for path in paths:
            try:
                value = evaluate(path, {"episode": episode, "event": event})
            except Unobserved:
                continue
            parts = path.split(".")[1:]
            if path.startswith("$event."):
                parts = signals["each"].split(".")[1:] + [index] + parts
            values[field_pointer(("episode", *parts))] = value
        result = {"episode_id": episode["id"], "scope": scope, "event_index": index, "fields": values}
        if scope == "event" and isinstance(event, dict):
            result["action"] = {k: v for k, v in event.items() if k in ACTION}
        return result
    if signals["each"]:
        try:
            events = evaluate(signals["each"], {"episode": episode})
        except Unobserved:
            events = []
        if isinstance(events, list):
            for i, event in enumerate(events):
                yield frame("event", i, signals["local"], event)
    else:
        yield frame("episode", None, signals["local"], None)
    if signals["episode"]:
        yield frame("episode_close", None, signals["episode"], None)
