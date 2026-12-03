"""Evidence-backed Skill authoring. The learner has no benchmark imports or case dispatch."""
from copy import deepcopy
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import re

from .grid_edits import describe_program
from .expressions import (OperandTypeError, Unobserved, boolean_functions, canonical, describe, evaluate,
                          evidence_paths, field_path, json_type, project_field, truth, validate)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def exact_keys(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(required) | set(optional):
        raise ValueError(f"Expected fields {required} with optional fields {optional}")


TARGET_TYPES = ["string", "boolean", "number", "array", "object"]


def validate_target(target):
    exact_keys(target, ("question", "unit", "inputs", "output", "feedback"))
    if not isinstance(target["question"], str) or not target["question"].strip() or len(target["question"].splitlines()) != 1:
        raise ValueError("Supply one operational prediction question")
    if target["unit"] not in ("episode", "event") or target["feedback"] not in ("direct", "transition", "graded"):
        raise ValueError("Unknown decision unit or feedback semantics")
    if not isinstance(target["inputs"], dict) or not target["inputs"]:
        raise ValueError("Specify the inputs available to the solver")
    for name in target["inputs"]:
        identifier(name)
    for name, spec in [*target["inputs"].items(), (None, target["output"])]:
        exact_keys(spec, ("type", "description"), ("pattern", "enum", "scope") if name else ("pattern", "enum"))
        if "scope" in spec and spec["scope"] not in ("unit", "episode"):
            raise ValueError("An input scope must be unit or episode")
        if spec["type"] not in TARGET_TYPES or not isinstance(spec["description"], str) or not spec["description"].strip():
            raise ValueError("Each field needs its public type and meaning")
        if "pattern" in spec:
            if spec["type"] != "string":
                raise ValueError("Only string fields take a pattern")
            re.compile(spec["pattern"])
        if "enum" in spec and (not isinstance(spec["enum"], list) or not spec["enum"]):
            raise ValueError("enum must list allowed values")
    return target


def matches_spec(value, spec):
    return (json_type(value) == spec["type"] and
            ("pattern" not in spec or re.fullmatch(spec["pattern"], value) is not None) and
            ("enum" not in spec or canonical(value) in {canonical(v) for v in spec["enum"]}))


def bind(mapping, key, value):
    if key in mapping and canonical(mapping[key]) != canonical(value):
        raise ValueError(f"Conflicting definitions for {key}")
    mapping[key] = value


def require_basis(obj, contract):
    quote = obj["basis"]
    if not isinstance(quote, str) or not quote.strip() or quote not in contract:
        raise ValueError("basis must quote the supplied public contract verbatim")


def candidate_id(question, guard, prediction):
    return hashlib.sha256(canonical([question, guard, prediction]).encode()).hexdigest()[:20]


def compare(prediction, observation):
    """An excluded value rules out a candidate; avoiding that value alone is inconclusive."""
    value = canonical(prediction)
    if observation["relation"] == "ne":
        return "conflict" if value == canonical(observation["value"]) else "undecided"
    if observation["relation"] == "one_of":
        allowed = {canonical(v) for v in observation["value"]}
        if value not in allowed:
            return "conflict"
        return "match" if len(allowed) == 1 else "undecided"
    return "match" if value == canonical(observation["value"]) else "conflict"


def record_paths(expressions, reader, env=None, index=None):
    """Resolve claim inputs to episode fields. Iterating a list alone supplies no claim."""
    paths = set()
    for expr in expressions:
        for path in evidence_paths(expr, env):
            root, *keys = path
            if root == "episode":
                paths.add(path)
            elif "each" in reader and root in ("event", "previous"):
                if index is None:
                    paths.update(evidence_paths(reader["each"]))
                    continue
                position = index - (2 if root == "previous" else 1)
                if position >= 0:
                    access = project_field(reader["each"], position)
                    for key in keys:
                        access = project_field(access, key)
                    paths.update(evidence_paths(access, env))
    return {path for path in paths if len(path) > 1 and path[:2] != ("episode", "id")}


def claim_expressions(reader):
    return [reader.get("when", True), reader.get("relation", "eq"), reader["observed"]]


def field_pointer(path):
    return "/" + "/".join(str(key).replace("~", "~0").replace("/", "~1") for key in path[1:])


def observation_fields(reader, env, index, relation):
    fields = record_paths(claim_expressions(reader), reader, env, index)
    direct_inputs = (expr for expr in reader["context"].values() if field_path(expr))
    inputs = record_paths(direct_inputs, reader, env, index)
    episode = env["episode"]
    if "input" in episode and "submitted" in episode:
        # A proposed answer and the input to that proposal are available before grading.
        inputs.update({("episode", "input"), ("episode", "submitted")})
        feedback = episode.get("feedback")
        if (field_path(reader["observed"]) == ("episode", "submitted")
                and isinstance(feedback, dict) and "correct" in feedback):
            if ("episode", "feedback", "correct") not in fields:
                raise Unobserved("The submitted answer needs its recorded feedback.correct verdict")
            correct = feedback["correct"]
            if type(correct) is not bool or relation != ("eq" if correct else "ne"):
                raise Unobserved("The observation relation disagrees with the submission verdict")
    for path in fields:
        if all(path[:len(key)] != key for key in inputs):
            return sorted(field_pointer(field) for field in fields)
    raise Unobserved("No recorded field outside the pre-decision context supports this observation")


def decision_units(reader, episode, events=None):
    if events is None:
        events = evaluate(reader["each"], {"episode": episode}, check_types=True) if "each" in reader else [None]
    if not isinstance(events, list):
        raise OperandTypeError("each must select a list")
    seen, uncertain = set(), set()
    for index, event in enumerate(events, 1):
        env = {"episode": episode, "event": event, "previous": events[index - 2] if index > 1 else None}
        try:
            eligible = truth(evaluate(reader.get("when", True), env, check_types=True))
            if eligible and "first_by" in reader:
                key = canonical(evaluate(reader["first_by"], env))
                eligible = key not in seen
                seen.add(key)
                if eligible and key in uncertain:
                    raise Unobserved("An earlier occurrence has unknown eligibility")
        except Unobserved as exc:
            if "first_by" in reader:
                try:
                    uncertain.add(canonical(evaluate(reader["first_by"], env)))
                except Unobserved:
                    pass
            yield index, env, exc
            continue
        if eligible:
            yield index, env, None


def observe(reader, episode, counts=None):
    if counts is None:
        counts = Counter()
    evidence, gaps = [], []
    base = f"{episode['id']}/{reader['id']}"
    try:
        events = evaluate(reader["each"], {"episode": episode}, check_types=True) if "each" in reader else [None]
        if not isinstance(events, list):
            raise OperandTypeError("each must select a list")
    except Unobserved as exc:
        return [], [{"source": base, "stage": "each", "reason": str(exc), "type_error": isinstance(exc, OperandTypeError)}]
    counts["selected"] += len(events)
    for index, env, guard_error in decision_units(reader, episode, events):
        source = f"{base}/{index}" if "each" in reader else base
        stage = "when"
        try:
            if guard_error:
                raise guard_error
            counts["guard_matches"] += 1
            stage = "context"
            context, input_fields = {}, {}
            for key, expr in reader["context"].items():
                if isinstance(expr, str) and expr.startswith("$past."):
                    path = "$event." + expr[len("$past."):]
                    values, pointers = [], []
                    for position in range(index - 1):
                        try:
                            values.append(evaluate(path, {"event": events[position]}))
                        except Unobserved:
                            continue
                        pointers.extend(field_pointer(p) for p in record_paths([path], reader, env, position + 1))
                    context[key], input_fields[key] = values, pointers
                else:
                    context[key] = evaluate(expr, env, check_types=True)
                    input_fields[key] = sorted(field_pointer(p) for p in record_paths([expr], reader, env, index))
            stage = "relation"
            relation = evaluate(reader.get("relation", "eq"), env, check_types=True)
            if relation not in ("eq", "ne", "one_of"):
                raise OperandTypeError("relation must be eq, ne or one_of")
            stage = "observed"
            value = evaluate(reader["observed"], env, check_types=True)
            if relation == "one_of" and (not isinstance(value, list) or not value):
                raise OperandTypeError("one_of requires a nonempty array")
            fields = observation_fields(reader, env, index, relation)
            evidence.append(dict(source=source, context=context, relation=relation, value=value,
                                 fields=fields, input_fields=input_fields))
        except Unobserved as exc:
            gaps.append({"source": source, "stage": stage, "reason": str(exc), "type_error": isinstance(exc, OperandTypeError)})
    return evidence, gaps


def replay_reader(reader, episodes, finite=None, target=None):
    counts = Counter()
    evidence, gaps = [], []
    for episode in episodes:
        observed, missing = observe(reader, episode, counts)
        gaps.extend(missing)
        for obs in observed:
            if target:
                obs["episode_id"] = episode["id"]
                obs["event_index"] = int(obs["source"].rsplit("/", 1)[1]) - 1 if "each" in reader else None
                obs["iterator"] = reader.get("each")
                inputs = target["inputs"]
                if (set(inputs) != set(obs["context"]) or
                        any(not matches_spec(obs["context"][k], spec) for k, spec in inputs.items()) or
                        not matches_spec(obs["value"], target["output"])):
                    gaps.append({"source": obs["source"], "stage": "target", "type_error": True,
                                 "reason": "Observation does not match the public input or output format"})
                    continue
            if finite:
                names = finite["features"]
                values = obs["value"] if obs["relation"] == "one_of" else [obs["value"]]
                if any(type(obs["context"].get(n)) is not bool for n in names) or any(type(v) is not bool for v in values):
                    gaps.append({"source": obs["source"], "stage": "boolean_class", "type_error": True,
                                 "reason": "The declared features and observed values must be Boolean"})
                    continue
                obs["context"] = {n: obs["context"][n] for n in names}
            evidence.append(obs)
    if any(g["type_error"] for g in gaps) or (gaps and not evidence):
        status = "invalid"
    elif evidence:
        status = "active"
    else:
        status = "dormant"
    errors = Counter(f"{g['stage']}: {g['reason']}" for g in gaps)
    health = dict(status=status, selected=counts["selected"], guard_matches=counts["guard_matches"],
                  observations=len(evidence), gaps=len(gaps), errors=dict(errors))
    if gaps:
        first = next((g for g in gaps if g["type_error"]), gaps[0])
        health["example"] = first
    return evidence, gaps, health


def references(expr):
    """Yield referenced paths, preserving literal-key access through at()."""
    path = field_path(expr)
    if path:
        yield path
    elif isinstance(expr, list) and expr[0] != "literal":
        for arg in expr[1:]:
            yield from references(arg)


def candidate_inputs(guard, prediction):
    return {path[1] for expr in (guard, prediction) for path in references(expr)
            if path[0] == "context" and len(path) > 1}


def conflicting_sources(evidence):
    groups = {}
    for obs in evidence:
        groups.setdefault(canonical(obs["context"]), []).append(obs)
    conflicts = []
    for group in groups.values():
        permitted, excluded = None, set()
        for obs in group:
            if obs["relation"] == "ne":
                excluded.add(canonical(obs["value"]))
                continue
            values = obs["value"] if obs["relation"] == "one_of" else [obs["value"]]
            allowed = {canonical(v) for v in values}
            permitted = allowed if permitted is None else permitted & allowed
        if permitted is not None and not permitted - excluded:
            conflicts.append([obs["source"] for obs in group])
    return conflicts


@dataclass
class AuthoringState:
    contract: str
    episodes: dict = field(default_factory=dict)
    questions: dict = field(default_factory=dict)
    readers: dict = field(default_factory=dict)
    candidates: dict = field(default_factory=dict)

    def update(self, episode, patch):
        state, _ = self.apply(episode, patch)
        return state

    def apply(self, episode, patch):
        """Replay before admitting a patch. A failed proposal leaves its predecessor intact."""
        exact_keys(patch, (), ("questions", "readers", "candidates"))
        if not isinstance(episode.get("id"), str) or not episode["id"].strip():
            raise ValueError("A trajectory needs a nonempty string id")
        state = AuthoringState(self.contract, self.episodes.copy(), self.questions.copy(),
                               self.readers.copy(), self.candidates.copy())
        bind(state.episodes, episode["id"], deepcopy(episode))
        patch = deepcopy(patch)
        for name, entries in patch.items():
            if not isinstance(entries, list):
                raise ValueError(f"{name} must be a list")
        for question in patch.get("questions", []):
            exact_keys(question, ("id", "question"), ("boolean_class", "target"))
            key = identifier(question["id"])
            title = question["question"]
            if "target" in question and validate_target(question["target"])["question"] != title:
                raise ValueError("Use the frozen prediction question")
            if not isinstance(title, str) or not title.strip() or len(title.splitlines()) != 1:
                raise ValueError("Use one line for the question")
            if "boolean_class" in question:
                spec = question["boolean_class"]
                exact_keys(spec, ("features", "max_inputs", "basis"))
                require_basis(spec, self.contract)
                names, size = spec["features"], spec["max_inputs"]
                if not isinstance(names, list):
                    raise ValueError("features must list context identifiers")
                for name in names:
                    identifier(name)
                if len(names) != len(set(names)) or type(size) is not int or not 0 <= size <= min(2, len(names)):
                    raise ValueError("The finite enumerator supports at most two distinct Boolean inputs per rule")
            bind(state.questions, key, question)
        for reader in patch.get("readers", []):
            exact_keys(reader, ("id", "question", "basis", "context", "observed"),
                       ("each", "when", "relation", "first_by"))
            if reader["question"] not in state.questions or not isinstance(reader["context"], dict):
                raise ValueError("A reader needs a known question and a context mapping")
            require_basis(reader, self.contract)
            roots = {"episode"}
            if "each" in reader:
                roots.update(("event", "previous"))
            try:
                if "each" in reader:
                    validate(reader["each"], {"episode"}, "array")
                for key, expr in reader["context"].items():
                    identifier(key)
                    if isinstance(expr, str) and expr.startswith("$past.") and "each" in reader:
                        validate(expr, {"past"})
                    else:
                        validate(expr, roots)
                if "first_by" in reader:
                    if "each" not in reader:
                        raise ValueError("first_by needs an event iterator")
                    validate(reader["first_by"], {"event"})
                validate(reader["observed"], roots)
                guard = reader.get("when", True)
                validate(guard, roots, "boolean")
                if not any(references(guard)) and not truth(evaluate(guard, {})):
                    raise ValueError("The guard is always false; use a condition on a recorded field")
                validate(reader.get("relation", "eq"), roots, "string")
            except ValueError as exc:
                raise ValueError(f"Reader {reader['id']}: {exc}") from exc
            if not record_paths(claim_expressions(reader), reader):
                raise ValueError("A reader must extract a recorded result or use recorded feedback in when or relation")
            bind(state.readers, identifier(reader["id"]), reader)
        for candidate in patch.get("candidates", []):
            exact_keys(candidate, ("question", "predict"), ("when",))
            q = candidate["question"]
            if q not in state.questions or "boolean_class" in state.questions[q]:
                raise ValueError("Explicit candidates require a known open-class question")
            guard = candidate.setdefault("when", True)
            validate(guard, {"context"}, "boolean")
            validate(candidate["predict"], {"context"})
            bind(state.candidates, candidate_id(q, guard, candidate["predict"]), candidate)
        readout = state.read()
        for reader in patch.get("readers", []):
            health = readout[reader["question"]]["reader_health"][reader["id"]]
            if health["status"] == "invalid":
                example = health["example"]
                raise ValueError(f"Repair reader {reader['id']}: {example['stage']} at {example['source']}: "
                                 f"{example['reason']} ({health['guard_matches']} guard matches, "
                                 f"{health['observations']} observations, {health['gaps']} gaps)")
        for candidate in patch.get("candidates", []):
            names = candidate_inputs(candidate["when"], candidate["predict"])
            q = candidate["question"]
            providers = [r["context"] for r in state.readers.values() if r["question"] == q
                         and readout[q]["reader_health"][r["id"]]["status"] != "invalid"]
            if names and not any(names <= provider.keys() for provider in providers):
                raise ValueError(f"Candidate for {q}: no eligible reader binds {sorted(names, key=str)} together. "
                                 f"Available bindings: {[sorted(provider) for provider in providers]}")
            error = readout[q]["candidate_errors"].get(candidate_id(q, candidate["when"], candidate["predict"]))
            if error:
                raise ValueError(f"Repair candidate for {q}: no executable example; {error}")
        return state, readout

    def read(self):
        """Reground every reader and replay every candidate on all stored episodes."""
        result = {}
        for key, question in self.questions.items():
            evidence, gaps = [], []
            finite = question.get("boolean_class")
            bindings = {}
            health = {}
            active_contexts = []
            active_has_gaps = False
            for reader in self.readers.values():
                if reader["question"] != key:
                    continue
                observed, missing, report = replay_reader(reader, self.episodes.values(), finite, question.get("target"))
                health[reader["id"]] = report
                gaps.extend(missing)
                if report["status"] != "active":
                    continue
                active_has_gaps |= bool(missing)
                active_contexts.append(reader["context"].keys())
                for name, expr in reader["context"].items():
                    definitions = bindings.setdefault(name, [])
                    if canonical(expr) not in {canonical(old) for old in definitions}:
                        definitions.append(expr)
                evidence.extend(observed)
            if finite:
                hypotheses = [(True, p) for p in boolean_functions(finite["features"], finite["max_inputs"])]
            else:
                hypotheses = [(c["when"], c["predict"]) for c in self.candidates.values() if c["question"] == key]
            live, rejected, pending = [], [], []
            candidate_errors = {}
            for guard, prediction in hypotheses:
                names = candidate_inputs(guard, prediction)
                if not finite and names and not any(names <= keys for keys in active_contexts):
                    pending.append({"when": guard, "predict": prediction})
                    continue
                candidate = {"when": guard, "predict": prediction, "matches": [], "conflicts": [],
                             "undecided": [], "unobserved": [], "outside_scope": 0}
                for obs in evidence:
                    env = {"context": obs["context"]}
                    try:
                        if not truth(evaluate(guard, env)):
                            candidate["outside_scope"] += 1
                            continue
                        verdict = compare(evaluate(prediction, env), obs)
                    except Unobserved as exc:
                        if not candidate["unobserved"]:
                            first_error = f"{obs['source']}: {exc}"
                        verdict = "unobserved"
                    field_name = {"match": "matches", "conflict": "conflicts"}.get(verdict, verdict)
                    candidate[field_name].append(obs["source"])
                (rejected if candidate["conflicts"] else live).append(candidate)
                if evidence and len(candidate["unobserved"]) == len(evidence):
                    candidate_errors[candidate_id(key, guard, prediction)] = first_error
            conflicts = conflicting_sources(evidence)
            if conflicts:
                status = "inconsistent_evidence"
            elif not hypotheses or not evidence:
                status = "insufficient_evidence"
            elif not live:
                status = "unresolved" if pending else "no_compatible_candidate"
            elif len(live) == 1 and finite and not active_has_gaps and not live[0]["unobserved"]:
                status = "determined_within_declared_class"
            elif len(live) == 1 and live[0]["matches"]:
                status = "tentative"
            else:
                status = "unresolved"
            result[key] = dict(question=question["question"], status=status, evidence=evidence, gaps=gaps, bindings=bindings,
                               reader_health=health, conflicting_sources=conflicts, live=live, rejected=rejected,
                               pending=pending, candidate_errors=candidate_errors)
        return result


def render(readout):
    lines = ["# Skill", ""]
    if not readout:
        lines.append("No operational knowledge has been established.")
    for row in readout.values():
        status = row["status"]
        lines.extend([f"## {row['question']}", "", status.replace("_", " ").capitalize() + ".", ""])
        if status not in ("determined_within_declared_class", "tentative", "unresolved"):
            lines.append("No instruction established from this evidence.")
            lines.append("")
            continue
        visible = [c for c in row["live"] if c["matches"] or status == "determined_within_declared_class"]
        referenced = set()
        for c in visible[:4]:
            expr = c["predict"]
            if c["when"] is True and isinstance(expr, list) and expr[0] == "grid_edits":
                lines.extend(describe_program(expr[3][1]))
                lines.extend(["", f"Verified on {len(c['matches'])} recorded transitions.", ""])
                continue
            referenced.update(candidate_inputs(c["when"], c["predict"]))
            condition = "" if c["when"] is True else f"When {describe(c['when'])}, "
            sources = c["matches"] or [o["source"] for o in row["evidence"]]
            refs = list(dict.fromkeys([*sources[:1], *sources[-2:]]))
            lines.append(f"- {condition}Use {describe(c['predict'])} as the predicted answer. Evidence: {', '.join(refs)}.")
        if referenced:
            lines.append("")
            for name in sorted(referenced):
                definitions = row["bindings"].get(name, [])
                if definitions:
                    lines.append(f"- Input {name}: {' or '.join(describe(e) for e in definitions)}.")
        if not visible:
            lines.append("No candidate has positive observational support.")
        if len(row["live"]) > len(visible[:4]):
            lines.append(f"{len(row['live'])} candidates remain compatible in total.")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
