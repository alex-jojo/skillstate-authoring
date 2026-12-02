"""Evidence-backed Skill authoring. The learner has no benchmark imports or case dispatch."""
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import re

from .expressions import (Unobserved, boolean_functions, canonical, describe, evaluate,
                          evidence_paths, field_path, project_field, truth, validate)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def exact_keys(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(required) | set(optional):
        raise ValueError(f"Expected fields {required} with optional fields {optional}")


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


def observe(reader, episode):
    env = {"episode": episode}
    evidence, gaps = [], []
    base = f"{episode['id']}/{reader['id']}"
    try:
        events = evaluate(reader["each"], env) if "each" in reader else [None]
        if not isinstance(events, list):
            raise Unobserved("each must select a list")
    except Unobserved as exc:
        return [], [{"source": base, "reason": str(exc)}]
    for index, event in enumerate(events, 1):
        env["event"] = event
        env["previous"] = events[index - 2] if index > 1 else None
        source = f"{base}/{index}" if "each" in reader else base
        try:
            if not truth(evaluate(reader.get("when", True), env)):
                continue
            context = {k: evaluate(v, env) for k, v in reader["context"].items()}
            relation = evaluate(reader.get("relation", "eq"), env)
            value = evaluate(reader["observed"], env)
            if relation not in ("eq", "ne", "one_of"):
                raise ValueError(f"Invalid observation relation at {source}")
            if relation == "one_of" and (not isinstance(value, list) or not value):
                raise ValueError(f"one_of requires at least one allowed value at {source}")
            fields = observation_fields(reader, env, index, relation)
            evidence.append(dict(source=source, context=context, relation=relation, value=value,
                                 fields=fields))
        except Unobserved as exc:
            gaps.append({"source": source, "reason": str(exc)})
    return evidence, gaps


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
        """Return a new state. A rejected patch cannot partially change its predecessor."""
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
            exact_keys(question, ("id", "question"), ("boolean_class",))
            key = identifier(question["id"])
            title = question["question"]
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
            exact_keys(reader, ("id", "question", "basis", "context", "observed"), ("each", "when", "relation"))
            if reader["question"] not in state.questions or not isinstance(reader["context"], dict):
                raise ValueError("A reader needs a known question and a context mapping")
            require_basis(reader, self.contract)
            if "each" in reader:
                validate(reader["each"], {"episode"})
            for key, expr in reader["context"].items():
                identifier(key)
                validate(expr, {"episode", "event", "previous"})
            for key in ("observed", "when", "relation"):
                if key in reader:
                    validate(reader[key], {"episode", "event", "previous"})
            if not record_paths(claim_expressions(reader), reader):
                raise ValueError("A reader must extract a recorded result or use recorded feedback in when or relation")
            bind(state.readers, identifier(reader["id"]), reader)
        for candidate in patch.get("candidates", []):
            exact_keys(candidate, ("question", "predict"), ("when",))
            q = candidate["question"]
            if q not in state.questions or "boolean_class" in state.questions[q]:
                raise ValueError("Explicit candidates require a known open-class question")
            guard = candidate.setdefault("when", True)
            validate(guard, {"context"})
            validate(candidate["predict"], {"context"})
            bind(state.candidates, candidate_id(q, guard, candidate["predict"]), candidate)
        return state

    def read(self):
        """Reground every reader and replay every candidate on all stored episodes."""
        result = {}
        for key, question in self.questions.items():
            evidence, gaps = [], []
            finite = question.get("boolean_class")
            bindings = {}
            for reader in self.readers.values():
                if reader["question"] != key:
                    continue
                for name, expr in reader["context"].items():
                    definitions = bindings.setdefault(name, [])
                    if canonical(expr) not in {canonical(old) for old in definitions}:
                        definitions.append(expr)
                for episode in self.episodes.values():
                    observed, missing = observe(reader, episode)
                    for obs in observed:
                        if finite:
                            names = finite["features"]
                            valid = all(type(obs["context"].get(n)) is bool for n in names)
                            values = obs["value"] if obs["relation"] == "one_of" else [obs["value"]]
                            if not valid or any(type(v) is not bool for v in values):
                                raise ValueError(f"Observation outside the declared Boolean class: {obs['source']}")
                            obs["context"] = {n: obs["context"][n] for n in names}
                        evidence.append(obs)
                    gaps.extend(missing)
            if finite:
                hypotheses = [(True, p) for p in boolean_functions(finite["features"], finite["max_inputs"])]
            else:
                hypotheses = [(c["when"], c["predict"]) for c in self.candidates.values() if c["question"] == key]
            live, rejected = [], []
            for guard, prediction in hypotheses:
                candidate = {"when": guard, "predict": prediction, "matches": [], "conflicts": [],
                             "undecided": [], "unobserved": [], "outside_scope": 0}
                for obs in evidence:
                    env = {"context": obs["context"]}
                    try:
                        if not truth(evaluate(guard, env)):
                            candidate["outside_scope"] += 1
                            continue
                        verdict = compare(evaluate(prediction, env), obs)
                    except Unobserved:
                        verdict = "unobserved"
                    field_name = {"match": "matches", "conflict": "conflicts"}.get(verdict, verdict)
                    candidate[field_name].append(obs["source"])
                (rejected if candidate["conflicts"] else live).append(candidate)
            conflicts = conflicting_sources(evidence)
            if conflicts:
                status = "inconsistent_evidence"
            elif not hypotheses or not evidence:
                status = "insufficient_evidence"
            elif not live:
                status = "no_compatible_candidate"
            elif len(live) == 1 and finite and not gaps and not live[0]["unobserved"]:
                status = "determined_within_declared_class"
            elif len(live) == 1 and live[0]["matches"]:
                status = "tentative"
            else:
                status = "unresolved"
            result[key] = dict(question=question["question"], status=status, evidence=evidence, gaps=gaps, bindings=bindings,
                               conflicting_sources=conflicts, live=live, rejected=rejected)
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
        def collect(expr):
            if isinstance(expr, str) and expr.startswith("$context."):
                referenced.add(expr.split(".")[1])
            elif isinstance(expr, list) and expr[0] != "literal":
                for arg in expr[1:]:
                    collect(arg)
        for c in visible[:4]:
            collect(c["when"])
            collect(c["predict"])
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
