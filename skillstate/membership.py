"""Induce separate membership decisions from a publicly bounded Boolean policy."""
from collections import Counter
from functools import lru_cache
import re

from . import targeted
from .authoring import references
from .acquisition import phase
from .expressions import Unobserved, boolean_functions, canonical, describe, evaluate
from .patch_wire import clauses


def bound(clause):
    match = re.search(r"\bat most (zero|one|two|[012])\b", clause, re.I)
    if match and re.match(r"\s+(?:[\w-]+\s+){0,5}(?:attributes?|features?|inputs?|flags?)\b",
                          clause[match.end():], re.I):
        word = match[1].lower()
        return int(word) if word.isdigit() else ("zero", "one", "two").index(word)


def bindings(state, episode):
    """Find possible bindings by record shape. No environment IDs or tool names."""
    catalog = targeted.field_catalog(episode)
    for reader in state.readers.values():
        if not reader.get("first_by") or reader.get("each") not in catalog:
            continue
        member = next((key for key, path in reader["context"].items() if path == reader["first_by"]), None)
        if not member:
            continue
        events = evaluate(reader["each"], {"episode": episode})
        if not events:
            continue
        env = {"episode": episode, "event": events[-1]}
        inputs = {p: evaluate(p, env) for p in catalog[None] if "." in p and phase(p) == "before"}
        observed = set()
        for event in events:
            try:
                value = evaluate(reader["first_by"], {"event": event})
            except Unobserved:
                continue
            if isinstance(value, str):
                observed.add(value)
        catalogs = [p for p, v in inputs.items() if isinstance(v, dict) and observed and observed <= v.keys()
                    and all(isinstance(x, str) for x in v.values())]
        sources = [p for p in reader["context"].values() if isinstance(p,str) and p in inputs]
        facts = [p for p,v in inputs.items() if isinstance(v,dict) and v and all(type(x) is bool for x in v.values())
                 and any(p==src or p.startswith(src+".") for src in sources)]
        end = {}
        for p in catalog[reader["each"]]:
            if "." not in p:
                continue
            try:
                end[p] = evaluate(p, env)
            except Unobserved:
                pass
        collections = [p for p,v in end.items() if phase(p) == "result" and isinstance(v,list)
                       and all(isinstance(x,str) for x in v)]
        actions = [p for p,v in end.items() if phase(p) == "action" and isinstance(v,str)]
        grades = [p for p in catalog[None] if "." in p and phase(p) == "close" and type(evaluate(p,env)) is bool]
        for fact in facts:
            for vocab in catalogs:
                for collection in collections:
                    for action in actions:
                        for verdict in grades:
                            yield {"reader": reader["id"], "member": member, "profile": fact,
                                   "vocabulary": vocab, "collection": collection, "action": action,
                                   "closing_value": end[action], "verdict": verdict, "each": reader["each"]}


def interpret(config, state, episode, goal):
    public = clauses(state.contract)
    bounds = {k:v for k,v in public.items() if bound(v) is not None}
    if not bounds:
        return None, None
    choices = {f"p{i}": p for i,p in enumerate(bindings(state, episode), 1)}
    if not choices:
        return None, None
    scoring = {k:v for k,v in public.items() if re.search(r"\b[01]\b",v)}
    accepted = {k:v for k,v in public.items() if re.search(r"success|correct|accept",v,re.I)
                and re.search(r"exact|all and only",v,re.I)}
    quantities = {k:v for k,v in public.items() if re.search(r"exactly one|one (unit|copy) of (each|every)|once per",v,re.I)}
    if not scoring or not accepted or not quantities:
        return None, None
    options = {"binding": {"enum": list(choices)}, "positive_score": {"enum": [0,1]},
               "local_basis": {"enum": list(scoring)}, "negative_basis": {"enum":list(scoring)},
               "exact_set_basis": {"enum": list(accepted)},
               "quantity_basis": {"enum":list(quantities)},
               "bound_basis": {"enum": list(bounds)}}
    data = {"skill_goal": goal, "candidate_bindings": choices, "scoring_clauses":scoring,
            "accepted_collection_clauses":accepted,"quantity_clauses":quantities,"dependency_bounds":bounds}
    def check(p):
        if p == {"op": "inapplicable"}:
            return None
        local, negative, exact = public[p["local_basis"]], public[p["negative_basis"]], public[p["exact_set_basis"]]
        if not re.search(r"\b"+str(p["positive_score"])+r"\b", local):
            raise ValueError("Cite the clause explicitly assigning the positive score to a required member.")
        if not re.search(r"\b"+str(1-p["positive_score"])+r"\b", negative):
            raise ValueError("Cite the clause assigning the other score to the first eligible occurrence of an unneeded member.")
        if p["exact_set_basis"] not in accepted or p["bound_basis"] not in bounds:
            raise ValueError("Use the public collection semantics and feature bound.")
        plan = {**choices[p["binding"]], "positive_score": p["positive_score"], "local_basis": local, "negative_basis":negative,
                "exact_set_basis": exact, "quantity_basis":quantities[p["quantity_basis"]],
                "bound_basis": bounds[p["bound_basis"]], "max_inputs": bound(bounds[p["bound_basis"]])}
        _, labels, _ = collect(plan, state, state.read()[targeted.PRIMARY])
        for rows in labels.values():
            outcomes = {}
            for bits,val,source in rows:
                if outcomes.setdefault(bits,val)!=val:
                    raise ValueError(f"The proposed score interpretation contradicts a recorded membership at {source}")
        return plan
    return targeted.request(config, episode["id"], "interpret_evidence",
        "Keep the public skill goal fixed. If it asks which members apply under a bounded Boolean policy, "
        "bind the order-independent membership decision to public evidence. Identify the first eligible local score "
        "meaning required, both clauses for the eligible positive and negative labels, the exact accepted collection "
        "at the closing action, and the explicit input bound. "
        "A rejected collection excludes only that complete submission. Choose inapplicable if the contract does not license these interpretations.",
        data, {"anyOf":[targeted.obj(options), targeted.obj({"op":{"enum":["inapplicable"]}})]}, check)


def collect(plan, state, row):
    labels, finals = {}, []
    features = None
    members = None
    reader = state.readers[plan["reader"]]
    for eid, ep in state.episodes.items():
        env = {"episode": ep}
        try:
            profile = evaluate(plan["profile"], env)
            vocab = evaluate(plan["vocabulary"], env)
        except Unobserved:
            continue
        if not isinstance(profile,dict) or not profile or not all(type(v) is bool for v in profile.values()):
            raise ValueError("The decision profile is not a Boolean feature map")
        if not isinstance(vocab,dict) or not vocab:
            raise ValueError("Missing public member vocabulary")
        if features is None:
            features, members = sorted(profile), sorted(vocab)
        if sorted(profile) != features or sorted(vocab) != members:
            raise ValueError("The profile or member vocabulary changed across episodes")
        bits = "".join("1" if profile[k] else "0" for k in features)
        labels[eid] = (bits, [])
        try:
            events = evaluate(plan["each"], env)
        except Unobserved:
            continue
        if not events:
            continue
        env["event"] = events[-1]
        try:
            if evaluate(plan["action"], env) != plan["closing_value"]:
                continue
            submitted, passed = evaluate(plan["collection"], env), evaluate(plan["verdict"], env)
        except Unobserved:
            continue
        if type(passed) is not bool or not isinstance(submitted,list) or not all(isinstance(k,str) for k in submitted):
            raise ValueError("Invalid terminal collection or verdict")
        ref = f"{eid} step {len(events)}"
        finals.append({"profile": bits, "submitted": submitted, "accepted": passed, "source": ref})
        if passed:
            if len(set(submitted)) != len(submitted) or not set(submitted) <= set(members):
                raise ValueError("Accepted collection disagrees with a single-membership interpretation")
            labels[eid][1].extend((m,m in submitted,ref) for m in members)
    for o in row["evidence"]:
        if o["source"] != f"{o['episode_id']}/{reader['id']}/{o['event_index']+1}":
            continue
        if o["episode_id"] not in labels:
            continue
        m, score = o["context"][plan["member"]], o["value"]
        if o["relation"] != "eq" or m not in members or type(score) not in (float,int,bool) or score not in (0,1):
            raise ValueError("An eligible local observation does not license a binary membership label")
        labels[o["episode_id"]][1].append((m,score == plan["positive_score"],f"{o['episode_id']} step {o['event_index']+1}"))
    by_member = {m:[] for m in members}
    for bits, observations in labels.values():
        for m, included, ref in observations:
            by_member[m].append([bits, included, ref])
    return features, by_member, finals


@lru_cache(maxsize=32)
def hypotheses(features, limit):
    return {("always" if expr is True else "never" if expr is False else describe(expr)): expr
            for expr in boolean_functions(features, limit)}


def assess(features, by_member, limit):
    choices = hypotheses(tuple(features), limit)
    profiles = {r[0] for rows in by_member.values() for r in rows}
    predictions = {bits: {name: evaluate(expr, {"context":dict(zip(features,[b=="1" for b in bits]))})
                          for name,expr in choices.items()} for bits in profiles}
    survivors = {m: [name for name in choices if all(predictions[bits][name] == val for bits,val in
                 {(r[0],r[1]) for r in rows})] for m,rows in by_member.items()}
    return choices, predictions, survivors


def update(config, state, episode, row, goal, plan, previous):
    features, labels, finals = collect(plan,state,row)
    choices, predictions, survivors = assess(features,labels,plan["max_inputs"])
    rules = {m:v for m,v in previous.get("rules",{}).items() if v in survivors[m]}
    ready = [m for m, fits in survivors.items() if len(fits)==1 and m not in rules]
    errors = []
    for member in ready:
        rows = labels[member]
        cases = {value: sorted({bits for bits, included, _ in rows if included == value}) for value in (True, False)}
        positive, negative = cases[True], cases[False]
        contrasts = {}
        for yes in positive:
            for no in negative:
                changed = [i for i in range(len(features)) if yes[i] != no[i]]
                if len(changed) == 1:
                    feature = features[changed[0]]
                    contrasts.setdefault(feature, {"required":yes, "excluded":no})
        profiles = {bits: [k for k, bit in zip(features, bits) if bit == "1"] for bits in positive + negative}
        common = [k for i,k in enumerate(features) if positive and all(bits[i] == "1" for bits in positive)]
        arity = len(set(references(choices[survivors[member][0]])))
        menu = [name for name, expr in choices.items() if len(set(references(expr))) == arity]
        data = {"skill_goal":goal, "member":member, "attributes":features,
                "required_profiles_true_attributes":[profiles[k] for k in positive],
                "excluded_profiles_true_attributes":[profiles[k] for k in negative],
                "true_in_every_required_profile": common,
                "single_attribute_contrasts": {k:{outcome:profiles[bits] for outcome,bits in pair.items()}
                                               for k,pair in contrasts.items()},
                "candidate_conditions":menu}
        def check(answer):
            condition = answer["include_when"]
            if condition not in menu:
                raise ValueError("Choose exactly one listed condition")
            for bits,val,source in rows:
                if predictions[bits][condition] != val:
                    raise ValueError(f"{source}: true attributes {profiles[bits]}, required={val}; {condition} disagrees")
            return condition
        condition, error = targeted.request(config, episode["id"], "membership_rule",
            "Write one entry for the requested skill. Choose when this member should be included. Each profile "
            "lists its true attributes; every other listed attribute is false there. The condition must be true "
            "in every required profile and false in every excluded profile. Compare the two lists before choosing. "
            "The menu contains all conditions of the supported arity, including contradicted alternatives.",
            data, targeted.obj({"include_when":{"enum":menu}}), check)
        if condition is not None:
            rules[member] = condition
        elif error:
            errors.append(member + ": " + error)
    terminal_checks = []
    differences = []
    for f in finals:
        if len(rules)==len(labels):
            env = {"context":dict(zip(features,[b=="1" for b in f["profile"]]))}
            expected = [m for m,c in rules.items() if evaluate(choices[c],env)]
            terminal_checks.append({"source":f["source"], "matches":(Counter(expected)==Counter(f["submitted"]))==f["accepted"]})
        if not f["accepted"]:
            for good in finals:
                if good["profile"] != f["profile"] or not good["accepted"]:
                    continue
                miss = Counter(good["submitted"])-Counter(f["submitted"])
                extra = Counter(f["submitted"])-Counter(good["submitted"])
                if sum(miss.values())+sum(extra.values())==1:
                    differences.append({"failed":f["source"],"accepted":good["source"],
                                        "difference":"missing "+next(iter(miss)) if miss else "extra "+next(iter(extra))})
                    break
    return {"plan":plan,"feature_order":features,"rules":rules,"labels":labels,
            "survivors":survivors,"final_submissions":finals,"terminal_checks":terminal_checks,"single_unit_differences":differences,
            "diagnostic":" ".join(errors) or None}


def render(goal, report):
    lines = ["# "+goal,"","## Applicability","","| Member | Include when | Training evidence |",
             "|---|---|---|"]
    conflicts = [r["source"] for r in report["terminal_checks"] if not r["matches"]]
    if conflicts:
        return "# "+goal+"\n\nUnresolved. The proposed decision rules conflict with the complete submission at "+", ".join(conflicts)+".\n"
    for m,rows in report["labels"].items():
        rule = report["rules"].get(m)
        refs = []
        for val in (True,False):
            refs.extend([r[2] for r in rows if r[1]==val][:1])
        if len(refs)==1 and rows and rows[-1][2]!=refs[0]:
            refs.append(rows[-1][2])
        if rule is None:
            count=len(report["survivors"][m])
            alternatives = ", ".join(report["survivors"][m][:2]) if count > 1 else ""
            rule = f"Unresolved ({count} compatible conditions"+(f", including {alternatives}" if alternatives else "")+")"
        lines.append(f"| {m} | {rule} | {', '.join(refs) or 'No observation'} |")
    if report["single_unit_differences"]:
        lines.extend(["","## Matched orders",""])
        for pair in report["single_unit_differences"]:
            lines.append(f"- {pair['failed']} had one {pair['difference']} compared with {pair['accepted']}.")
    checks = report["terminal_checks"]
    if checks:
        lines.extend(["",f"The rules reproduce {sum(r['matches'] for r in checks)} of {len(checks)} recorded final verdicts."])
    if len(report["rules"])==len(report["labels"]) and all(r["matches"] for r in checks):
        lines.extend(["","Each condition is uniquely supported within the public feature bound."])
    return "\n".join(lines)+"\n"
