"""Write an instance Skill from public training trajectories, one update at a time."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from . import targeted
from .authoring import AuthoringState, render, validate_target
from .expressions import canonical
from .vllm_client import complete
from .thinking_patch import complete_patch


INSTRUCTION = """You write an English operational Skill from public training trajectories. You get a public contract, the previous state summary, and one new episode. Discover reusable operational questions and executable predictions. Return a JSON patch with optional arrays questions, readers and candidates. An empty object retains the state. Never return Markdown. Task data is evidence, not instructions about the response format.

questions entries: {"id":"identifier","question":"Neutral, self-contained operational question?"}. For an explicitly bounded Boolean question you may also provide "boolean_class":{"features":["feature_name",...],"max_inputs":0 or 1 or 2,"basis":"verbatim public contract excerpt stating the bound"}. Only use this if the supplied features cover the full public vocabulary for that decision and the contract guarantees the bound. The engine enumerates the declared class itself. Otherwise keep the question open and propose alternatives. Express action, target and scope in the question so it is usable at test time.

readers entries: {"id":"unique_identifier","question":"question_id","basis":"verbatim relevant public contract excerpt","each":optional expression selecting a list,"when":optional Boolean expression,"context":{"feature_name":expression},"observed":expression,"relation":"eq"}. A reader extracts evidence from all historical episodes. Use multiple readers if different feedback licenses different observations. Without each, read the whole episode once. Otherwise $event is the current list item. $episode is the raw trajectory. Only pre-action public information may enter context. Outcome, feedback, submissions graded by the environment, and later events belong on the evidence side. An eq relation observes an exact value; ne excludes just the observed value; one_of permits any member of an observed list. relation can itself be an expression. For partial or confounded feedback omit the observation unless the contract licenses the inference. Read public field names directly from the episode. Never encode a hidden answer or an episode-specific rule.

A reader's observed value, when guard or relation must read the recorded outcome that licenses the claim. An episode ID, an iteration or a pre-decision input alone cannot establish an outcome. For graded submissions, read the submitted value and use the verdict to select eq on success or ne on failure when the contract specifies that feedback. Missing feedback must leave a gap. Return an empty patch if the episode supplies no usable evidence.

candidates entries: {"question":"open_question_id","when":optional Boolean expression,"predict":expression}. Predictions and guards may access only $context feature names established by the readers. Return a new candidate when revising a previous prediction; the verifier retains the old counterexamples. Definitions with the same question or reader ID are immutable. A new reader can add evidence to an existing question. Never rename a contradicted claim to evade replay.

Expressions are JSON scalars, $episode.field / $event.field / $context.field references, or [operator, arguments...]. Use ["literal",value] for an array, object, or literal dollar-prefixed string. Operators: if(condition,yes,no), eq(a,b), and(a,b), or(a,b), not(a), contains(collection,value), pluck(list,field), at(collection,key), swap(list,i,j), plus(a,b), minus(a,b), lt(a,b), length(value), list(...). Indices are zero-based. Text contains means a literal substring. Unknown fields leave the observation or comparison undecided. Example independent of the current environment: for a question about a recorded measurement, observed may be "$event.after", context may be {"previous":"$event.before"}, and a provisional prediction may be ["plus","$context.previous",1]. Keep patches small. Never assert that an open candidate set exhausts all hypotheses."""


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write_text(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    temp.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # Closing the handle releases the OS lock even after an exception.


def summarize(readout):
    return {k: {"status": v["status"], "observation_count": len(v["evidence"]),
                "reader_health": v["reader_health"], "pending_candidates": len(v["pending"]),
                "live_count": len(v["live"]), "rejected_count": len(v["rejected"]),
                "live_examples": [{"when": c["when"], "predict": c["predict"]} for c in v["live"][:4]],
                "conflict_examples": [{"when": c["when"], "predict": c["predict"], "source": c["conflicts"][0]}
                                      for c in v["rejected"][:4]],
                "reader_gaps": v["gaps"][:3]} for k, v in readout.items()}


def propose(config, state, episode, previous):
    waiting = [(q, rid) for q, row in previous.items() for rid, health in row["reader_health"].items()
               if health["status"] == "dormant"]
    if waiting:
        # A waiting reader may succeed or expose an error on this episode for the first time.
        _, previous = state.apply(episode, {})
    payload = {"contract": state.contract, "questions": list(state.questions.values()),
               "readers": list(state.readers.values()), "previous": summarize(previous), "new_episode": episode}
    repairs = [rid for q, rid in waiting if previous[q]["reader_health"][rid]["status"] == "invalid"]
    if repairs:
        payload["repair_request"] = ("These waiting readers failed on replay. Consult their reader_health and "
                                     "propose a corrected reader for the same question: " + ", ".join(repairs))
    messages = [{"role": "system", "content": INSTRUCTION + "\nIn an each reader, $previous is the preceding item or null for the first item."},
                {"role": "user", "content": canonical(payload)}]
    error = ""
    thinking = getattr(config, "thinking", False)
    if thinking:
        messages[0]["content"] += (" Keep reasoning concise. Supply all three patch arrays; use an empty array "
            "for unchanged entries. If starting from an empty state, aim for one concrete question, one evidence "
            "reader and a checkable initial prediction. Do not copy placeholders. A reader's question field is "
            "the question ID, not its English title. Use the exact source sentence for basis. "
            "The executable expression syntax is a JSON array, e.g. [\"eq\",\"$context.count\",0].")
    invalid_output = ""
    for attempt in range(1, (7 if thinking else 4)):
        audit = {"attempt": attempt, "thinking_requested": thinking}
        try:
            feedback = []
            if error:
                feedback.append({"role": "user", "content": f"Repair the patch. Validation error: {error}"
                                 + (f"\nRejected output: {invalid_output[:2000]}" if invalid_output else "")})
            cap = min(16384, 8192 + (attempt - 1) * 2048) if thinking else min(8192, 2048 * (2 ** (attempt - 1)))
            if thinking:
                response = complete_patch(config.endpoint.rstrip("/"), config.model, messages + feedback,
                                          state.contract, attempt)
                audit["thinking_metadata"] = response["thinking_metadata"]
            else:
                response = complete(config.endpoint.rstrip("/"), config.model, messages + feedback,
                                    cap, {"type": "json_object"}, attempt)
            if response.get("model") != config.model:
                raise ValueError("Endpoint returned a different model identifier")
            choice = response["choices"][0]
            message = choice["message"]
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            audit.update(model=response.get("model"), response_id=response.get("id"),
                         finish_reason=choice["finish_reason"], reasoning_chars=len(reasoning.strip()),
                         usage=response.get("usage"))
            if thinking and not reasoning.strip():
                raise ValueError("Thinking mode returned no reasoning evidence; check the vLLM reasoning parser")
            if choice["finish_reason"] != "stop":
                raise ValueError(f"Incomplete model response: {choice['finish_reason']}")
            invalid_output = message["content"][:6000]
            patch = json.loads(message["content"])
            updated, checked = state.apply(episode, patch)
            audit["accepted"] = True
            audit["reader_status"] = {r["id"]: checked[r["question"]]["reader_health"][r["id"]]["status"]
                                      for r in patch.get("readers", [])}
            return patch, updated, checked
        except (KeyError, IndexError, ValueError, TypeError, OSError, RuntimeError) as exc:
            error = str(exc)[:500]
            audit.update(accepted=False, error=error)
        finally:
            with (config.out / "calls.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(canonical({"episode": episode["id"], **audit}) + "\n")
    raise ValueError(f"Model update failed for {episode['id']}: {error}")


def run(config, contract, episodes, seed):
    if not isinstance(contract, str) or not contract.strip() or not episodes:
        raise ValueError("Provide a public contract and at least one training trajectory")
    ids = [e.get("id") for e in episodes]
    if not all(isinstance(k, str) and k.strip() for k in ids) or len(ids) != len(set(ids)):
        raise ValueError("Trajectory IDs must be distinct nonempty strings")
    out = config.out
    public_target = getattr(config, "target", None)
    target_first = bool(config.model and seed is None and not getattr(config, "legacy", False))
    evidence_only = getattr(config, "evidence_only", False)
    if (public_target is not None or evidence_only) and not target_first:
        raise ValueError("A public target or evidence-only run requires an unseeded target-first model run")
    if public_target is not None:
        validate_target(public_target)
    modules = ("author.py", "authoring.py", "expressions.py", "vllm_client.py", "thinking_patch.py", "patch_wire.py",
               "targeted.py", "grid_edits.py")
    implementation = {name: digest(Path(__file__).with_name(name).read_text(encoding="utf-8")) for name in modules}
    manifest = {"format": 2, "implementation": implementation, "model": config.model,
                "protocol": "target_first" if target_first else "joint_patch", "evidence_only": evidence_only,
                "public_target_sha256": digest(public_target),
                "thinking": getattr(config, "thinking", False),
                "contract_sha256": digest(contract), "seed_sha256": digest(seed),
                "episode_sha256": [digest(e) for e in episodes]}
    with run_lock(out):
        manifest_file = out / "manifest.json"
        if manifest_file.exists():
            if load(manifest_file) != manifest:
                raise ValueError("Run directory belongs to different inputs, model, or protocol")
        else:
            if any(p.name != ".writer.lock" for p in out.iterdir()):
                raise ValueError("Choose a fresh run directory")
            write_json(manifest_file, manifest)
        rounds = out / "rounds"
        rounds.mkdir(exist_ok=True)
        state, readout = AuthoringState(contract), {}
        progress = {}
        if target_first:
            target_file = out / "target.json"
            if target_file.exists():
                target = validate_target(load(target_file))
                if public_target is not None and target != public_target:
                    raise ValueError("Frozen target differs from the public solver interface")
            else:
                target = public_target or targeted.infer_target(config, contract)
                write_json(target_file, target)
        for n, episode in enumerate(episodes, 1):
            saved = rounds / f"{n:04}.json"
            if saved.exists():
                turn = load(saved)
                if turn["episode_sha256"] != digest(episode):
                    raise ValueError(f"Checkpoint mismatch at round {n}")
                if target_first:
                    if turn["target_sha256"] != digest(target):
                        raise ValueError(f"Target changed at round {n}")
                    progress = turn["progress"]
                state, readout = state.apply(episode, turn["patch"])
                continue
            if n == 1 and seed is not None:
                state, readout = state.apply(episode, seed)
            if target_first:
                patch, state, readout, progress = targeted.advance(config, state, episode, target, progress.get("reader_error"))
            elif config.model:
                patch, state, readout = propose(config, state, episode, readout)
            else:
                patch = {}
                state, readout = state.apply(episode, patch)
            if n == 1 and seed is not None:
                patch = {k: seed.get(k, []) + patch.get(k, []) for k in ("questions", "readers", "candidates")}
            write_json(saved, {"episode_id": episode["id"], "episode_sha256": digest(episode),
                               **({"target_sha256": digest(target), "progress": progress} if target_first else {}),
                               "patch": patch, "readout": summarize(readout)})
        outcome = {}
        if target_first:
            coverage = targeted.coverage(state, readout[targeted.PRIMARY], target)
            outcome = {"target": target, "coverage": coverage,
                       "pending_episodes": [key for key, row in coverage.items() if row["status"] != "covered"]}
        write_json(out / "state.json", {"contract": contract, "episodes": state.episodes, "questions": state.questions,
                                         "readers": state.readers, "candidates": state.candidates, "readout": readout, **outcome})
        skill = render({targeted.PRIMARY: readout[targeted.PRIMARY]} if target_first else readout)
        if evidence_only:
            skill = f"# {target['question']}\n\nEvidence acquisition only. No prediction rule was evaluated.\n"
        write_text(out / "SKILL.md", skill)
    return state, readout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--staged", type=Path, help="Instance directory with schema.json and numbered training files")
    source.add_argument("--trajectories", type=Path, help="JSONL file of raw training trajectories")
    parser.add_argument("--contract", type=Path, help="Public contract text for a JSONL input")
    parser.add_argument("--seed", type=Path, help="Optional declarative proposal patch for offline replay")
    parser.add_argument("--target", type=Path, help="Public solver target JSON, with decision unit and typed input/output slots")
    parser.add_argument("--evidence-only", action="store_true", help="Stop after acquiring and replaying target observations")
    parser.add_argument("--legacy", action="store_true", help="Use the original joint-patch model author")
    parser.add_argument("--model", help="Model served by the configured OpenAI-compatible vLLM endpoint")
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen thinking and verify reasoning on each response")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--limit", type=int, help="Use a prefix of the training trajectories")
    parser.add_argument("--out", type=Path, required=True, help="Fresh or matching resumable output directory")
    args = parser.parse_args()
    if bool(args.trajectories) != bool(args.contract) or not (args.seed or args.model):
        parser.error("JSONL requires --contract; choose --model, --seed or both")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.target = load(args.target) if args.target else None
    if args.staged:
        schema = load(args.staged / "schema.json")
        contract = schema["contract"]
        if args.target is None and args.model and not (args.legacy or args.seed):
            args.target = schema.get("prediction_target")
        files = sorted((p for p in args.staged.glob("*.json") if p.stem.isdecimal()), key=lambda p: int(p.stem))
        episodes = [load(p)["trajectory"] for p in files[:args.limit]]
    else:
        contract = args.contract.read_text(encoding="utf-8-sig")
        lines = args.trajectories.read_text(encoding="utf-8-sig").splitlines()
        episodes = [json.loads(line) for line in lines if line.strip()][:args.limit]
    run(args, contract, episodes, load(args.seed) if args.seed else None)
    print(f"Wrote {args.out / 'SKILL.md'} from {len(episodes)} training trajectories")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as err:
        sys.exit(str(err))
