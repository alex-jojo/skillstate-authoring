# SkillState Authoring

SkillState reads a public task description and a sequence of training trajectories. It maintains questions, executable evidence readers and candidate rules across episodes, then renders the surviving predictions and their evidence into an instance-specific `SKILL.md`. This repository contains the authoring algorithm used in the 16-instance Qwen3-8B thinking experiment.

## Run an offline example

Use Python 3.10 or later. The writer and its tests use the standard library. Run these commands from the repository root.

```sh
python -m skillstate.author --contract examples/contract.txt --trajectories examples/training.jsonl --seed examples/seed.json --out runs/dial
python -m unittest discover -s tests -v
```

The seed supplies two proposed rules for a dial. On the first adjustment the reading moves from 0 to 1, so both “always return 1” and “add 1” match. On the second adjustment the reading moves from 3 to 4. The readout records a counterexample for the constant and retains “add 1” as tentative. Inspect `runs/dial/state.json` for the comparisons and `runs/dial/SKILL.md` for the rendered instruction.

## Run with a model

Start a compatible vLLM service serving Qwen3-8B. The thinking client uses the server's `/tokenize` and `/v1/completions` endpoints, completion token IDs and grammar-constrained structured outputs. Run the writer against that service with your public contract and training JSONL. Give each trajectory a distinct string `id`.

```sh
python -m skillstate.author --contract public-contract.txt --trajectories training.jsonl --model Qwen3-8B --thinking --endpoint http://127.0.0.1:8000/v1 --out runs/learned
```

An unseeded model run first freezes the decision unit, inputs and output. Supply a public solver interface with `--target FILE` or the staged schema's `prediction_target` field. With neither, the model proposes the target from the contract before seeing any episodes. For each uncovered unit the model selects fields from a catalog of observed paths and types. The writer compiles the selection, replays it, and sends verified observations and bound input names to the rule stage. Repeating the command with the same output directory resumes matching checkpoints.

The target is a JSON object with `question`, `unit` (`event` or `episode`), `feedback` (`direct`, `transition` or `graded`), named `inputs`, and one `output`. Each slot has a JSON `type` and a public `description`. Optional `enum` and string `pattern` constrain values. Set an event input's `scope` to `unit` when it must come from the current decision. The target describes the interface without specifying trajectory paths.

Use `--evidence-only` to isolate extraction. Each checkpoint records coverage and the last selection diagnostic. When a reader cannot be repaired within three attempts, the episode stays pending and a later reader can recover it through replay. Inspect `state.json` for the final coverage and `calls.jsonl` for the model's actual proposals. For the original joint-patch protocol, use `--legacy`. A supplied seed also uses the joint-patch protocol.

## How the code fits together

- [State and rendering](skillstate/authoring.py) validates patches, extracts observations, compares predictions with historical evidence and renders the final Skill.
- [Expressions](skillstate/expressions.py) interprets reader and candidate expressions and enumerates explicitly bounded Boolean classes.
- [Writer](skillstate/author.py) loads the input, proposes updates, checkpoints each round and exports the state.
- [Target-first author](skillstate/targeted.py) selects reader fields, tracks decision coverage, and proposes rules over verified observations.
- [Thinking client](skillstate/thinking_patch.py), [patch grammar](skillstate/patch_wire.py) and [chat client](skillstate/vllm_client.py) implement the model interfaces.

## Reader evidence

For a binary grid with a public rectangular button/glyph layout, the rule stage compares each verified transition with its original board. The model chooses how to share an edit rule across buttons and whether to branch on the original clicked bit. The fitter learns each relative flip from in-bounds observations and reports a pair of conflicting sources when a proposed grouping fails. A clipped position supplies no observation about that offset. The interpreter applies the learned flips simultaneously and checks the resulting grid against every available transition. The writer renders the accepted program as instructions and a glyph table in `SKILL.md`. This hypothesis class describes conditional flip masks. Data incompatible with that class use the existing expression proposer.

A reader can extract a recorded result, use an outcome to guard a constant, or use a verdict to select the observation relation. The writer rejects new readers whose claims have no source field. During replay, each admitted observation lists its source fields as JSON Pointers into the original episode. A missing field produces a gap. A field that explicitly records `false` or `null` can still supply an observed value.

Before accepting a patch, the writer checks each proposed reader against all episodes seen so far. A type error, or a replay with gaps and no observations, sends the patch back for repair. A valid guard with no hits leaves the reader dormant. Later episodes can activate it, along with candidates waiting for its context. The per-question `reader_health` records event counts, guard hits, observations and errors. Each explicit candidate must have a reader for that question that binds its named inputs together. Rejected attempts and their diagnostics appear in `calls.jsonl`.

For a graded record with `input`, `submitted` and a Boolean `feedback.correct`, a reader of `$episode.submitted` can set `relation` to `["if", "$episode.feedback.correct", "eq", "ne"]`. A failed submission then excludes just that answer. Its input and proposed answer alone cannot establish the result. For other record formats, the reader author must identify the outcome and interpret it according to the public contract.

The original 16-instance run exported 63 constant predictions (40 `true`, 23 `null`) with 1,260 matches. Rechecking those archived readers with this validator yields zero supported exports. Held-out solver performance was not evaluated in that run.
