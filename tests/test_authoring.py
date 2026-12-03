import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from skillstate.author import run
from skillstate.authoring import AuthoringState, compare, render
from skillstate.expressions import boolean_functions, evaluate
from skillstate.patch_wire import expand, packet


CONTRACT = "After an accepted observation, result gives the measured answer."
QUESTION = {"id": "value", "question": "Which value is expected?"}
READER = {"id": "measured", "question": "value", "basis": CONTRACT,
          "context": {"x": "$episode.x"}, "observed": "$episode.result"}
BASE = {"questions": [QUESTION], "readers": [READER]}


def candidate(expr):
    return {"question": "value", "predict": expr}


class AuthoringTests(unittest.TestCase):
    def test_bounded_class_has_112_semantically_distinct_functions(self):
        features = list("abcde")
        inputs = [dict(context=dict(zip(features, bits))) for bits in product((False, True), repeat=5)]
        functions = list(boolean_functions(features, 2))
        self.assertEqual(len(functions), 112)
        self.assertEqual(len({tuple(evaluate(f, env) for env in inputs) for f in functions}), 112)

    def test_partial_feedback_and_typed_equality(self):
        self.assertEqual(compare("B", {"relation": "ne", "value": "A"}), "undecided")
        self.assertEqual(compare("A", {"relation": "ne", "value": "A"}), "conflict")
        self.assertEqual(compare(1, {"relation": "eq", "value": True}), "conflict")
        self.assertEqual(compare("B", {"relation": "one_of", "value": ["A", "B"]}), "undecided")
        self.assertEqual(compare("B", {"relation": "one_of", "value": ["B"]}), "match")

    def test_late_reader_and_candidate_replay_old_episodes(self):
        state = AuthoringState(CONTRACT).update({"id": "1", "x": False, "result": False}, {})
        state = state.update({"id": "2", "x": True, "result": True},
                             {**BASE, "candidates": [candidate(True), candidate("$context.x")]})
        result = state.read()["value"]
        self.assertEqual(result["status"], "tentative")
        self.assertEqual(result["rejected"][0]["conflicts"], ["1/measured"])
        self.assertEqual(result["live"][0]["matches"], ["1/measured", "2/measured"])
        self.assertNotIn("Use true as", render({"value": result}))
        with self.assertRaises(ValueError):
            state.update({"id": "3"}, {"candidates": [candidate("$episode.result")]})
        self.assertNotIn("3", state.episodes)

    def test_schema_disagreement_suppresses_all_instructions(self):
        state = AuthoringState(CONTRACT).update({"id": "1", "x": True, "result": False},
                                               {**BASE, "candidates": [candidate(False)]})
        state = state.update({"id": "2", "x": True, "result": True}, {})
        result = state.read()
        self.assertEqual(result["value"]["status"], "inconsistent_evidence")
        self.assertNotIn("as the predicted answer", render(result))

    def test_missing_data_and_absent_evidence_remain_visible(self):
        with self.assertRaisesRegex(ValueError, "context at empty/measured"):
            AuthoringState(CONTRACT).update({"id": "empty"}, BASE)
        # An archived state remains inspectable even if its reader would fail admission today.
        state = AuthoringState(CONTRACT, {"empty": {"id": "empty"}}, {"value": QUESTION},
                               {"measured": READER}, {"old": {**candidate(True), "when": True}})
        result = state.read()["value"]
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["live"][0]["matches"], [])
        self.assertEqual(result["gaps"][0]["source"], "empty/measured")

    def test_grounding_and_immutable_reader(self):
        with self.assertRaises(ValueError):
            AuthoringState(CONTRACT).update({"id": "1"}, {**BASE, "readers": [{**READER, "basis": "invented"}]})
        state = AuthoringState(CONTRACT).update({"id": "1", "x": 1, "result": 2}, BASE)
        with self.assertRaises(ValueError):
            state.update({"id": "2"}, {"readers": [{**READER, "observed": True}]})

    def test_constant_reader_rejected_on_update_and_suppressed_on_archived_replay(self):
        episode = {"id": "H01", "x": True, "result": True}
        for observed in (True, None, "$episode.id", ["at", "$episode", "id"],
                         ["literal", "$episode.result"], ["eq", "$episode.result", "$episode.result"],
                         ["if", True, True, "$episode.result"], ["or", True, "$episode.result"]):
            with self.subTest(observed=observed):
                reader = {**READER, "observed": observed}
                with self.assertRaisesRegex(ValueError, "recorded result"):
                    AuthoringState(CONTRACT).update(episode, {**BASE, "readers": [reader]})
                legacy = AuthoringState(CONTRACT, {"H01": episode}, {"value": QUESTION},
                                        {"measured": reader}, {"old": candidate(True) | {"when": True}})
                row = legacy.read()["value"]
                self.assertEqual(row["evidence"], [])
                self.assertEqual(row["live"][0]["matches"], [])
                self.assertEqual(row["gaps"][0]["source"], "H01/measured")

    def test_graded_submission_requires_its_verdict_and_preserves_partial_feedback(self):
        clause = "Correct feedback confirms the submission. Incorrect feedback excludes it."
        reader = {**READER, "basis": clause, "context": {"path": "$episode.input.path"},
                  "observed": "$episode.submitted", "relation": ["if", "$episode.feedback.correct", "eq", "ne"]}
        base = {"input": {"path": "example.py"}, "submitted": "core"}
        episodes = [{**base, "id": "wrong", "feedback": {"correct": False}},
                    {**base, "id": "right", "submitted": "quality", "feedback": {"correct": True}},
                    {**base, "id": "ungraded"}]
        state = AuthoringState(clause)
        patch = {"questions": [QUESTION], "readers": [reader], "candidates": [candidate("core"), candidate("quality")]}
        for i, episode in enumerate(episodes):
            state = state.update(episode, patch if i == 0 else {})
        row = state.read()["value"]
        self.assertEqual([(o["relation"], o["value"]) for o in row["evidence"]], [("ne", "core"), ("eq", "quality")])
        self.assertEqual(row["evidence"][0]["fields"], ["/feedback/correct", "/submitted"])
        self.assertEqual(row["gaps"][0]["source"], "ungraded/measured")
        self.assertEqual(row["live"][0]["matches"], ["right/measured"])
        self.assertEqual(row["live"][0]["undecided"], ["wrong/measured"])
        for edited in ({"relation": "eq"}, {"when": ["not", "$episode.feedback.correct"], "relation": "eq"}):
            with self.subTest(edited=edited):
                with self.assertRaisesRegex(ValueError, "Repair reader"):
                    AuthoringState(clause).update(episodes[0], {**patch, "readers": [{**reader, **edited}]})

    def test_event_fields_guarded_constants_and_missing_previous(self):
        reader = {**READER, "each": "$episode.steps", "context": {"before": "$event.before"},
                  "observed": True, "when": "$event.confirmed"}
        episode = {"id": "H", "steps": [{"before": 0, "confirmed": False},
                                        {"before": 1, "confirmed": True}, {"before": 2}]}
        state = AuthoringState(CONTRACT).update(episode, {**BASE, "readers": [reader]})
        row = state.read()["value"]
        self.assertEqual([(o["source"], o["fields"]) for o in row["evidence"]],
                         [("H/measured/2", ["/steps/1/confirmed"])])
        self.assertEqual(row["gaps"][0]["source"], "H/measured/3")
        reader = {**reader, "context": {}, "observed": "$previous", "when": True}
        state = AuthoringState(CONTRACT).update(episode, {**BASE, "readers": [reader]})
        row = state.read()["value"]
        self.assertEqual(row["gaps"][0]["source"], "H/measured/1")
        self.assertEqual(row["evidence"][0]["fields"], ["/steps/0"])

    def test_context_only_branch_and_fabricated_event_do_not_license_an_observation(self):
        reader = {**READER, "observed": ["if", "$episode.x", True, "$episode.result"]}
        with self.assertRaisesRegex(ValueError, "outside the pre-decision context"):
            AuthoringState(CONTRACT).update({"id": "H", "x": True, "result": None}, {**BASE, "readers": [reader]})
        state = AuthoringState(CONTRACT).update({"id": "H", "x": False, "result": None}, {**BASE, "readers": [reader]})
        evidence = state.read()["value"]["evidence"]
        self.assertEqual([o["fields"] for o in evidence], [["/result", "/x"]])
        self.assertIsNone(evidence[0]["value"])
        mixed = {**READER, "each": ["list", True, "$episode.result"], "observed": "$event", "context": {}}
        state = AuthoringState(CONTRACT).update({"id": "H", "result": False}, {**BASE, "readers": [mixed]})
        row = state.read()["value"]
        self.assertEqual([(o["source"], o["fields"]) for o in row["evidence"]], [("H/measured/2", ["/result"])])

    def test_thinking_client_can_abstain_on_an_uninformative_first_episode(self):
        payload = {"contract": CONTRACT, "questions": [], "readers": [], "new_episode": {"id": "H"}}
        _, schema = packet(payload)
        self.assertIn(["retain"], [s["properties"]["op"]["enum"] for s in schema["anyOf"]])
        self.assertEqual(expand({"op": "retain"}, payload), {})

    def test_reader_admission_checks_its_own_replay_and_rolls_back(self):
        episode = {"id": "H1", "x": True, "result": True, "steps": [{"action": {"name": "pack"}}]}
        state = AuthoringState(CONTRACT).update(episode, BASE)
        for edits, reason in [
            ({"when": ["eq", ["contains", "body", "b"], "yes"]}, "incompatible types"),
            ({"when": ["eq", "$episode.steps", "serialized list"]}, "array and string"),
            ({"observed": ["pluck", "$episode.x", "flag"]}, "operand type for pluck"),
            ({"observed": ["pluck", "$episode.steps", "0.action.name"]}, "0.action.name"),
            ({"observed": "$event.after"}, "Invalid reference"),
            ({"when": ["eq", 1, 2]}, "always false"),
        ]:
            with self.subTest(edits=edits), self.assertRaisesRegex(ValueError, reason):
                state.update({**episode, "id": "H2"}, {"readers": [{**READER, **edits, "id": "broken"}]})
        self.assertEqual(list(state.readers), ["measured"])
        self.assertEqual(list(state.episodes), ["H1"])

    def test_dormant_reader_waits_then_activates_with_its_candidate(self):
        reader = {**READER, "each": "$episode.events", "when": "$event.accepted",
                  "context": {"x": "$event.x"}, "observed": "$event.result"}
        patch_data = {**BASE, "readers": [reader], "candidates": [candidate("$context.x")]}
        early = {"id": "early", "events": [{"accepted": False}]}
        state, readout = AuthoringState(CONTRACT).apply(early, patch_data)
        row = readout["value"]
        self.assertEqual(row["reader_health"]["measured"], dict(status="dormant", selected=1, guard_matches=0,
                                                                  observations=0, gaps=0, errors={}))
        self.assertEqual((row["bindings"], row["live"], len(row["pending"])), ({}, [], 1))
        late = {"id": "late", "events": [{"accepted": True, "x": False, "result": False}]}
        updated, readout = state.apply(late, {})
        row = readout["value"]
        self.assertEqual(row["reader_health"]["measured"]["status"], "active")
        self.assertEqual(row["live"][0]["matches"], ["late/measured/1"])
        self.assertEqual(row["pending"], [])
        # Proposing on a nonmatching new episode still sees the earlier positive example.
        delayed = AuthoringState(CONTRACT).update(late, {}).update(early, patch_data)
        self.assertEqual(delayed.read()["value"]["evidence"], row["evidence"])
        self.assertEqual(updated.read(), readout)

    def test_candidate_bindings_are_question_local_and_present_together(self):
        episode = {"id": "H", "x": {"inner": True}, "result": True}
        second = {"id": "other", "question": "Which other value?"}
        state = AuthoringState(CONTRACT).update(episode, {**BASE, "questions": [QUESTION, second]})
        cases = [candidate("$context.absent"), candidate(["at", "$context", "absent"]),
                 {**candidate(True), "when": "$context.absent"},
                 {"question": "other", "predict": "$context.x"}]
        for proposal in cases:
            with self.subTest(proposal=proposal), self.assertRaisesRegex(ValueError, "no eligible reader binds"):
                state.update(episode, {"candidates": [proposal]})
        other_reader = {**READER, "id": "second", "context": {"y": "$episode.x"}}
        with self.assertRaisesRegex(ValueError, "together"):
            state.update(episode, {"readers": [other_reader], "candidates": [candidate(["list", "$context.x", "$context.y"])]})
        with self.assertRaisesRegex(ValueError, "no executable example"):
            state.update(episode, {"candidates": [candidate("$context.x.typo")]})
        good = state.update(episode, {"candidates": [candidate("$context.x.inner"), candidate(["literal", "$context.absent"])]})
        self.assertEqual(len(good.candidates), 2)
        self.assertFalse(state.candidates)

    def test_first_guard_hit_requests_repair_and_quarantines_invalid_reader(self):
        question = {**QUESTION, "boolean_class": {"features": ["x"], "max_inputs": 1, "basis": CONTRACT}}
        waiting = {**READER, "when": "$episode.ready", "observed": "$episode.label"}
        corrected = {**waiting, "id": "fixed", "observed": "$episode.correct"}
        episodes = [{"id": "1", "ready": False}, {"id": "2", "ready": True, "x": True, "label": "A", "correct": True}]
        replies = [{"questions": [question], "readers": [waiting]}, {"readers": [corrected]}]
        def complete(endpoint, model, messages, *args):
            if len(replies) == 1:
                payload = json.loads(messages[1]["content"])
                self.assertIn("measured", payload["repair_request"])
                health = payload["previous"]["value"]["reader_health"]["measured"]
                self.assertEqual((health["status"], health["example"]["stage"]), ("invalid", "boolean_class"))
            return {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(replies.pop(0))}}]}
        with TemporaryDirectory() as folder, patch("skillstate.author.complete", side_effect=complete):
            _, readout = run(SimpleNamespace(model="test", endpoint="http://unused", legacy=True, out=Path(folder)), CONTRACT, episodes, None)
        row = readout["value"]
        self.assertEqual([o["source"] for o in row["evidence"]], ["2/fixed"])
        self.assertEqual(row["reader_health"]["fixed"]["status"], "active")

    def test_thinking_retries_replay_errors_and_resumes_dormant_state(self):
        reader = {**READER, "when": "$episode.ready"}
        bad = {**BASE, "readers": [{**READER, "observed": "$episode.missing"}]}
        good = {**BASE, "readers": [reader], "candidates": [candidate("$context.x")]}
        episodes = [{"id": "1", "ready": False, "x": True}, {"id": "2", "ready": True, "x": False, "result": False}]
        def response(obj):
            return {"model": "test-model", "thinking_metadata": {}, "choices": [{"finish_reason": "stop",
                    "message": {"reasoning_content": "check", "content": json.dumps(obj)}}]}
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(model="test-model", endpoint="http://unused", thinking=True, legacy=True, out=Path(folder))
            with patch("skillstate.author.complete_patch", side_effect=[response(bad), response(good), response({})]) as client:
                _, final = run(args, CONTRACT, episodes, None)
                self.assertIn("missing", client.call_args_list[1].args[2][-1]["content"])
                calls = [json.loads(s) for s in (args.out / "calls.jsonl").read_text().splitlines()]
                self.assertEqual([c["accepted"] for c in calls], [False, True, True])
                self.assertEqual(calls[1]["reader_status"], {"measured": "dormant"})
                first = json.loads((args.out / "rounds" / "0001.json").read_text())
                self.assertEqual(first["readout"]["value"]["reader_health"]["measured"]["status"], "dormant")
                self.assertEqual(final["value"]["reader_health"]["measured"]["status"], "active")
                self.assertEqual(run(args, CONTRACT, episodes, None)[1], final)
                self.assertEqual(client.call_count, 3)

    def test_model_retry_resume_and_refusal_of_changed_inputs(self):
        episodes = [{"id": "1", "x": False, "result": False}, {"id": "2", "x": True, "result": True}]
        def reply(obj):
            return {"model": "test-model", "choices": [{"finish_reason": "stop",
                    "message": {"content": json.dumps(obj)}}]}
        ungrounded = {**BASE, "readers": [{**READER, "observed": True}]}
        responses = [reply({"skill": "unverified free text"}), reply(ungrounded), reply(BASE),
                     reply({"candidates": [candidate(True), candidate("$context.x")]})]
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(model="test-model", endpoint="http://unused", legacy=True, out=Path(folder))
            with patch("skillstate.author.complete", side_effect=responses) as client:
                _, result = run(args, CONTRACT, episodes, None)
                self.assertEqual(client.call_count, 4)
                self.assertIn("recorded result", client.call_args_list[2].args[2][-1]["content"])
                _, replay = run(args, CONTRACT, episodes, None)
                self.assertEqual(client.call_count, 4)
            self.assertEqual(replay, result)
            self.assertEqual((args.out / "SKILL.md").read_text(encoding="utf-8"), render(result))
            with self.assertRaisesRegex(ValueError, "different inputs"):
                run(args, CONTRACT, episodes[::-1], None)
