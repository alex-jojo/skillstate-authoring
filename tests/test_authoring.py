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
        state = AuthoringState(CONTRACT).update({"id": "empty"}, {**BASE, "candidates": [candidate(True)]})
        result = state.read()["value"]
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["live"][0]["matches"], [])
        self.assertEqual(result["gaps"][0]["source"], "empty/measured")

    def test_grounding_and_immutable_reader(self):
        with self.assertRaises(ValueError):
            AuthoringState(CONTRACT).update({"id": "1"}, {**BASE, "readers": [{**READER, "basis": "invented"}]})
        state = AuthoringState(CONTRACT).update({"id": "1"}, BASE)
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
                bad = AuthoringState(clause).update(episodes[0], {**patch, "readers": [{**reader, **edited}]})
                self.assertEqual(bad.read()["value"]["evidence"], [])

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
        for value, expected in ((True, []), (False, ["/result", "/x"])):
            state = AuthoringState(CONTRACT).update({"id": "H", "x": value, "result": None},
                                                    {**BASE, "readers": [reader]})
            evidence = state.read()["value"]["evidence"]
            self.assertEqual([o["fields"] for o in evidence], [expected] if expected else [])
            if evidence:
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

    def test_model_retry_resume_and_refusal_of_changed_inputs(self):
        episodes = [{"id": "1", "x": False, "result": False}, {"id": "2", "x": True, "result": True}]
        def reply(obj):
            return {"model": "test-model", "choices": [{"finish_reason": "stop",
                    "message": {"content": json.dumps(obj)}}]}
        ungrounded = {**BASE, "readers": [{**READER, "observed": True}]}
        responses = [reply({"skill": "unverified free text"}), reply(ungrounded), reply(BASE),
                     reply({"candidates": [candidate(True), candidate("$context.x")]})]
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(model="test-model", endpoint="http://unused", out=Path(folder))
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
