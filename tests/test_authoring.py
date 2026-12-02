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

    def test_model_retry_resume_and_refusal_of_changed_inputs(self):
        episodes = [{"id": "1", "x": False, "result": False}, {"id": "2", "x": True, "result": True}]
        def reply(obj):
            return {"model": "test-model", "choices": [{"finish_reason": "stop",
                    "message": {"content": json.dumps(obj)}}]}
        responses = [reply({"skill": "unverified free text"}), reply(BASE),
                     reply({"candidates": [candidate(True), candidate("$context.x")]})]
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(model="test-model", endpoint="http://unused", out=Path(folder))
            with patch("skillstate.author.complete", side_effect=responses) as client:
                _, result = run(args, CONTRACT, episodes, None)
                self.assertEqual(client.call_count, 3)
                _, replay = run(args, CONTRACT, episodes, None)
                self.assertEqual(client.call_count, 3)
            self.assertEqual(replay, result)
            self.assertEqual((args.out / "SKILL.md").read_text(encoding="utf-8"), render(result))
            with self.assertRaisesRegex(ValueError, "different inputs"):
                run(args, CONTRACT, episodes[::-1], None)
