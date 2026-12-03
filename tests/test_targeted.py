import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from skillstate.author import run


CONTRACT = "Read the instrument after each adjustment."
TARGET = {
    "question": "What is the next reading?",
    "unit": "event", "feedback": "transition",
    "inputs": {"reading": {"type": "number", "scope": "unit", "description": "Reading before this adjustment"}},
    "output": {"type": "number", "description": "Reading after this adjustment"},
}
SELECTION = {"each": "$episode.turns", "basis": "s1", "inputs": {"reading": "$event.before"},
             "observed": "$event.after"}


def episode(name, before):
    return {"id": name, "initial": before, "terminal_reward": 1,
            "turns": [{"before": value, "after": value + 1} for value in [before, before + 1]]}


def reply(proposal):
    return {"model": "test", "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}]}


class TargetFirstTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.args = SimpleNamespace(model="test", endpoint="http://unused", out=self.out, target=TARGET)
        self.episodes = [episode("H01", 0), episode("H02", 8)]

    def calls(self):
        return [json.loads(line) for line in (self.out / "calls.jsonl").read_text().splitlines()]

    def test_deferred_is_backfilled_and_resume_never_calls_model(self):
        self.args.evidence_only = True
        wrong = {**SELECTION, "inputs": {"reading": "$episode.initial"}}
        with patch("skillstate.targeted.complete", side_effect=[reply(wrong)] * 3 + [reply(SELECTION)]) as model:
            _, result = run(self.args, CONTRACT, self.episodes, None)
            first = json.loads((self.out / "rounds/0001.json").read_text())
            self.assertEqual(first["progress"]["coverage"]["H01"]["status"], "pending")
            self.assertEqual(first["progress"]["reader_action"], "deferred")
            self.assertIn("current decision unit", first["progress"]["reader_error"])
            self.assertFalse(any(call["stage"] == "rule" for call in self.calls()))
            self.assertEqual(self.calls()[-1]["episode"], "H02")
            self.assertEqual([o["value"] for o in result["target"]["evidence"]], [1, 2, 9, 10])
            self.assertEqual(json.loads((self.out / "state.json").read_text())["pending_episodes"], [])
            self.assertEqual(result, run(self.args, CONTRACT, self.episodes, None)[1])
            self.assertEqual(model.call_count, 4)

    def test_empty_episode_never_bypasses_target_or_triggers_rule(self):
        item = {"id": "no_decision", "terminal_reward": 1, "turns": []}
        with patch("skillstate.targeted.complete") as model:
            state, rows = run(self.args, CONTRACT, [item], None)
            model.assert_not_called()
        self.assertEqual(list(state.episodes), ["no_decision"])
        self.assertEqual(list(rows), ["target"])
        self.assertEqual(rows["target"]["evidence"], [])
        self.assertEqual(json.loads((self.out / "state.json").read_text())["pending_episodes"], ["no_decision"])

    def test_rules_see_verified_observations_and_use_bound_inputs(self):
        def model(endpoint, model, messages, cap, fmt, attempt):
            data = json.loads(messages[1]["content"])
            if fmt["json_schema"]["name"] == "reader":
                self.assertNotIn("observations", data)
                return reply(SELECTION)
            self.assertEqual(data["bindings"], ["reading"])
            self.assertEqual(len(data["observations"]), 2)
            self.assertEqual(data["observations"][1]["fields"], ["/turns/1/after"])
            return reply({"op": "predict", "predict": "$context.terminal_reward" if attempt == 1
                          else ["plus", "$context.reading", 1]})
        with patch("skillstate.targeted.complete", side_effect=model):
            _, rows = run(self.args, CONTRACT, self.episodes[:1], None)
        self.assertEqual([(c["stage"], c["accepted"]) for c in self.calls()],
                         [("reader", True), ("rule", False), ("rule", True)])
        self.assertEqual(len(rows["target"]["live"][0]["matches"]), 2)

    def test_automatic_target_uses_visible_event_and_failure_is_resumable(self):
        self.args.target = None
        self.args.evidence_only = True
        def first(endpoint, model, messages, cap, fmt, attempt):
            self.assertEqual(fmt["json_schema"]["name"], "acquisition")
            payload = json.loads(messages[1]["content"])
            self.assertEqual(json.loads(payload["ordered_samples"][0]["record"]), {"before": 0, "after": 1})
            self.assertIn("transition $event.after", payload["plans"])
            raise OSError("Endpoint unavailable")
        with patch("skillstate.targeted.complete", side_effect=first), self.assertRaisesRegex(OSError, "Endpoint unavailable"):
            run(self.args, CONTRACT, self.episodes, None)
        self.assertFalse((self.out / "target.json").is_file())
        self.assertFalse((self.out / "rounds/0001.json").exists())
        proposal = {"question": TARGET["question"], "plan": "transition $event.after", "inputs": ["$event.before"],
                    "basis": "s1", "local_signals": [], "episode_signals": ["$episode.terminal_reward"]}
        with patch("skillstate.targeted.complete", return_value=reply(proposal)) as retry:
            run(self.args, CONTRACT, self.episodes, None)
            run(self.args, CONTRACT, self.episodes, None)
            self.assertEqual(retry.call_count, 1)
            self.assertEqual(json.loads((self.out/"target.json").read_bytes())["output"]["type"], "number")
        self.args.target = TARGET
        with self.assertRaisesRegex(ValueError, "different inputs"):
            run(self.args, CONTRACT, self.episodes, None)

    def test_reward_and_future_state_cannot_fill_event_slots(self):
        self.args.evidence_only = True
        proposals = [{**SELECTION, "observed": "$episode.terminal_reward"},
                     {**SELECTION, "inputs": {"reading": "$event.after"}}, SELECTION]
        with patch("skillstate.targeted.complete", side_effect=list(map(reply, proposals))):
            _, rows = run(self.args, CONTRACT, self.episodes, None)
        self.assertEqual([c["accepted"] for c in self.calls()], [False, False, True])
        self.assertEqual(len(rows["target"]["evidence"]), 4)
