import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from skillstate import acquisition, author, targeted
from skillstate.authoring import AuthoringState
from skillstate.grid_edits import observations


class GroundedAcquisitionTests(unittest.TestCase):
    def test_typed_event_target_also_rejects_broadcasting_an_episode_verdict(self):
        ep = {"id": "sample", "initial": "q", "results": [{"action": {"choice": "a"},
              "observation": {"correct": False}}], "terminal": {"accepted": True}}
        target = {"question": "Which choice is correct?", "unit": "event", "feedback": "graded",
                  "inputs": {"prompt": {"type": "string", "description": "Public prompt"}},
                  "output": {"type": "string", "description": "Choice"}}
        choices, _, _ = targeted.reader_options(target, ep, "Observe the verdict.")
        selection = {"each": "$episode.results", "inputs": {"prompt": "$episode.initial"},
                     "observed": "$event.action.choice", "verdict": "$episode.terminal.accepted", "basis": "s1"}
        with self.assertRaisesRegex(ValueError, "cannot grade every event"):
            targeted.reader_patch(selection, choices, target, "Observe the verdict.", 1)

    def test_first_success_is_episode_local_and_final_grade_has_no_event_index(self):
        contract = "Only the first successful placement of each symbol is scored."
        def move(symbol, ok, score):
            return {"action": {"kind": "place", "args": {"symbol": symbol}},
                    "observation": {"ok": ok, "points": score}}
        close = {"action": {"kind": "finish", "args": {}}, "observation": {"ok": True, "points": 0}}
        ep = {"id": "one", "initial": {"request": "A"}, "moves": [
              move("x", False, 0), move("x", True, 1), move("x", True, 0), move("y", True, 0), close],
              "outcome": {"passed": False}}
        c, = acquisition.catalog(ep)
        self.assertFalse(any(p["verdict"] == "$event.observation.ok" for p in c["plans"].values()))
        selection = {"plan": "first_successful_per_argument $event.observation.points $event.action.args.symbol",
                     "inputs": ["$episode.initial.request"], "basis": "s1", "local_signals": [],
                     "episode_signals": ["$episode.outcome.passed"]}
        target, reader, signals = acquisition.compile_selection(selection, c, contract, contract, 1)
        questions = [{"id": "target", "question": contract, "target": target}]
        state, _ = AuthoringState(contract).apply(ep, {"questions": questions, "readers": [reader]})
        state, rows = state.apply({**ep, "id": "two"}, {})
        self.assertEqual([(o["event_index"], o["value"]) for o in rows["target"]["evidence"]],
                         [(1, 1), (3, 0)] * 2)
        self.assertEqual(targeted.coverage(state, rows["target"], target)["two"],
                         {"status": "covered", "observed": 2, "expected": 2, "total_events": 5})
        frames = list(acquisition.feedback_frames(ep, signals))
        self.assertEqual([r["event_index"] for r in frames], [0, 1, 2, 3, 4, None])
        self.assertEqual(frames[-1]["fields"], {"/outcome/passed": False})
        self.assertFalse(any("/outcome/passed" in r["fields"] for r in frames[:-1]))
        self.assertEqual(frames[2]["fields"], {"/moves/2/observation/points": 0})
        incomplete = {**ep, "id": "missing", "moves": [move("x", True, 1), move("x", True, 0)]}
        del incomplete["moves"][0]["observation"]["ok"]
        _, later = state.apply(incomplete, {})
        self.assertFalse(any(o["episode_id"] == "missing" for o in later["target"]["evidence"]))

    def test_previous_snapshot_has_no_future_fields_and_terminal_is_separate(self):
        contract = "Record the outcome for the chosen operation."
        ep = {"id": "job", "initial": {"stock": "raw"}, "moves": [
            {"action": {"name": "make"}, "result": {"status": "done", "parts": ["a"]}},
            {"action": {"name": "close"}, "result": {"status": "rejected"}}], "terminal": {"accepted": False}}
        c, = acquisition.catalog(ep)
        self.assertNotIn("direct $event.result.parts", c["plans"])
        selection = {"plan": "direct $event.result.status",
                     "inputs": ["$episode.initial.stock", "$past.result.parts"], "basis": "s1",
                     "local_signals": ["$event.result.parts"], "episode_signals": ["$episode.terminal.accepted"]}
        target, reader, signals = acquisition.compile_selection(selection, c, contract, contract, 1)
        _, rows = AuthoringState(contract).apply(ep, {"questions": [{"id": "target", "question": contract,
                                                       "target": target}], "readers": [reader]})
        a, b = rows["target"]["evidence"]
        self.assertEqual(a["context"]["prior_parts"], [])
        self.assertEqual(a["context"]["initial"], ep["initial"])
        self.assertEqual(a["input_fields"]["initial"], ["/initial"])
        self.assertEqual(b["context"]["prior_parts"], [["a"]])
        self.assertEqual(b["input_fields"]["prior_parts"], ["/moves/0/result/parts"])
        self.assertEqual(b["fields"], ["/moves/1/result/status"])
        self.assertEqual(list(acquisition.feedback_frames(ep, signals))[-1]["scope"], "episode_close")

    def test_empty_prefix_defers_and_resume_uses_the_calibrated_checkpoint(self):
        ep = {"id": "measured", "steps": [{"before": "ab", "after": "ba"}]}
        data = [{"id": "empty", "steps": []}, ep]
        proposal = {"question": "How does the value change?", "plan": "transition $event.after",
                    "inputs": ["$event.before"], "local_signals": [], "basis": "s1"}
        reply = {"model": "test", "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}]}
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(model="test", endpoint="unused", out=Path(folder), evidence_only=True)
            with patch.object(targeted, "complete", return_value=reply) as model:
                state, rows = author.run(args, "Predict the next measurement.", data, None)
                self.assertEqual(model.call_count, 1)
                self.assertEqual(author.run(args, state.contract, data, None)[1], rows)
                self.assertEqual(model.call_count, 1)
            self.assertEqual(json.loads((args.out/"rounds/0001.json").read_bytes())["patch"], {})
            self.assertEqual(rows["target"]["evidence"][0]["value"], "ba")

    def test_signal_choice_controls_the_subsequent_binding_grammar(self):
        ep = {"id": "dial", "moves": [{"before": {"reading": 2, "ticks": 3}, "action": {"switch": "x"},
                                       "after": {"reading": 7, "ticks": 2}}]}
        plan = "transition $event.after.reading"
        def respond(endpoint, model, messages, cap, fmt, attempt):
            schema = fmt["json_schema"]
            if schema["name"] == "signal":
                self.assertIn("transition $event.after.ticks", schema["schema"]["properties"]["plan"]["enum"])
                proposal = {"plan": plan}
            else:
                self.assertEqual(schema["schema"]["properties"]["plan"]["enum"], [plan])
                proposal = {"plan": plan, "question": "What reading follows the adjustment?", "basis": "s1",
                            "inputs": ["$event.action.switch"], "local_signals": []}
            return {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}]}
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(model="test", endpoint="unused", out=Path(folder), evidence_only=True)
            with patch.object(targeted, "complete", side_effect=respond) as model:
                _, rows = author.run(args, "Predict the next reading.", [ep], None)
                self.assertEqual(model.call_count, 2)
            observation, = rows["target"]["evidence"]
            self.assertEqual(observation["context"], {"reading": 2, "switch": "x"})
            self.assertEqual(observation["value"], 7)

    def test_transition_pair_identifies_the_current_board_among_same_type_inputs(self):
        layout = {"rows": 1, "columns": 1, "buttons": ["A"], "groups": ["g"]}
        rows = [{"context": {"start": "0", "current": "1", "goal": "1", "pressed": "A"},
                 "value": "0", "source": "example", "relation": "eq"}]
        self.assertIsNone(observations(layout, rows))
        self.assertEqual(observations(layout, rows, "current")[:2], ("current", "pressed"))
