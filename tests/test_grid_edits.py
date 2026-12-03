import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from skillstate import grid_edits
from skillstate.author import run
from skillstate.expressions import evaluate, validate
from skillstate.patch_wire import wire_grammar


class GridEditsTests(unittest.TestCase):
    layout = {"rows": 1, "columns": 2, "buttons": "XY", "groups": ["mark", "mark"]}
    public = {"rows": 1, "columns": 2, "state_order": "XY",
              "tiles": [{"row": 1, "column": 2, "button": "Y", "glyph": "mark"},
                        {"row": 1, "column": 1, "button": "X", "glyph": "mark"}]}
    target = {"unit": "event", "feedback": "transition", "question": "How does the strip change?",
              "inputs": {"start": {"type": "string", "description": "Original strip", "scope": "unit"},
                         "key": {"type": "string", "description": "Control", "scope": "unit"}},
              "output": {"type": "string", "description": "Resulting strip"}}
    rules = {"mark": {"0": ["0,1"], "1": []}}

    def test_geometry_and_execution(self):
        self.assertEqual(grid_edits.public_layout(json.dumps(self.public)), self.layout)
        self.assertIsNone(grid_edits.public_layout(json.dumps({**self.public, "state_order": "YX"})))
        program = {"layout": self.layout, "flips": self.rules}
        expr = ["grid_edits", "$context.s", "$context.b", ["literal", program]]
        validate(expr, {"context"}, "string")
        for board, key, expected in [("00","X","01"), ("00","Y","00"), ("11","X","11"), ("01","X","00")]:
            self.assertEqual(evaluate(expr, {"context": {"s": board, "b": key}}), expected)
        for edits in [["0,2"], ["0,0","0,0"], ["1,0"]]:
            with self.assertRaises(ValueError):
                grid_edits.validate_program({"layout": self.layout, "flips": {"mark": {"0": edits, "1": []}}})

    def test_insufficient_and_conflicting_evidence(self):
        def obs(board, button, after):
            return {"source":"t", "relation":"eq", "context":{"s":board,"b":button}, "value":after}
        records = [obs("00","Y","00"), obs("11","Y","11")]
        self.assertTrue(grid_edits.observations(self.layout, records)[-1])
        records += [obs("00","X","01"), obs("11","X","11")]
        self.assertEqual(grid_edits.observations(self.layout, records)[-1], [])
        self.assertIsNone(grid_edits.observations(self.layout, records + [obs("01","X","01")]))

    def test_verified_branch_table_is_the_rendered_skill_and_resume_reuses_it(self):
        contract = "The buttons share an update. Clip positions outside the strip.\n" + json.dumps(self.public)
        def event(board, key, result):
            return {"before":board, "pressed":key, "after":result}
        episodes = [{"id":"t1", "moves":[event("00","X","01"),event("10","X","10")]},
                    {"id":"t2", "moves":[event("00","Y","00"),event("11","Y","11")]},
                    {"id":"t3", "moves":[event("01","X","00")]}]
        reader = {"basis":"s1", "each":"$episode.moves", "inputs":{"start":"$event.before","key":"$event.pressed"},
                  "observed":"$event.after"}
        responses = [reader, {"group_by":"glyph","condition":"unconditional"},
                     {"group_by":"all_buttons","condition":"original_clicked_bit"}]
        def model(endpoint, model, messages, cap, fmt, attempt):
            if fmt["json_schema"]["name"] == "procedure":
                self.assertIn("root ::=", wire_grammar(fmt["json_schema"]["schema"]))
                data = json.loads(messages[1]["content"])
                self.assertEqual(sum(r["count"] for r in data["edit_observations"]), 4)
                if attempt == 2:
                    self.assertIn("disagree about in-bounds offset", messages[-1]["content"])
            return {"model":"test","choices":[{"finish_reason":"stop","message":{"content":json.dumps(responses.pop(0))}}]}
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(out=Path(folder), model="test", endpoint="http://unused", target=self.target)
            with patch("skillstate.targeted.complete", side_effect=model) as mocked:
                _, rows = run(args,contract,episodes,None)
                self.assertEqual(run(args,contract,episodes,None)[1], rows)
                self.assertEqual(mocked.call_count,3)
            self.assertEqual(len(rows["target"]["live"][0]["matches"]),5)
            skill = (args.out/"SKILL.md").read_text(encoding="utf-8")
            self.assertIn("| mark | X, Y | cell 1 column right | none |",skill)
            self.assertIn("simultaneously",skill)
            first = json.loads((args.out/"rounds/0001.json").read_bytes())
            self.assertIn("Waiting", first["progress"]["rule_error"])
