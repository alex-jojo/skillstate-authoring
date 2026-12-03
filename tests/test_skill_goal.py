import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from skillstate import author, membership, targeted
from skillstate.authoring import AuthoringState
from skillstate.patch_wire import clauses


GOAL = "Write when each available token belongs in the selection."
PUBLIC = "\n".join([
    GOAL,
    "Each decision uses at most one Boolean attribute.",
    "The first successful placement of a required token earns 1.",
    "A first placement of an unwanted token earns 0.",
    "An accepted submission identifies exactly the required tokens.",
    "Place exactly one copy of every required token and then finish.",
    "Use place to add a token.",
])


def example(eid, rush, tokens, accepted):
    steps = []
    chosen = []
    for token in tokens:
        chosen.append(token)
        steps.append({"action":{"kind":"place","arguments":{"token":token}},
                      "observation":{"ok":True,"points":int(token=="z" and rush and chosen.count(token)==1),
                                     "chosen":list(chosen)}})
    steps.append({"action":{"kind":"finish"}, "observation":{"ok":True,"points":0,"chosen":chosen}})
    return {"id":eid,"initial":{"flags":{"rush":rush},"catalog":{"z":"Zero","y":"Yankee"}},
            "steps":steps,"terminal":{"accepted":accepted}}


class SkillGoalTests(unittest.TestCase):
    def test_goal_controls_induction_and_final_writing_across_resume(self):
        episodes = [example("A", True, ["z"], True), example("B", False, ["y"], False),
                    example("C", False, [], True)]
        lookup = {v:k for k,v in clauses(PUBLIC).items()}
        stages = []
        def respond(endpoint, model, messages, cap, fmt, attempt):
            stage = fmt["json_schema"]["name"]
            stages.append(stage)
            fields = fmt["json_schema"]["schema"]
            data = json.loads(messages[1]["content"])
            if stage=="signal":
                plan = next(p for p in data["plans"] if p.startswith("first_successful_per_argument"))
                result = {"plan":plan}
            elif stage=="acquisition":
                result = {"plan":data["plans"][0],"inputs":["$episode.initial.flags","$event.action.arguments.token"],
                          "local_signals":["$event.observation.chosen"],"episode_signals":["$episode.terminal.accepted"],
                          "basis":lookup["The first successful placement of a required token earns 1."],"question":GOAL}
            else:
                self.assertEqual(data["skill_goal"], {"objective":GOAL,"author_instructions":PUBLIC})
                if stage=="interpret_evidence":
                    result = {"binding":"p1","positive_score":1,
                              "local_basis":lookup["The first successful placement of a required token earns 1."],
                              "negative_basis":lookup["A first placement of an unwanted token earns 0."],
                              "bound_basis":lookup["Each decision uses at most one Boolean attribute."],
                              "exact_set_basis":lookup["An accepted submission identifies exactly the required tokens."],
                              "quantity_basis":lookup["Place exactly one copy of every required token and then finish."]}
                elif stage=="membership_rule":
                    # The menu includes false alternatives. A contradicted model proposal needs repair.
                    self.assertGreater(len(fields["properties"]["include_when"]["enum"]), 1)
                    if data["member"]=="z":
                        result = {"include_when":"NOT rush" if attempt==1 else "rush"}
                    else:
                        result = {"include_when":"never"}
                else:
                    self.assertEqual(stage,"write_skill")
                    self.assertIn("| z | rush |",data["verified_draft"])
                    result = {"selection_instruction":lookup["Use place to add a token."],
                              "completion_instruction":lookup["Place exactly one copy of every required token and then finish."]}
            return {"model":model,"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}]}
        with TemporaryDirectory() as folder:
            cfg = SimpleNamespace(out=Path(folder),model="toy",endpoint="offline")
            with patch.object(targeted,"complete",side_effect=respond) as calls:
                author.run(cfg,PUBLIC,episodes,None)
                count = calls.call_count
                before = (cfg.out/"SKILL.md").read_bytes()
                author.run(cfg,PUBLIC,episodes,None)
                self.assertEqual(calls.call_count,count)
                self.assertEqual((cfg.out/"SKILL.md").read_bytes(),before)
            state = json.loads((cfg.out/"state.json").read_bytes())
            self.assertEqual(state["skill_goal"]["objective"],GOAL)
            self.assertEqual(state["observation_schema"]["output"]["description"],"$event.observation.points")
            self.assertNotIn("rule",stages)
            report = state["skill_induction"]
            self.assertEqual(report["rules"],{"z":"rush","y":"never"})
            self.assertTrue(all(c["matches"] for c in report["terminal_checks"]))
            self.assertEqual(len(report["terminal_checks"]),3)
            self.assertFalse(any(ref=="B step 2" for rows in report["labels"].values() for _,_,ref in rows))
            self.assertIn("one extra y",before.decode())
            self.assertIn("## Procedure",before.decode())
            first = json.loads((cfg.out/"rounds/0001.json").read_bytes())["progress"]["induction"]
            self.assertEqual(first["rules"],{})
            self.assertGreater(len(first["survivors"]["z"]),1)

    def test_conflicting_terminal_combination_withdraws_the_operational_table(self):
        report = {"terminal_checks":[{"source":"B step 2","matches":False}]}
        result = membership.render(GOAL,report)
        self.assertIn("Unresolved",result)
        self.assertNotIn("## Applicability",result)

    def test_uninterpreted_process_metric_cannot_become_a_skill_prediction(self):
        state = AuthoringState(PUBLIC)
        ep = example("A",True,["z"],True)
        interface = {"question":GOAL,"feedback":"direct","output":{"type":"number"}}
        with patch.object(targeted,"request") as model:
            change, diagnostic = targeted.propose_rule(None,state,ep,interface,{"bindings":[]}, {"objective":GOAL})
        self.assertEqual(change,{})
        self.assertIn("interpretation",diagnostic)
        model.assert_not_called()

    def test_generic_claim_replays_its_scope_and_outcome_together(self):
        contract = "Explain the observed consequences of the available commands."
        interface = {"question":contract,"feedback":"direct","unit":"event",
                     "inputs":{"command":{"type":"string","description":"Requested command"}},
                     "output":{"type":"string","description":"Operation status"}}
        episode = {"id":"one","moves":[{"request":"start","result":"done"},{"request":"end","result":"rejected"}]}
        state, readout = AuthoringState(contract).apply(episode, {
            "questions":[{"id":"target","question":contract,"target":interface}],
            "readers":[{"id":"r1","question":"target","basis":contract,"each":"$episode.moves",
                        "context":{"command":"$event.request"},"observed":"$event.result"}]})
        def respond(endpoint,model,messages,cap,fmt,attempt):
            self.assertEqual(fmt["json_schema"]["name"],"local_rule")
            guard = ["eq","$context.command","start"] if attempt==2 else True
            result = {"op":"local_rule","applies_when":guard,"consequence":"done"}
            return {"model":model,"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}]}
        with TemporaryDirectory() as folder:
            cfg = SimpleNamespace(out=Path(folder),model="toy",endpoint="offline")
            with patch.object(targeted,"complete",side_effect=respond) as model:
                change, error = targeted.propose_rule(cfg,state,episode,interface,readout["target"],
                                                      {"objective":contract,"author_instructions":contract})
            self.assertIsNone(error)
            self.assertEqual(model.call_count,2)
            _, checked = state.apply(episode,change)
            self.assertEqual(checked["target"]["live"][0]["matches"],["one/r1/1"])
