import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from skillstate import author, bench_prompts, targeted


class BenchPromptTests(unittest.TestCase):
    def test_snapshot_bytes_match_the_native_qwen_one_export(self):
        expected = {
            "MX01": "5dcc91b4d0f646e79b0a18af59386e440f0cf9e8f2d7eadadc252868ae081a8d",
            "GB01": "41af5f9396c8c3fb470c41b1b730a5cb0db0ffee4b90cdbc7912c6193d7b4cd7",
            "W01": "51f9a294712a872158703715c58fa5dfbca330fadcea9c65ef0747eed52915d1",
            "P01": "2a65c944258b18dc7a9ab48f48a7ca846a327f982f377685f9ea72e39164885d",
        }
        self.assertEqual({case: bench_prompts.load_prompt(case).sha256 for case in bench_prompts.FAMILIES}, expected)

    def test_pinned_system_survives_every_stage_and_retry_on_both_transports(self):
        native = bench_prompts.load_prompt("GB01")
        for thinking in (False, True):
            with self.subTest(thinking=thinking), TemporaryDirectory() as out:
                config = SimpleNamespace(out=Path(out), endpoint="http://unused", model="test",
                                         thinking=thinking, bench_prompt=native)
                def respond(endpoint, model, messages, *args):
                    self.assertEqual(messages[0], {"role":"system", "content":native.system})
                    self.assertEqual([m["role"] for m in messages[1:]], ["user"] * (len(messages)-1))
                    self.assertIn("Internal step instruction", messages[1]["content"])
                    self.assertEqual(len(messages), 2 if args[-1] == 1 else 3)
                    content = {"ok": args[-1] == 2}
                    return {"model":"test", "thinking_metadata":{"tokens":1},
                            "choices":[{"finish_reason":"stop", "message":{"content":json.dumps(content)}}]}
                def check(proposal):
                    if not proposal["ok"]:
                        raise ValueError("Repair this step")
                    return True
                transport = "complete_structured" if thinking else "complete"
                with patch.object(targeted, transport, side_effect=respond):
                    for stage in ("signal", "acquisition", "reader", "rule", "procedure"):
                        self.assertEqual(targeted.request(config,"one",stage,"Internal step instruction",{},
                                                          {"type":"object"},check),(True,None))
                calls = [json.loads(l) for l in (config.out/"calls.jsonl").read_bytes().splitlines()]
                self.assertEqual(len(calls),10)
                self.assertEqual({c["system_prompt_sha256"] for c in calls},{native.sha256})

    def test_automatic_routing_anchors_the_public_goal_during_grounded_acquisition(self):
        for instance, family in bench_prompts.FAMILIES.items():
            native = bench_prompts.load_prompt(instance)
            with self.subTest(instance=instance), TemporaryDirectory() as tmp:
                out = Path(tmp)/"out"
                training = Path(tmp)/family/instance/"training.jsonl"
                training.parent.mkdir(parents=True)
                training.write_text('{"id":"one","steps":[{"before":0,"after":1}]}\n')
                argv = ["author","--trajectories",str(training),"--out",str(out),"--model","test","--evidence-only"]
                def respond(endpoint, model, messages, cap, fmt, attempt):
                    self.assertEqual(messages[0]["content"],native.system)
                    self.assertIn(native.objective,messages[1]["content"])
                    props = fmt["json_schema"]["schema"]["properties"]
                    self.assertNotIn("question",props)
                    spec = {"plan":"transition $event.after","inputs":["$event.before"],"basis":"s1","local_signals":[]}
                    return {"model":"test","choices":[{"finish_reason":"stop","message":{"content":json.dumps(spec)}}]}
                with patch("sys.argv",argv), patch.object(targeted,"complete",side_effect=respond) as model:
                    author.main()
                    author.main()
                    model.assert_called_once()
                body = (out/"system-prompt.txt").read_bytes()
                self.assertEqual(body,native.system.encode())
                manifest = json.loads((out/"manifest.json").read_bytes())["author_prompt"]
                self.assertEqual(manifest["sha256"],hashlib.sha256(body).hexdigest())
                self.assertEqual(manifest["bench_revision"],bench_prompts.REVISION)
                self.assertEqual(json.loads((out/"target.json").read_bytes())["question"],native.objective)
                (out/"system-prompt.txt").write_bytes(body+b"!")
                with patch("sys.argv",argv), self.assertRaisesRegex(ValueError,"Saved system prompt"):
                    author.main()
