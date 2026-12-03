"""Verify the four bundled author prompts against an editable install of the pinned bench checkout."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skillstate.bench_prompts import FAMILIES, OBJECTIVES, REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh the snapshots from the pinned baseline")
    args = parser.parse_args()
    from skill_experiments import bool_skills, family_inputs

    bench = Path(family_inputs.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "-C", str(bench), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        parser.error(f"Expected the editable bench checkout at {REVISION}, found {revision}")
    snapshots = {}
    for instance, family in FAMILIES.items():
        adapter = bool_skills.evidence(instance) if family == "boolean" else family_inputs.FamilyInputs(family, instance)
        messages = adapter.induction_messages(instance)
        systems = [m["content"] for m in messages if m["role"] == "system"]
        if len(systems) != 1 or OBJECTIVES[instance] not in systems[0]:
            raise ValueError(f"Check the native author interface for {instance}")
        snapshots[instance] = systems[0].encode("utf-8")

    for instance, data in snapshots.items():
        dest = ROOT / "skillstate" / "prompts" / (instance + ".txt")
        if args.write:
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
        elif dest.read_bytes() != data:
            raise ValueError(f"{instance} differs from the native qwen_one system message")
        print(f"{instance}: {len(data)} bytes match bench {revision[:8]}")


if __name__ == "__main__":
    main()
