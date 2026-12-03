"""Pinned qwen_one author system messages for the four public benchmark instances."""
from dataclasses import dataclass
import hashlib
from pathlib import Path


REVISION = "418a354bcbeb41bfb85989b1cbd3c2f316157de0"
FAMILIES = {"MX01": "boolean", "GB01": "multi_select", "W01": "dependency", "P01": "state_prediction"}
# Each heading is quoted from the corresponding native induction message.
OBJECTIVES = {
    "MX01": "Read one complete email and choose its priority under the current organization's policy.",
    "GB01": "Recover the inclusion condition for each of a, b, c, d, e, f, x and y.",
    "W01": "Infer processing dependencies and product acceptance conditions.",
    "P01": "Recover the state-transition rule for each of the three visible glyphs g1, g2, and g3 from the recorded attempts.",
}


@dataclass(frozen=True)
class BenchPrompt:
    instance: str
    system: str
    objective: str
    sha256: str


def load_prompt(instance):
    if instance not in OBJECTIVES:
        raise ValueError(f"Unknown bench author prompt: {instance}")
    path = Path(__file__).with_name("prompts") / (instance + ".txt")
    payload = path.read_bytes()
    system = payload.decode("utf-8")
    if OBJECTIVES[instance] not in system:
        raise ValueError(f"Public objective is missing from the native {instance} prompt")
    return BenchPrompt(instance, system, OBJECTIVES[instance], hashlib.sha256(payload).hexdigest())
