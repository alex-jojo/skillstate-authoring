"""Shared transport for the two vLLM induction clients."""
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def complete(endpoint, model, messages, cap, response_format, attempt, *, thinking=False):
    body = {"model": model, "messages": messages, "temperature": 0 if attempt == 1 else 0.25,
            "max_tokens": cap, "chat_template_kwargs": {"enable_thinking": thinking},
            "response_format": response_format}
    if thinking:
        body.update(temperature=0.6, top_p=0.95, top_k=20)
    data = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
    req = Request(endpoint + "/chat/completions", data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=1800 if thinking else 600) as conn:
            return json.load(conn)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(1200).decode(errors='replace')}") from exc
