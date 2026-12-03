"""Budgeted Qwen3 thinking and constrained patch continuation on one vLLM service."""
from functools import lru_cache
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from .patch_wire import PROMPT, expand, packet, wire_grammar


def post(url, body):
    req = Request(url, data=json.dumps(body, separators=(",", ":")).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=1800) as conn:
            return json.load(conn)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(1000).decode(errors='replace')}") from exc


@lru_cache(maxsize=8)
def marker(endpoint, model, text):
    return post(endpoint.removesuffix("/v1") + "/tokenize",
                {"model": model, "prompt": text, "add_special_tokens": False})["tokens"]


def complete_patch(endpoint, model, messages, contract, attempt):
    original = json.loads(messages[1]["content"])
    payload, schema = packet(original)
    compact_messages = [{"role":"system","content":PROMPT},{"role":"user","content":json.dumps(payload,ensure_ascii=False,
                        separators=(",",":"))}] + [m for m in messages[2:] if m["role"]=="user"]
    response = complete_structured(endpoint, model, compact_messages, schema, attempt)
    choice = response["choices"][0]
    if choice["finish_reason"] == "stop":
        choice["message"]["content"] = json.dumps(expand(json.loads(choice["message"]["content"]), original))
    return response


def complete_structured(endpoint, model, messages, schema, attempt):
    base = endpoint.removesuffix("/v1")
    chat = post(base + "/tokenize", {"model": model, "messages": messages, "add_generation_prompt": True,
                                    "chat_template_kwargs": {"enable_thinking": True}})
    prompt = chat["tokens"]
    opening = marker(endpoint, model, "<think>\n")
    closing = marker(endpoint, model, "</think>\n\n")
    if prompt[-len(opening):] != opening:
        prompt = prompt + opening
    common = {"model": model, "temperature": 0.6, "top_p": 0.95, "top_k": 20}
    thought_budget = min(768, 384 + (attempt-1)*96)
    reasoning = post(endpoint+"/completions", {**common, "prompt": prompt, "max_tokens": thought_budget,
                      "stop_token_ids": [closing[0]], "return_token_ids": True})
    first = reasoning["choices"][0]
    tokens = first["token_ids"]
    if closing[0] in tokens:
        tokens = tokens[:tokens.index(closing[0])]
    if not tokens or not first["text"].strip():
        raise ValueError("Qwen3 returned no thinking tokens")
    final_prompt = prompt + tokens + closing
    room = chat["max_model_len"] - len(final_prompt)
    if room < 16:
        raise ValueError("Insufficient context window for the patch")
    out = post(endpoint+"/completions", {**common, "prompt": final_prompt, "max_tokens": min(room, 1500 + 256*attempt),
               "structured_outputs": {"grammar": wire_grammar(schema)}})
    if reasoning["model"] != model or out["model"] != model:
        raise ValueError("Model changed during continuation")
    last = out["choices"][0]
    content = last["text"]
    return {"id": out["id"], "model": out["model"], "usage": out["usage"],
            "thinking_metadata": {"tokens": len(tokens), "limit": thought_budget,
                                  "finish_reason": first["finish_reason"], "response_id": reasoning["id"]},
            "choices": [{"finish_reason": last["finish_reason"], "message":
                         {"reasoning_content": first["text"], "content": content}}]}
