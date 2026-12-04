"""OpenAI-compatible VLM client with tool calling, plus helpers for message hygiene."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str          # raw JSON string
    native: bool = True     # False when recovered from plain text


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class VLMClient:
    def __init__(self, cfg):
        from openai import OpenAI
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.timeout_s)

    def chat(self, messages: list[dict], tools: list[dict] | None) -> Reply:
        c = self.cfg
        kwargs = dict(model=c.model, messages=messages, temperature=c.temperature, max_tokens=c.max_tokens)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = c.tool_choice
            if not c.parallel_tool_calls:
                kwargs["parallel_tool_calls"] = False
        if c.extra_body:
            kwargs["extra_body"] = c.extra_body
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = [ToolCall(tc.id or f"call_{uuid.uuid4().hex[:8]}", tc.function.name, tc.function.arguments or "{}")
                 for tc in (msg.tool_calls or [])]
        usage = getattr(resp, "usage", None)
        return Reply(msg.content or "", calls,
                     getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0)


# --------------------------------------------------------------------------- text fallback

_TAGGED = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.S)


def parse_text_tool_calls(text: str, known: set[str]) -> list[ToolCall]:
    """Recover tool calls a model wrote as text (when the server parser missed them)."""
    if not text:
        return []
    blobs = _TAGGED.findall(text) or _FENCED.findall(text)
    if not blobs:
        s = text.strip()
        if s.startswith("{") or s.startswith("["):
            blobs = [s]
    calls = []
    for blob in blobs:
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        for item in obj if isinstance(obj, list) else [obj]:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("tool") or (item.get("function") or {}).get("name")
            args = item.get("arguments", item.get("parameters", item.get("args", {})))
            if name in known:
                calls.append(ToolCall(f"call_{uuid.uuid4().hex[:8]}", name,
                                      args if isinstance(args, str) else json.dumps(args), native=False))
    return calls


# --------------------------------------------------------------------------- context hygiene

def prune_images(messages: list[dict], keep_last: int, protect_first_user: bool = True) -> None:
    """Replace all but the newest `keep_last` tool images with a short text stub (in place)."""
    first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
    seen = 0
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if not isinstance(m.get("content"), list) or (protect_first_user and i == first_user):
            continue
        new_parts = []
        for part in reversed(m["content"]):
            if part.get("type") == "image_url":
                seen += 1
                if seen > keep_last:
                    part = {"type": "text", "text": "[older image removed to save context]"}
            new_parts.append(part)
        m["content"] = list(reversed(new_parts))


def image_part(data_url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": data_url}}


def strip_images_for_trace(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        m2 = dict(m)
        if isinstance(m.get("content"), list):
            m2["content"] = [p if p.get("type") != "image_url" else {"type": "image", "note": "omitted"}
                             for p in m["content"]]
        out.append(m2)
    return out
