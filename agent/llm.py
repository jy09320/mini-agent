"""LLM adapters behind one tiny interface: chat(messages, tools) -> response.

Two implementations:
  - MockLLM: deterministic, rule-based, no API key needed. It exists so the
    whole loop (tool dispatch, sessions, compaction, tests, demo) runs
    offline and reproducibly. It is *not* part of the agent runtime logic.
  - OpenAICompatibleLLM: stdlib-only HTTP client for any OpenAI-compatible
    /chat/completions endpoint (OpenAI, DeepSeek, Qwen, local vLLM, ...).
    The API key comes from the environment and is never logged or stored.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Protocol

from .types import LLMResponse, Message, ToolCall


class LLMError(Exception):
    """The model endpoint failed after retries."""


class LLM(Protocol):
    def chat(self, messages: list[Message],
             tools: list[dict[str, Any]]) -> LLMResponse: ...


def _call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name,
                    arguments=arguments)


class MockLLM:
    """Rule-based stand-in that exercises the same paths a real model would.

    It looks at the last user/tool message and decides: call a tool, chain
    another tool, or answer. Enough to demo multi-step behaviour offline.
    """

    _MATH = re.compile(r"[-+*/().%\d\s^a-z]*\d\s*[-+*/%]\s*[-+*/().%\d\s^a-z]*")

    def chat(self, messages: list[Message],
             tools: list[dict[str, Any]]) -> LLMResponse:
        last = messages[-1] if messages else Message(role="user")
        if last.role == "tool":
            return self._after_tool(messages, last)
        text = last.content.strip()
        lowered = text.lower()

        todo_add = re.search(r"(?:add|添加|记一下)[:：]?\s*(.+?)(?:to (?:my )?todo|到待办|待办)?$",
                             text, re.IGNORECASE)
        if "todo" in lowered or "待办" in text:
            if any(k in lowered for k in ("list", "show")) or "查看" in text or "列出" in text:
                return LLMResponse(tool_calls=[_call("todo", action="list")])
            if todo_add and todo_add.group(1).strip():
                return LLMResponse(tool_calls=[_call(
                    "todo", action="add", item=todo_add.group(1).strip())])
        if any(k in lowered for k in ("search", "look up")) or "搜索" in text or "查一下" in text:
            query = re.sub(r"^(search|look up|搜索|查一下)[:：]?\s*", "", text,
                           flags=re.IGNORECASE)
            return LLMResponse(tool_calls=[_call("search", query=query or text)])
        math = self._MATH.search(text.replace("^", "**"))
        if math and any(op in math.group(0) for op in "+-*/%"):
            expr = math.group(0).strip(" .。?？")
            # Drop leading prose ("what is ...") up to the first digit,
            # parenthesis or known function name.
            start = re.search(r"\d|\(|sqrt|abs|round|min|max|log|sin|cos", expr)
            if start:
                expr = expr[start.start():]
            return LLMResponse(tool_calls=[_call("calculator", expression=expr)])
        return LLMResponse(content=f"(mock) You said: {text}")

    def _after_tool(self, messages: list[Message], last: Message) -> LLMResponse:
        try:
            payload = json.loads(last.content)
        except (ValueError, TypeError):
            payload = {"raw": last.content}
        if isinstance(payload, dict) and "error" in payload:
            return LLMResponse(
                content=f"The {last.name} tool failed: {payload['error']}. "
                        "Please rephrase or try another approach.")
        if last.name == "calculator":
            return LLMResponse(
                content=f"{payload['expression']} = {payload['result']}")
        if last.name == "search":
            results = payload.get("results", [])
            if not results:
                return LLMResponse(content="No matching documents found.")
            lines = [f"- {r['title']}: {r['snippet']} ({r['url']})"
                     for r in results]
            return LLMResponse(content="Found:\n" + "\n".join(lines))
        if last.name == "todo":
            items = payload.get("todos", [])
            if not items:
                return LLMResponse(content="Your todo list is empty.")
            lines = [f"- [{'x' if t['done'] else ' '}] {t['item']}" for t in items]
            return LLMResponse(content="Todos:\n" + "\n".join(lines))
        return LLMResponse(content=f"Tool {last.name} returned: {last.content}")


class OpenAICompatibleLLM:
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, timeout: float = 60.0,
                 max_retries: int = 3):
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get(
            "LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        if not self.api_key:
            raise LLMError("LLM_API_KEY is not set; use MockLLM for offline runs")
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(self, messages: list[Message],
             tools: list[dict[str, Any]]) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": [self._wire(m) for m in messages],
            "tools": tools,
            "tool_choice": "auto",
        }
        data = self._post(body)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {str(data)[:200]}") from exc
        calls = []
        for raw in message.get("tool_calls") or []:
            fn = raw.get("function", {})
            try:
                arguments = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                arguments = {"_raw": fn.get("arguments")}  # validation will reject
            calls.append(ToolCall(id=raw.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                                  name=fn.get("name", ""), arguments=arguments))
        return LLMResponse(content=message.get("content") or "", tool_calls=calls)

    @staticmethod
    def _wire(msg: Message) -> dict[str, Any]:
        wire: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
            wire["tool_calls"] = [{
                "id": c.id, "type": "function",
                "function": {"name": c.name,
                             "arguments": json.dumps(c.arguments, ensure_ascii=False)},
            } for c in msg.tool_calls]
        if msg.tool_call_id:
            wire["tool_call_id"] = msg.tool_call_id
        return wire

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in (429, 500, 502, 503, 504):
                    raise LLMError(f"model endpoint returned HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            if attempt < self.max_retries - 1:
                time.sleep(min(2 ** attempt, 8))  # exponential backoff
        raise LLMError(f"model endpoint unreachable after retries: {last_error}")
