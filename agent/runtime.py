"""The agent runtime: the loop itself, written from scratch.

One user turn runs as:
    append user message
    repeat up to max_steps:
        build context (budget + compaction)
        ask the model
        if it requested tools -> execute each, append tool results, loop
        else -> append the answer, done
    if the step budget runs out, return a graceful partial answer

Robustness choices worth noting:
  - Tool failures (unknown tool, bad arguments, handler exception) are
    turned into structured tool messages, so the model can recover on the
    next step instead of the whole turn crashing.
  - A hard step cap prevents infinite tool loops; identical consecutive
    tool calls are detected and stopped early.
  - Every step emits a trace event (also logged), which makes a run
    debuggable after the fact.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .context import ContextManager
from .llm import LLM, LLMError
from .session import Session, SessionStore
from .tools import ToolError, ToolRegistry
from .types import Message

logger = logging.getLogger("mini_agent")

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. "
    "Use a tool when it helps answer accurately (calculation, search, "
    "todo management, reading docs); otherwise answer directly. "
    "After a tool result, either call another tool or give the final answer."
)


@dataclass
class TurnResult:
    reply: str
    session_id: str
    steps: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    stopped_reason: str = "answered"  # answered | max_steps | repeated_call | llm_error


class AgentRuntime:
    def __init__(self, llm: LLM, tools: ToolRegistry,
                 store: SessionStore | None = None,
                 context: ContextManager | None = None,
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                 max_steps: int = 8):
        self.llm = llm
        self.tools = tools
        # NB: `store or ...` would be wrong here: an empty SessionStore is
        # falsy via __len__, which would silently drop persistence.
        self.store = store if store is not None else SessionStore()
        self.context = context if context is not None else ContextManager()
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, user_input: str, session_id: str | None = None) -> TurnResult:
        session = self.store.get_or_create(session_id)
        # Serialise turns inside one session; other sessions proceed freely.
        with session.lock:
            return self._run_locked(session, user_input)

    def _run_locked(self, session: Session, user_input: str) -> TurnResult:
        trace: list[dict[str, Any]] = []
        executed: list[dict[str, Any]] = []
        session.messages.append(Message(role="user", content=user_input))
        seen_calls: list[str] = []

        for step in range(1, self.max_steps + 1):
            messages, summary, compacted = self.context.build(
                self.system_prompt, session.messages, session.summary)
            session.summary = summary
            if compacted:
                trace.append({"event": "context_compacted", "step": step})
            started = time.time()
            try:
                response = self.llm.chat(messages, self.tools.schemas())
            except LLMError as exc:
                logger.warning("llm error session=%s step=%s: %s",
                               session.id, step, exc)
                reply = f"Sorry, the model is unavailable right now ({exc})."
                session.messages.append(Message(role="assistant", content=reply))
                self.store.save(session)
                return TurnResult(reply, session.id, step, executed, trace,
                                  stopped_reason="llm_error")
            trace.append({"event": "llm_turn", "step": step,
                          "tool_calls": [c.name for c in response.tool_calls],
                          "latency_ms": round((time.time() - started) * 1000)})

            if not response.tool_calls:
                reply = response.content or "(empty response)"
                session.messages.append(Message(role="assistant", content=reply))
                self.store.save(session)
                return TurnResult(reply, session.id, step, executed, trace)

            session.messages.append(Message(
                role="assistant", content=response.content,
                tool_calls=response.tool_calls))
            for call in response.tool_calls:
                fingerprint = call.name + json.dumps(
                    call.arguments, sort_keys=True, ensure_ascii=False)
                if fingerprint in seen_calls:
                    reply = ("I noticed I was about to repeat the same tool "
                             f"call ({call.name}) with identical arguments, "
                             "so I stopped to avoid a loop.")
                    session.messages.append(
                        Message(role="assistant", content=reply))
                    self.store.save(session)
                    return TurnResult(reply, session.id, step, executed, trace,
                                      stopped_reason="repeated_call")
                seen_calls.append(fingerprint)
                result_msg = self._execute_tool(session, call.name,
                                                call.arguments, call.id)
                session.messages.append(result_msg)
                executed.append({"name": call.name, "arguments": call.arguments,
                                 "ok": "error" not in result_msg.content[:20]})
                trace.append({"event": "tool_executed", "step": step,
                              "tool": call.name})

        reply = (f"I reached the step limit ({self.max_steps}) before "
                 "finishing. Here is where I got to; please narrow the "
                 "request or ask me to continue.")
        session.messages.append(Message(role="assistant", content=reply))
        self.store.save(session)
        return TurnResult(reply, session.id, self.max_steps, executed, trace,
                          stopped_reason="max_steps")

    def _execute_tool(self, session: Session, name: str,
                      arguments: dict[str, Any], call_id: str) -> Message:
        try:
            result = self.tools.execute(name, arguments, session=session)
            content = json.dumps(result, ensure_ascii=False, default=str)
        except ToolError as exc:
            content = json.dumps({"error": str(exc)}, ensure_ascii=False)
        except Exception as exc:  # a buggy tool must not kill the turn
            logger.exception("tool %s crashed", name)
            content = json.dumps(
                {"error": f"tool {name} crashed: {type(exc).__name__}: {exc}"},
                ensure_ascii=False)
        # Cap tool output so one huge result cannot blow the context budget.
        if len(content) > 4000:
            content = content[:4000] + '... [truncated]'
        return Message(role="tool", content=content,
                       tool_call_id=call_id, name=name)
