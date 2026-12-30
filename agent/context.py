"""Context-window management: token budgeting + compaction.

Strategy (a common production pattern, kept deliberately simple):
  1. The system prompt is pinned and never dropped.
  2. When estimated tokens exceed the budget, older turns are folded into
     a running summary (extractive here; an LLM summariser can be injected).
  3. The most recent turns stay verbatim, and an assistant tool-call is
     never separated from its tool results, which most model APIs require.

Token estimation is approximate on purpose: CJK characters count ~1 token,
other text ~4 chars/token. A real deployment would plug in the model's
tokenizer behind the same interface.
"""
from __future__ import annotations

import re
from typing import Callable

from .types import Message

_CJK = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    rest = len(text) - cjk
    return cjk + max(1, rest // 4)


def messages_tokens(messages: list[Message]) -> int:
    total = 0
    for msg in messages:
        total += estimate_tokens(msg.content) + 4  # per-message overhead
        for call in msg.tool_calls:
            total += estimate_tokens(call.name + str(call.arguments)) + 4
    return total


def extractive_summary(messages: list[Message], max_chars: int = 600) -> str:
    """Fallback summariser: keep what the user asked and what was concluded."""
    lines: list[str] = []
    for msg in messages:
        if msg.role == "user" and msg.content:
            lines.append(f"- user asked: {msg.content.strip()[:120]}")
        elif msg.role == "assistant" and msg.content:
            lines.append(f"- assistant concluded: {msg.content.strip()[:120]}")
        elif msg.role == "tool" and msg.content:
            lines.append(f"- tool {msg.name} returned: {msg.content.strip()[:80]}")
    summary = "\n".join(lines)
    return summary[:max_chars]


class ContextManager:
    def __init__(self, token_budget: int = 4000, keep_recent: int = 8,
                 summariser: Callable[[list[Message]], str] = extractive_summary):
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        self.token_budget = token_budget
        self.keep_recent = keep_recent
        self.summariser = summariser

    def build(self, system_prompt: str, history: list[Message],
              summary: str = "") -> tuple[list[Message], str, bool]:
        """Return (messages to send, new summary, whether compaction ran).

        `history` is the session's full message list (without system).
        The caller persists the returned summary back onto the session so
        compaction is incremental instead of redoing work every turn.
        """
        system = Message(role="system", content=system_prompt)
        summary_msg = ([Message(role="system",
                                 content=f"Summary of earlier conversation:\n{summary}")]
                       if summary else [])
        if messages_tokens([system, *summary_msg, *history]) <= self.token_budget:
            return [system, *summary_msg, *history], summary, False

        # Split history into a part to fold away and a verbatim tail.
        cut = max(0, len(history) - self.keep_recent)
        # Never split an assistant tool-call from its tool results: if the
        # tail would start mid-exchange, move the cut earlier.
        while cut > 0 and history[cut].role == "tool":
            cut -= 1
        old, recent = history[:cut], history[cut:]
        if old:
            folded = self.summariser(old)
            summary = (summary + "\n" + folded).strip() if summary else folded
            summary_msg = [Message(
                role="system",
                content=f"Summary of earlier conversation:\n{summary}")]
        # If still over budget (e.g. one huge tool result), hard-trim the
        # oldest verbatim messages, again respecting tool pairs.
        while recent and messages_tokens([system, *summary_msg, *recent]) > self.token_budget:
            recent = recent[1:]
            while recent and recent[0].role == "tool":
                recent = recent[1:]
        return [system, *summary_msg, *recent], summary, True
