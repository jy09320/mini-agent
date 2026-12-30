"""CLI entry point.

  python3 main.py --demo                 # offline scripted demo (mock LLM)
  python3 main.py                        # interactive, mock LLM
  LLM_API_KEY=... LLM_MODEL=... python3 main.py --real
  python3 main.py --session alice        # named session (isolation demo)
  python3 main.py --persist sessions.json

The API key is read from the environment only; never commit it.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from agent import (AgentRuntime, ContextManager, MockLLM,
                   OpenAICompatibleLLM, SessionStore, default_registry)

ROOT = Path(__file__).resolve().parent


def build_runtime(args: argparse.Namespace) -> AgentRuntime:
    llm = OpenAICompatibleLLM() if args.real else MockLLM()
    return AgentRuntime(
        llm=llm,
        tools=default_registry(docs_dir=ROOT / "docs"),
        store=SessionStore(persist_path=args.persist),
        context=ContextManager(token_budget=args.token_budget),
        max_steps=args.max_steps,
    )


def demo(runtime: AgentRuntime) -> None:
    script = [
        ("alice", "What is (128 + 64) * 3 / 8?"),
        ("alice", "search context window management"),
        ("alice", "add review the agent loop to todo"),
        ("alice", "list todo"),
        ("bob", "list todo"),          # isolation: bob sees an empty list
        ("bob", "sqrt(144) + 2 ** 10"),
        ("alice", "hello, who are you?"),  # direct answer, no tool
    ]
    for session_id, text in script:
        result = runtime.run(text, session_id=session_id)
        tools = ", ".join(c["name"] for c in result.tool_calls) or "-"
        print(f"[{session_id}] > {text}")
        print(f"[{session_id}] < {result.reply}  "
              f"(steps={result.steps}, tools={tools})")


def repl(runtime: AgentRuntime, session_id: str | None) -> None:
    print("mini-agent REPL. Ctrl-D / 'exit' to quit. "
          f"Session: {session_id or '(new)'}")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            print()
            return
        if text in ("exit", "quit"):
            return
        if not text:
            continue
        result = runtime.run(text, session_id=session_id)
        session_id = result.session_id
        print(result.reply)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="mini-agent CLI")
    parser.add_argument("--demo", action="store_true",
                        help="run the offline scripted demo")
    parser.add_argument("--real", action="store_true",
                        help="use a real OpenAI-compatible endpoint "
                             "(LLM_API_KEY / LLM_BASE_URL / LLM_MODEL env)")
    parser.add_argument("--session", default=None, help="session id")
    parser.add_argument("--persist", default=None,
                        help="JSON file to persist sessions in")
    parser.add_argument("--token-budget", type=int, default=4000)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s %(message)s")
    runtime = build_runtime(args)
    if args.demo:
        demo(runtime)
    else:
        repl(runtime, args.session)
    return 0


if __name__ == "__main__":
    sys.exit(main())
