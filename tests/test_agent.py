"""Tests for the runtime, tools, sessions and context management.

Run:  python3 -m unittest discover -s tests -v
All tests are offline; ScriptedLLM replays canned model turns so loop
behaviour (chaining, error recovery, step cap) is deterministic.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import (AgentRuntime, ContextManager, MockLLM, SessionStore,
                   default_registry)
from agent.context import estimate_tokens
from agent.tools import ToolError, calculator, search
from agent.types import LLMResponse, Message, ToolCall


class ScriptedLLM:
    """Replays a fixed list of model turns, then answers directly."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(list(messages))
        if self.turns:
            return self.turns.pop(0)
        return LLMResponse(content="done")


def call(name, **arguments):
    return LLMResponse(tool_calls=[ToolCall(id="c1", name=name,
                                            arguments=arguments)])


def make_runtime(llm=None, **kwargs):
    return AgentRuntime(llm=llm or MockLLM(),
                        tools=default_registry(docs_dir="docs"), **kwargs)


class LoopTests(unittest.TestCase):
    def test_direct_answer_no_tool(self):
        result = make_runtime().run("hello there", session_id="s1")
        self.assertEqual(result.stopped_reason, "answered")
        self.assertEqual(result.tool_calls, [])
        self.assertIn("hello there", result.reply)

    def test_single_tool_round_trip(self):
        result = make_runtime().run("What is (128 + 64) * 3 / 8?",
                                    session_id="s1")
        self.assertEqual([c["name"] for c in result.tool_calls], ["calculator"])
        self.assertIn("72", result.reply)
        self.assertEqual(result.steps, 2)

    def test_multi_step_tool_chaining(self):
        llm = ScriptedLLM([
            call("calculator", expression="6*7"),
            call("search", query="agent runtime"),
            LLMResponse(content="42, and here is the doc summary."),
        ])
        result = make_runtime(llm).run("compute then search", session_id="s1")
        self.assertEqual([c["name"] for c in result.tool_calls],
                         ["calculator", "search"])
        self.assertEqual(result.steps, 3)

    def test_tool_error_is_fed_back_not_raised(self):
        llm = ScriptedLLM([
            call("calculator", expression="1/0"),
            LLMResponse(content="That division is undefined."),
        ])
        runtime = make_runtime(llm)
        result = runtime.run("1/0?", session_id="s1")
        self.assertEqual(result.reply, "That division is undefined.")
        tool_msg = [m for m in llm.seen[1] if m.role == "tool"][0]
        self.assertIn("division by zero", tool_msg.content)

    def test_unknown_tool_and_bad_arguments_recover(self):
        llm = ScriptedLLM([
            call("nope", x=1),
            call("calculator"),  # missing required argument
            LLMResponse(content="recovered"),
        ])
        result = make_runtime(llm).run("go", session_id="s1")
        self.assertEqual(result.reply, "recovered")

    def test_max_steps_stops_runaway_loop(self):
        turns = [call("calculator", expression=f"{i}+1") for i in range(20)]
        result = make_runtime(ScriptedLLM(turns), max_steps=3).run(
            "loop forever", session_id="s1")
        self.assertEqual(result.stopped_reason, "max_steps")
        self.assertEqual(result.steps, 3)

    def test_repeated_identical_call_stops_early(self):
        turns = [call("search", query="agent")] * 5
        result = make_runtime(ScriptedLLM(turns), max_steps=8).run(
            "search agent", session_id="s1")
        self.assertEqual(result.stopped_reason, "repeated_call")


class SessionTests(unittest.TestCase):
    def test_sessions_are_isolated(self):
        runtime = make_runtime()
        runtime.run("add buy milk to todo", session_id="alice")
        bob = runtime.run("list todo", session_id="bob")
        alice = runtime.run("list todo", session_id="alice")
        self.assertIn("empty", bob.reply)
        self.assertIn("buy milk", alice.reply)

    def test_history_continues_within_session(self):
        runtime = make_runtime()
        runtime.run("add first task to todo", session_id="alice")
        result = runtime.run("add second task to todo", session_id="alice")
        self.assertIn("first task", result.reply)
        self.assertIn("second task", result.reply)

    def test_persistence_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.json"
            runtime = make_runtime(store=SessionStore(persist_path=path))
            runtime.run("add persist me to todo", session_id="alice")
            restored = make_runtime(store=SessionStore(persist_path=path))
            result = restored.run("list todo", session_id="alice")
            self.assertIn("persist me", result.reply)


class ContextTests(unittest.TestCase):
    def test_no_compaction_under_budget(self):
        ctx = ContextManager(token_budget=100000)
        history = [Message(role="user", content="hi")]
        messages, summary, compacted = ctx.build("sys", history)
        self.assertFalse(compacted)
        self.assertEqual(len(messages), 2)

    def test_compaction_keeps_system_summary_and_recent(self):
        ctx = ContextManager(token_budget=300, keep_recent=4)
        history = []
        for i in range(30):
            history.append(Message(role="user",
                                   content=f"question {i} " + "x" * 80))
            history.append(Message(role="assistant",
                                   content=f"answer {i} " + "y" * 80))
        messages, summary, compacted = ctx.build("system prompt", history)
        self.assertTrue(compacted)
        self.assertEqual(messages[0].content, "system prompt")
        self.assertIn("Summary of earlier conversation", messages[1].content)
        self.assertIn("question 0", summary)
        self.assertIn("answer 29", messages[-1].content)

    def test_compaction_never_orphans_tool_results(self):
        ctx = ContextManager(token_budget=200, keep_recent=3)
        history = [Message(role="user", content="start " + "x" * 200)]
        for i in range(10):
            history.append(Message(
                role="assistant", content="",
                tool_calls=[ToolCall(id=f"c{i}", name="search",
                                     arguments={"query": "q"})]))
            history.append(Message(role="tool", content="result " + "z" * 60,
                                   tool_call_id=f"c{i}", name="search"))
        messages, _, compacted = ctx.build("sys", history)
        self.assertTrue(compacted)
        roles = [m.role for m in messages]
        for i, role in enumerate(roles):
            if role == "tool":
                self.assertEqual(roles[i - 1], "assistant")

    def test_token_estimate_counts_cjk(self):
        self.assertGreater(estimate_tokens("你好世界这是一个测试"),
                           estimate_tokens("hello world test"))


class ToolTests(unittest.TestCase):
    def test_calculator_arithmetic_and_functions(self):
        self.assertEqual(calculator("(1+2)*3")["result"], 9)
        self.assertEqual(calculator("sqrt(144)")["result"], 12)
        self.assertAlmostEqual(calculator("pi")["result"], 3.14159, places=4)

    def test_calculator_rejects_code_execution(self):
        for expr in ("__import__('os').system('ls')", "open('x')", "[1,2][0]"):
            with self.assertRaises(ToolError):
                calculator(expr)

    def test_calculator_rejects_huge_exponent(self):
        with self.assertRaises(ToolError):
            calculator("9**99999")

    def test_search_ranks_and_limits(self):
        result = search("agent runtime loop", limit=2)
        self.assertLessEqual(len(result["results"]), 2)
        self.assertTrue(result["results"])

    def test_read_docs_path_traversal_blocked(self):
        registry = default_registry(docs_dir="docs")
        with self.assertRaises(ToolError):
            registry.execute("read_docs", {"filename": "../main.py"})


if __name__ == "__main__":
    unittest.main()
