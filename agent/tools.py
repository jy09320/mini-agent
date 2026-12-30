"""Tool registry and the built-in tools.

A tool is a plain Python callable plus a JSON-schema description the model
sees. The registry validates arguments before dispatch so a malformed model
output becomes a structured error fed back into the loop, not a crash.
"""
from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class ToolError(Exception):
    """Raised by a tool for a user/model-visible failure."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for the arguments object
    handler: Callable[..., Any]
    # Session-scoped tools receive the session object as first argument.
    needs_session: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def execute(self, name: str, arguments: dict[str, Any], session: Any = None) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool: {name!r}; available: {self.names()}")
        self._validate(tool, arguments)
        try:
            if tool.needs_session:
                return tool.handler(session, **arguments)
            return tool.handler(**arguments)
        except ToolError:
            raise
        except TypeError as exc:  # argument mismatch the schema did not catch
            raise ToolError(f"invalid arguments for {name}: {exc}") from exc

    @staticmethod
    def _validate(tool: Tool, arguments: dict[str, Any]) -> None:
        if not isinstance(arguments, dict):
            raise ToolError(f"arguments for {tool.name} must be an object")
        props: dict[str, Any] = tool.parameters.get("properties", {})
        for required in tool.parameters.get("required", []):
            if required not in arguments:
                raise ToolError(f"missing required argument {required!r} for {tool.name}")
        type_map = {"string": str, "number": (int, float), "integer": int,
                    "boolean": bool, "array": list, "object": dict}
        for key, value in arguments.items():
            spec = props.get(key)
            if spec is None:
                raise ToolError(f"unexpected argument {key!r} for {tool.name}")
            expected = type_map.get(spec.get("type", ""))
            # bool is a subclass of int; reject it where a number is expected.
            if expected and (not isinstance(value, expected) or isinstance(value, bool)
                             and spec.get("type") in ("number", "integer")):
                raise ToolError(
                    f"argument {key!r} for {tool.name} must be {spec['type']}, "
                    f"got {type(value).__name__}")


# --------------------------------------------------------------------------
# calculator: safe arithmetic via AST walking, never eval()
# --------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "round": round,
              "min": min, "max": max, "log": math.log, "sin": math.sin,
              "cos": math.cos}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_EXPONENT = 1000  # guard against 9**9**9 style blow-ups


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ToolError("exponent too large")
        try:
            return _BIN_OPS[type(node.op)](left, right)
        except ZeroDivisionError:
            raise ToolError("division by zero") from None
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCTIONS and not node.keywords:
        return float(_FUNCTIONS[node.func.id](*[_eval_node(a) for a in node.args]))
    raise ToolError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> dict[str, Any]:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"cannot parse expression: {exc.msg}") from exc
    result = _eval_node(tree)
    if result == int(result) and abs(result) < 1e15:
        result = int(result)
    return {"expression": expression, "result": result}


# --------------------------------------------------------------------------
# search: deterministic mock corpus (swap the handler for a real API later)
# --------------------------------------------------------------------------

_CORPUS = [
    {"title": "Agent runtime basics",
     "snippet": "An agent loop alternates model turns and tool calls until "
                "the model answers directly or a step budget is exhausted.",
     "url": "https://example.com/agent-runtime"},
    {"title": "Context window management",
     "snippet": "Long conversations need token budgets: keep the system "
                "prompt, a summary of older turns, and the most recent "
                "messages verbatim.",
     "url": "https://example.com/context-management"},
    {"title": "Tool calling with LLMs",
     "snippet": "The model emits structured tool calls; the runtime "
                "validates arguments, executes, and feeds results back "
                "as tool messages.",
     "url": "https://example.com/tool-calling"},
    {"title": "Redis for session state",
     "snippet": "Hash or JSON documents per session with TTL give cheap "
                "isolation and expiry for agent session/context storage.",
     "url": "https://example.com/redis-sessions"},
]


def search(query: str, limit: int = 3) -> dict[str, Any]:
    terms = [t for t in query.lower().split() if t]
    scored = []
    for doc in _CORPUS:
        haystack = (doc["title"] + " " + doc["snippet"]).lower()
        score = sum(haystack.count(t) for t in terms)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda pair: -pair[0])
    results = [doc for _, doc in scored[: max(1, min(limit, 10))]]
    return {"query": query, "results": results,
            "note": "mock search corpus; replace handler with a real API"}


# --------------------------------------------------------------------------
# todo: session-scoped state, proves session isolation end to end
# --------------------------------------------------------------------------

def todo(session: Any, action: str, item: str | None = None) -> dict[str, Any]:
    items: list[dict[str, Any]] = session.todos
    if action == "add":
        if not item:
            raise ToolError("todo add requires 'item'")
        items.append({"item": item, "done": False})
    elif action == "done":
        if not item:
            raise ToolError("todo done requires 'item'")
        for entry in items:
            if entry["item"] == item and not entry["done"]:
                entry["done"] = True
                break
        else:
            raise ToolError(f"no open todo matching {item!r}")
    elif action != "list":
        raise ToolError(f"unknown todo action {action!r}; use add/list/done")
    return {"todos": list(items)}


# --------------------------------------------------------------------------
# read_docs: read a markdown file from a fixed docs directory (path-safe)
# --------------------------------------------------------------------------

def make_read_docs(docs_dir: str | Path) -> Callable[..., dict[str, Any]]:
    root = Path(docs_dir).resolve()

    def read_docs(filename: str) -> dict[str, Any]:
        target = (root / filename).resolve()
        if root not in target.parents and target != root:
            raise ToolError("path escapes the docs directory")
        if not target.is_file():
            available = sorted(p.name for p in root.glob("*.md")) if root.exists() else []
            raise ToolError(f"no such doc {filename!r}; available: {available}")
        text = target.read_text(encoding="utf-8")
        return {"filename": filename, "content": text[:8000],
                "truncated": len(text) > 8000}

    return read_docs


def default_registry(docs_dir: str | Path = "docs") -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool(
        name="calculator",
        description="Evaluate an arithmetic expression safely. Supports "
                    "+ - * / // % **, parentheses, sqrt/abs/round/min/max/"
                    "log/sin/cos and constants pi/e.",
        parameters={"type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"]},
        handler=calculator))
    registry.register(Tool(
        name="search",
        description="Search a small knowledge corpus (mock) and return "
                    "matching documents with title, snippet and url.",
        parameters={"type": "object",
                    "properties": {"query": {"type": "string"},
                                   "limit": {"type": "integer"}},
                    "required": ["query"]},
        handler=search))
    registry.register(Tool(
        name="todo",
        description="Manage the current session's todo list. "
                    "action is add, list or done.",
        parameters={"type": "object",
                    "properties": {"action": {"type": "string"},
                                   "item": {"type": "string"}},
                    "required": ["action"]},
        handler=todo, needs_session=True))
    registry.register(Tool(
        name="read_docs",
        description="Read a markdown document from the local docs directory "
                    "by filename.",
        parameters={"type": "object",
                    "properties": {"filename": {"type": "string"}},
                    "required": ["filename"]},
        handler=make_read_docs(docs_dir)))
    return registry
