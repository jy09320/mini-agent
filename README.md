# mini-agent

A minimal, usable AI agent whose **runtime is implemented from scratch** —
no LangGraph / OpenHands / OpenClaw / PI or any other agent framework.
Pure Python 3.10+ standard library; zero dependencies.

It implements the full loop: receive user input → the model decides to
answer directly or call tools → tools execute → results feed back → the
model decides to continue or finish, with session isolation and
context-window management throughout.

## Quick start

```bash
python3 main.py --demo        # offline scripted demo (mock LLM, no key)
python3 -m unittest discover -s tests -v
python3 main.py               # interactive REPL (mock LLM)
```

With a real model (any OpenAI-compatible endpoint):

```bash
export LLM_API_KEY=...                       # never commit this
export LLM_BASE_URL=https://api.openai.com/v1   # or DeepSeek/Qwen/vLLM...
export LLM_MODEL=gpt-4o-mini
python3 main.py --real --session alice
```

Useful flags: `--session <id>`, `--persist sessions.json`,
`--token-budget 4000`, `--max-steps 8`, `--verbose`.

## Architecture

```
main.py            CLI: demo / REPL
agent/
  runtime.py       the agent loop (step cap, repeat detection, tracing)
  llm.py           LLM interface + MockLLM + OpenAI-compatible client
  tools.py         tool registry, arg validation, built-in tools
  session.py       session store: isolation, per-session locks, JSON persistence
  context.py       token budgeting + compaction (summary + recent verbatim)
  types.py         Message / ToolCall / LLMResponse
tests/test_agent.py  19 offline tests
docs/              sample docs for the read_docs tool + design notes
```

The runtime only depends on the tiny `LLM.chat(messages, tools)` interface
and the tool registry, so the model provider and the tool set can change
without touching the loop.

### The loop (`runtime.py`)

1. Append the user message to the session.
2. Build the context under a token budget (see below).
3. Ask the model. If it returns tool calls, execute each one, append the
   results as `tool` messages, and loop. Otherwise return its answer.
4. Stop conditions: direct answer, `max_steps` (default 8), an identical
   repeated tool call, or a model-endpoint failure — each returns a
   graceful reply instead of hanging or crashing.

Tool failures (unknown tool, missing/wrong-typed arguments, handler
exceptions) are converted into structured `{"error": ...}` tool messages,
so the model sees what went wrong and can recover on the next step.

### Tools (`tools.py`)

| Tool | Notes |
|---|---|
| `calculator` | Safe arithmetic via AST walking — no `eval`. Rejects code execution and huge exponents. |
| `search` | Mock corpus with keyword ranking; swap the handler for a real API. |
| `todo` | Session-scoped add/list/done; demonstrates state isolation. |
| `read_docs` | Reads markdown from `docs/`; path traversal is blocked. |

Arguments are validated against each tool's JSON schema before dispatch.

### Sessions (`session.py`)

Each session id owns its message history, compaction summary and todo
list — two sessions never see each other's context or state (the demo
shows alice's todos invisible to bob). A per-session lock serialises
turns within a session while different sessions run concurrently.
Optional JSON persistence uses write-to-temp + atomic rename. In
production this store maps to Redis (one key per session, with TTL) or a
database row behind the same interface.

### Context management (`context.py`)

- Token usage is estimated (CJK ≈ 1 token/char, other text ≈ 4 chars/token;
  plug in a real tokenizer behind the same function if needed).
- Under budget: send system prompt + summary (if any) + full history.
- Over budget: older turns fold into a running summary (extractive by
  default; an LLM summariser can be injected), the most recent turns stay
  verbatim, and the system prompt is always pinned.
- An assistant tool-call is never separated from its tool results, which
  model APIs require; tool output is also capped so one huge result
  cannot blow the budget.

### Robustness / observability

- Hard step cap + identical-call detection prevent infinite loops.
- The HTTP client retries 429/5xx with exponential backoff and a timeout.
- Every turn returns a `trace` (LLM turns, tool executions, compaction,
  latency) and logs through the standard `logging` module.
- The API key is read from the environment only and never logged/stored.

## Tests

19 offline tests cover: direct answers, single- and multi-step tool
chaining, error recovery (division by zero, unknown tool, bad arguments),
step cap, repeat detection, session isolation and persistence, context
compaction (including tool-pair integrity), and tool safety (calculator
code-injection and exponent guards, path traversal).

## Design trade-offs / what's next

- **Mock search & extractive summary** keep the project runnable offline;
  both sit behind interfaces meant for real implementations.
- **In-memory sessions** are fine for one process; multi-instance
  deployment needs the Redis/DB store noted above, plus TTL eviction.
- Natural extensions: streaming responses, parallel tool execution,
  per-tool timeouts, and idempotency keys for side-effecting tools
  (see `docs/architecture-answer.md`).
