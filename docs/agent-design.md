# Agent design notes

The runtime is a loop: build context, ask the model, execute any requested
tools, feed results back, and repeat until the model answers directly or a
step budget is exhausted.

Key decisions:
- Tools are plain callables plus JSON-schema descriptions; arguments are
  validated before dispatch and failures return as structured tool
  messages so the model can recover.
- Sessions are isolated by id; each owns its history, summary and todos.
- Context is budgeted in estimated tokens. Older turns fold into a
  summary; recent turns stay verbatim; tool calls are never separated
  from their results.
