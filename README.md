# AgentGrid

![Python](https://img.shields.io/badge/python-3.9+-blue)
![License](https://img.shields.io/badge/license-Apache%202.0-green)
![Status](https://img.shields.io/badge/status-alpha-orange)
![LLM](https://img.shields.io/badge/LLM-local%20first-purple)

Lightweight agent orchestration framework with tool calling, local LLM support, and modular RAG integration.

---

## ✨ Features

* 🔧 **Tool-based architecture (minimal & powerful)**
* 🤖 **Multi-agent support**
* 🧠 **Local LLM compatible (LiteLLM / Ollama)**
* 🔍 **RAG as tools**
* 🧩 **Zero-boilerplate tool creation**

---

## ❓ Why AgentGrid?

Most frameworks are either:

### 🔹 High-level (LangChain, CrewAI)

* heavy abstractions
* hard to debug
* opinionated

### 🔹 Low-level

* flexible
* but no structure

---

## 🚀 AgentGrid Approach

* ⚖️ **Minimal core**
* 🔍 **Full transparency**
* 🧩 **Composable tools**
* 🧠 **Agent-driven execution**

---

## 🧠 Core Philosophy

> Tool creation should be as simple as possible.

### ✅ In AgentGrid:

**A tool is just:**

* a Python function
* with type annotations
* and a docstring

👉 That’s it.

No classes.
No decorators.
No registration boilerplate.

---

## 🔧 Creating a Tool

```python
def sum_data(data: list[int]):
    """
    type: tool
    name: sum_data
    description: Sum a list of numbers
    """
    return sum(data)
```

AgentGrid automatically:

* parses the docstring
* extracts metadata
* reads type annotations
* exposes the function as a tool

---

## ⚡ Quick Example

Install the `agentgrid-framework` distribution:

```bash
python -m pip install agentgrid-framework
```

The Python import package remains `agentgrid`:

```python
from agentgrid import Orchestrator
import agentgrid.tools.github_tools as github_tools

config = {
    "tools_modules": [github_tools],
}

orch = Orchestrator(config)
orch.load_modules()

orch.add_agent("git_agent", model="ollama_chat/qwen3:4b")

response = orch.run_agent(
    "git_agent",
    "Create a new branch feature/api and commit changes"
)

print(response)
```

---

## 🔍 RAG Integration

RAG is just another tool:

```python
def search_docs(query: str):
    """
    type: tool
    name: search_docs
    description: Search documents and return relevant context
    """
    return "retrieved context"
```

---

## 🆚 Why not LangChain?

| Feature       | LangChain | AgentGrid   |
| ------------- | --------- | ----------- |
| Abstraction   | High      | Minimal     |
| Control       | Medium    | Full        |
| Debugging     | Hard      | Easy        |
| Tool creation | Complex   | Simple      |
| Overhead      | Heavy     | Lightweight |

---

## 🧩 Project Structure

```
agentgrid/
├── agentgrid/
│   ├── orchestrator.py
│   ├── components.py
│   ├── client.py
│   ├── utils/
│   └── tools/
├── examples/
├── README.md
└── pyproject.toml
```

---

## ⚠️ Notes

* Tool calling depends on model capability
* Always validate tool inputs (recommended)
* Git tools require a valid git repository

## Production deployment boundary

AgentGrid is an alpha Python SDK for embedding in trusted host applications, not a hosted or managed service. Tool functions execute in the host application's process and with its operating-system permissions. AgentGrid does not sandbox arbitrary tool functions or provide user identity, authentication, authorization, tenant isolation, a built-in security policy engine, quotas, or durable audit logging. Optional tool hooks let a host apply its own per-run decisions and receive audit events; they do not replace host-owned identity checks or tenant separation. The host application must only register tools appropriate for each caller's trust level.

### Optional tool allowlists, policies, and audit events

`add_agent` accepts `allowed_tools`, an optional iterable of registered tool names. When set, calls outside that per-agent allowlist raise `ToolPolicyError` before execution. Without an allowlist, existing tool availability is unchanged.

`run_agent` also accepts per-run `tool_policy`, `tool_context`, and `audit_callback` arguments. The policy receives a `ToolPolicyRequest` containing `agent_name`, `tool_name`, the tool `arguments`, and the exact `context` passed for that run. It must return `True` to allow a call or `False` to deny it. A policy exception or non-boolean result raises `ToolPolicyError`; the original callback exception remains chained as its cause. In a batch of requested tools, all calls are validated and authorized before any tool in that batch executes.

```python
from agentgrid import Orchestrator, ToolAuditEvent, ToolPolicyRequest


def allow_tool(request: ToolPolicyRequest) -> bool:
    # Apply host-owned checks using request.context and, if needed, arguments.
    return request.context["allowed"]


def persist_event(event: ToolAuditEvent) -> None:
    # Persist metadata through the host's audit system.
    print(event.event, event.agent_name, event.tool_name)


orchestrator.add_agent("worker", model="...", allowed_tools=["lookup"])
response = orchestrator.run_agent(
    "worker",
    "Look this up",
    tool_policy=allow_tool,
    tool_context={"allowed": True},
    audit_callback=persist_event,
)
```

Audit callbacks are synchronous and receive frozen `ToolAuditEvent` objects. Each contains only `event`, `agent_name`, `tool_name`, `decision` (boolean or `None`), and `error_type` (exception class name or `None`). Current event names are `tool_allowed`, `tool_denied`, `tool_policy_error`, `tool_started`, `tool_succeeded`, and `tool_failed`. Events deliberately omit tool arguments, tool results, policy context, caller identity, and tenant identity. The policy callback itself does receive tool arguments and host context, so treat both as sensitive. Audit callback exceptions propagate to the caller; an exception from an event emitted after tool execution cannot undo that tool's side effects.

Per-run policy and context are not saved on the shared `Orchestrator`. The public `execute_tool` helper enforces an agent's allowlist, but per-run policy and audit callbacks apply to `run_agent` executions only. Hosts remain responsible for authentication, authorization identity, tenant isolation, safe tool registration, policy decisions, and durable audit storage. These hooks do not isolate tool code or provide a subprocess/container sandbox.

`run_agent` validates that the prompt is non-empty, execution limits are positive integers, tool-call arguments decode to JSON objects, and local tool arguments bind to the Python function signature. Type annotations describe tool schemas; they are not a general runtime type-validation or security boundary. The defaults are `max_steps=8` tool-call rounds and `max_tool_calls=32` tool calls per run. Both limits can be raised per call. If the model requests more tool calls than allowed or still requests tools after the step limit, `run_agent` raises `ExecutionLimitError` instead of returning an incomplete tool-call response. Invalid tool arguments and tool exceptions also raise to the host application.

These bounds limit orchestration, not wall-clock execution. In particular, a synchronous Python tool already running in-process cannot be safely interrupted by AgentGrid; there is no per-tool timeout guarantee. `MCPClient` can be used as a context manager for deterministic stdio transport cleanup:

```python
with MCPClient(mode="stdio", path="tools.py") as client:
    result = client.call_tool("lookup", {"query": "example"})
```

### Runtime behavior migration

Code that relied on `run_agent` returning a response after the model kept requesting tools beyond `max_steps` will now receive `ExecutionLimitError`. Catch that exception at the host boundary or pass a larger positive `max_steps`/`max_tool_calls` for workloads that need more execution. Calls with malformed JSON, non-object tool arguments, or arguments that do not match a local tool's function signature now fail explicitly before the function runs.

AgentGrid uses the MCP Python SDK 1.x API (`mcp<2`); MCP SDK 2.x is not currently supported. Hosts that also require MCP 2.x should isolate those dependencies or wait for a compatible AgentGrid release.

## Package releases

The PyPI distribution is named `agentgrid-framework`; Python code continues to import `agentgrid`. Recheck that the distribution name is available before publishing, because an availability check does not reserve it.

The package version is derived from Git tags by `setuptools-scm`. For a release, create a GitHub Release from a `vX.Y.Z` tag (for example, `v1.2.3`); the resulting package version is `X.Y.Z`. The PyPI publishing workflow runs when that GitHub Release is published.

Before publishing, configure the PyPI project with a GitHub Actions trusted publisher for repository `kerolos98/AgentGrid`, workflow `.github/workflows/python-publish.yml`, and GitHub environment `pypi`. Create the `pypi` environment in the repository's Actions environment settings and configure any required deployment protections there. This workflow does not use a PyPI API token.

---

## 🚀 Roadmap

* [x] Runtime tool validation (shipped in #3)
* [ ] Retry / fallback system
* [ ] Memory support
* [ ] CLI interface
* [ ] Plugin ecosystem

---

## 📜 License

This project is licensed under the **Apache License 2.0**.

* You are free to use, modify, and distribute this software
* Includes explicit copyright and patent protection
* Requires proper attribution

For full terms, see the `LICENSE` file.

---

## 👤 Author

Kerolos Emad
