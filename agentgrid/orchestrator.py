import inspect
import json
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import mcp.types as mcp_types
from litellm import completion
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from .client import MCPClient
from .components import MCPPrompt, MCPResource, MCPTool
from .utils.utils import map_mcp_to_litellm, parse_doc


class ExecutionLimitError(RuntimeError):
    """Raised when an agent requests execution beyond its configured limits."""


class ToolPolicyError(PermissionError):
    """Raised when a configured tool policy rejects or cannot evaluate a call."""


@dataclass(frozen=True)
class ToolPolicyRequest:
    agent_name: str
    tool_name: str
    arguments: Mapping[str, Any]
    context: Any = None


@dataclass(frozen=True)
class ToolAuditEvent:
    event: str
    agent_name: str
    tool_name: str
    decision: Optional[bool] = None
    error_type: Optional[str] = None


# ==========================
# STATE + LOGGING LAYER
# ==========================


@dataclass
class ExecutionEvent:
    step: str
    data: Any


@dataclass
class AgentState:
    messages: List[Dict[str, Any]] = field(default_factory=list)
    events: List[ExecutionEvent] = field(default_factory=list)

    def log(self, step: str, data: Any):
        self.events.append(ExecutionEvent(step=step, data=data))


# ==========================
# CORE CONFIG OBJECTS
# ==========================


class orch_kit(BaseModel):
    tools_list: List[Any] = Field(default_factory=list)
    resources_list: List[Any] = Field(default_factory=list)
    prompts_list: List[Any] = Field(default_factory=list)


class ServerMeta(BaseModel):
    mode: str = "local"
    description: str
    tools: List[Any] = Field(default_factory=list)
    resources: List[Any] = Field(default_factory=list)
    prompts: List[Any] = Field(default_factory=list)
    server: Any


class AgentConfig(BaseModel):
    name: str
    model: str
    server_meta: ServerMeta
    client: Optional[Any] = None
    allowed_tools: Optional[frozenset[str]] = None

    def create_client(self):
        if self.client is None:
            self.client = MCPClient(
                mode= self.server_meta.mode,
                orch_kit=orch_kit(
                    tools_list=self.server_meta.tools,
                    resources_list=self.server_meta.resources,
                    prompts_list=self.server_meta.prompts,
                ),
            )


# ==========================
# ORCHESTRATOR / RUNTIME
# ==========================


class Orchestrator:
    def __init__(self, config: Dict):
        self.config = config
        self.tools_modules = config.get("tools_modules", [])
        self.resources_modules = config.get("resources_modules", [])
        self.prompts_modules = config.get("prompts_modules", [])

        self.agents: Dict[str, AgentConfig] = {}
        self.tools_list: List[Any] = []
        self.resources_list: List[Any] = []
        self.prompts_list: List[Any] = []

        self.server = None
        self.state = AgentState()

    # --------------------------
    # COMPONENT SYSTEM
    # --------------------------

    def pull_from_server(self, server):
        """
        Pulls tools/resources/prompts from an existing MCP server.
        Converts native MCP SDK types to agentgrid framework objects safely.
        """
        for comp in server.components:
            # ==========================================================
            # 🛠️ 1. Handle Tools
            # ==========================================================
            if isinstance(comp, MCPTool):
                self.tools_list.append(comp)
            elif hasattr(comp, 'name') and (isinstance(comp, mcp_types.Tool) or type(comp).__name__ == "Tool"):
                try:
                    # Fallback Step A: Attempt standard positional instantiation if keywords are rejected
                    mcp_tool = MCPTool(
                        comp.name, 
                        getattr(comp, 'description', ''), 
                        getattr(comp, 'inputSchema', {'type': 'object', 'properties': {}})
                    )
                except TypeError:
                    # Fallback Step B: Create an empty instance and bind properties dynamically
                    mcp_tool = MCPTool.__new__(MCPTool)
                    mcp_tool.name = comp.name
                    mcp_tool.description = getattr(comp, 'description', '')
                    mcp_tool.inputSchema = getattr(comp, 'inputSchema', {'type': 'object', 'properties': {}})
                    
                self.tools_list.append(mcp_tool)

            # ==========================================================
            # 📦 2. Handle Resources
            # ==========================================================
            elif isinstance(comp, MCPResource):
                self.resources_list.append(comp)
            elif hasattr(comp, 'uri') and (isinstance(comp, mcp_types.Resource) or type(comp).__name__ == "Resource"):
                try:
                    mcp_res = MCPResource(
                        comp.name, 
                        str(comp.uri), 
                        getattr(comp, 'description', '')
                    )
                except TypeError:
                    mcp_res = MCPResource.__new__(MCPResource)
                    mcp_res.name = comp.name
                    mcp_res.uri = str(comp.uri)
                    mcp_res.description = getattr(comp, 'description', '')
                    
                self.resources_list.append(mcp_res)

            # ==========================================================
            # 📝 3. Handle Prompts
            # ==========================================================
            elif isinstance(comp, MCPPrompt):
                self.prompts_list.append(comp)
            elif hasattr(comp, 'name') and (isinstance(comp, mcp_types.Prompt) or type(comp).__name__ == "Prompt"):
                try:
                    mcp_prompt = MCPPrompt(
                        comp.name, 
                        getattr(comp, 'description', ''), 
                        getattr(comp, 'arguments', [])
                    )
                except TypeError:
                    mcp_prompt = MCPPrompt.__new__(MCPPrompt)
                    mcp_prompt.name = comp.name
                    mcp_prompt.description = getattr(comp, 'description', '')
                    mcp_prompt.arguments = getattr(comp, 'arguments', [])
                    
                self.prompts_list.append(mcp_prompt)
    
    def create_component(self, func, meta):
        type_ = meta.get("type", "tool")
        if type_ == "tool":
            return MCPTool(func, meta)
        if type_ == "resource":
            return MCPResource(func, meta)
        if type_ == "prompt":
            return MCPPrompt(func, meta)
        return None

    def load_modules(self):
        modules = {
            "tool": self.tools_modules,
            "resource": self.resources_modules,
            "prompt": self.prompts_modules,
        }

        for type, module in modules.items():
            for mod in module:
                for _, obj in inspect.getmembers(mod):
                    if inspect.isfunction(obj):
                        doc = inspect.getdoc(obj)
                        meta = parse_doc(doc)
                        if not meta:
                            continue
                        meta["type"] = type
                        component = self.create_component(obj, meta)
                        if component:
                            self._add_component(component)

    def _add_component(self, component):
        t = component.meta.get("type", "tool")
        if t == "tool":
            self.tools_list.append(component)
        elif t == "resource":
            self.resources_list.append(component)
        elif t == "prompt":
            self.prompts_list.append(component)

    # --------------------------
    # MCP SERVER
    # --------------------------

    def register_to_mcp(self):
        if self.server:
            return self.server, "local"

        server = FastMCP()
        for comp in self.tools_list + self.resources_list + self.prompts_list:
            comp.register(server)

        self.server = server
        return server, "local"

    # --------------------------
    # AGENT REGISTRATION
    # --------------------------

    def add_agent(
        self,
        name: str,
        model: str,
        allowed_tools: Optional[Iterable[str]] = None,
    ):
        allowed_tool_names = None
        if allowed_tools is not None:
            if isinstance(allowed_tools, str):
                raise TypeError("allowed_tools must be an iterable of tool names")
            allowed_tool_names = frozenset(allowed_tools)
            if any(
                not isinstance(tool_name, str) or not tool_name
                for tool_name in allowed_tool_names
            ):
                raise ValueError("allowed_tools must contain non-empty tool names")
            available_tools = {getattr(tool, "name", None) for tool in self.tools_list}
            unknown_tools = allowed_tool_names - available_tools
            if unknown_tools:
                raise ValueError(
                    "allowed_tools contains unknown tools: "
                    + ", ".join(sorted(unknown_tools))
                )

        server, mode = self.register_to_mcp()
        agent = AgentConfig(
            name=name,
            model=model,
            allowed_tools=allowed_tool_names,
            server_meta=ServerMeta(
                mode=mode,
                description=f"Agent {name} runtime",
                tools=self.tools_list,
                resources=self.resources_list,
                prompts=self.prompts_list,
                server=server
            ),
        )

        agent.create_client()
        self.agents[name] = agent

    # --------------------------
    # TOOL SYSTEM
    # --------------------------

    def _tool_schema(self, agent, tool):
        if agent.server_meta.mode == "stdio":
            return map_mcp_to_litellm(tool)
        if hasattr(tool, "get_json_schema"):
            return tool.get_json_schema()
        if hasattr(tool, "schema"):
            return tool.schema
        raise ValueError("Invalid tool schema")

    def _validate_tool_call(
        self, agent: AgentConfig, tool_name: str, arguments: Dict[str, Any]
    ):
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("Tool call name must be a non-empty string")

        for t in agent.server_meta.tools:
            if getattr(t, "name", None) == tool_name:
                if agent.server_meta.mode == "local":
                    inspect.signature(t.func).bind(**arguments)
                return t
        raise ValueError(f"Tool not found: {tool_name}")

    def execute_tool(self, agent: AgentConfig, tool_name: str, **kwargs: Any):
        tool = self._validate_tool_call(agent, tool_name, kwargs)
        if agent.allowed_tools is not None and tool_name not in agent.allowed_tools:
            raise ToolPolicyError(
                f"Tool {tool_name!r} is not allowed for agent {agent.name!r}"
            )
        return tool.func(**kwargs)

    @staticmethod
    def _emit_audit_event(
        callback: Optional[Callable[[ToolAuditEvent], None]],
        event: str,
        agent_name: str,
        tool_name: str,
        decision: Optional[bool] = None,
        error_type: Optional[str] = None,
    ):
        if callback is not None:
            callback(
                ToolAuditEvent(
                    event=event,
                    agent_name=agent_name,
                    tool_name=tool_name,
                    decision=decision,
                    error_type=error_type,
                )
            )

    def _authorize_tool_call(
        self,
        agent: AgentConfig,
        tool_name: str,
        arguments: Dict[str, Any],
        tool_policy: Optional[Callable[[ToolPolicyRequest], bool]],
        tool_context: Any,
        audit_callback: Optional[Callable[[ToolAuditEvent], None]],
    ):
        if agent.allowed_tools is not None and tool_name not in agent.allowed_tools:
            self._emit_audit_event(
                audit_callback, "tool_denied", agent.name, tool_name, decision=False
            )
            raise ToolPolicyError(
                f"Tool {tool_name!r} is not allowed for agent {agent.name!r}"
            )

        if tool_policy is not None:
            try:
                decision = tool_policy(
                    ToolPolicyRequest(
                        agent_name=agent.name,
                        tool_name=tool_name,
                        arguments=deepcopy(arguments),
                        context=tool_context,
                    )
                )
            except Exception as error:
                self._emit_audit_event(
                    audit_callback,
                    "tool_policy_error",
                    agent.name,
                    tool_name,
                    error_type=type(error).__name__,
                )
                raise ToolPolicyError(
                    f"Tool policy callback failed for {tool_name!r}"
                ) from error

            if not isinstance(decision, bool):
                self._emit_audit_event(
                    audit_callback,
                    "tool_policy_error",
                    agent.name,
                    tool_name,
                    error_type="TypeError",
                )
                raise ToolPolicyError("Tool policy callback must return bool")
            if not decision:
                self._emit_audit_event(
                    audit_callback,
                    "tool_denied",
                    agent.name,
                    tool_name,
                    decision=False,
                )
                raise ToolPolicyError(
                    f"Tool policy denied {tool_name!r} for agent {agent.name!r}"
                )

        self._emit_audit_event(
            audit_callback, "tool_allowed", agent.name, tool_name, decision=True
        )

    # --------------------------
    # EXECUTION ENGINE (CORE)
    # --------------------------

    def run_agent(
        self,
        agent_name: str,
        prompt: str,
        api_base=None,
        api_key=None,
        api_version=None,
        max_steps: int = 8,
        max_tool_calls: int = 32,
        *,
        tool_policy: Optional[Callable[[ToolPolicyRequest], bool]] = None,
        tool_context: Any = None,
        audit_callback: Optional[Callable[[ToolAuditEvent], None]] = None,
    ):
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise ValueError("agent_name must be a non-empty string")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        for limit_name, limit in (
            ("max_steps", max_steps),
            ("max_tool_calls", max_tool_calls),
        ):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError(f"{limit_name} must be a positive integer")

        optional_params = {
        "api_base": api_base,
        "api_key": api_key,
        "api_version": api_version
         }
        agent = self.agents.get(agent_name)
        if not agent:
            raise ValueError("Agent not found")

        agent.create_client()

        state = AgentState()
        state.messages.append({"role": "user", "content": prompt})

        tools = [self._tool_schema(agent, t) for t in agent.server_meta.tools]
        active_params = {k: v for k, v in optional_params.items() if v is not None}
        response = completion(
            model=agent.model,
            messages=state.messages,
            tools=tools,
            tool_choice="auto" if tools else None,
            **active_params
        )

        step = 0
        tool_call_count = 0

        # --------------------------
        # EXECUTION LOOP
        # --------------------------

        while True:
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)

            if not tool_calls:
                state.log("final", msg)
                return response

            if step >= max_steps:
                state.log("stop", "max_steps_reached")
                raise ExecutionLimitError(
                    f"Agent exceeded max_steps={max_steps} before returning a final response"
                )
            if tool_call_count + len(tool_calls) > max_tool_calls:
                state.log("stop", "max_tool_calls_reached")
                raise ExecutionLimitError(
                    f"Agent requested more than max_tool_calls={max_tool_calls}"
                )

            parsed_tool_calls = []
            for call in tool_calls:
                tool_name = call.function.name
                if not isinstance(tool_name, str) or not tool_name:
                    raise ValueError("Tool call name must be a non-empty string")
                try:
                    args = json.loads(call.function.arguments)
                except (TypeError, json.JSONDecodeError) as error:
                    raise ValueError(
                        f"Tool {tool_name!r} arguments must be valid JSON"
                    ) from error
                if not isinstance(args, dict):
                    raise TypeError(
                        f"Tool {tool_name!r} arguments must decode to a JSON object"
                    )
                self._validate_tool_call(agent, tool_name, args)
                parsed_tool_calls.append((call, tool_name, args))

            for _, tool_name, args in parsed_tool_calls:
                self._authorize_tool_call(
                    agent,
                    tool_name,
                    args,
                    tool_policy,
                    tool_context,
                    audit_callback,
                )

            state.messages.append(msg)
            for call, tool_name, args in parsed_tool_calls:
                state.log("tool_call", {"tool": tool_name})
                self._emit_audit_event(
                    audit_callback, "tool_started", agent.name, tool_name
                )
                try:
                    if agent.server_meta.mode == "stdio":
                        state.log(
                            "tool_call_error", "Tool calls not supported in stdio mode"
                        )
                        result = self.server.call_tool(tool_name, args)
                    elif agent.server_meta.mode == "local":
                        result = self.execute_tool(agent, tool_name, **args)
                    else:
                        raise RuntimeError(
                            f"Unsupported agent mode: {agent.server_meta.mode}"
                        )
                except Exception as error:
                    self._emit_audit_event(
                        audit_callback,
                        "tool_failed",
                        agent.name,
                        tool_name,
                        error_type=type(error).__name__,
                    )
                    raise

                self._emit_audit_event(
                    audit_callback, "tool_succeeded", agent.name, tool_name
                )
                state.log("tool_result", {"tool": tool_name})

                state.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": str(result),
                    }
                )

            step += 1
            tool_call_count += len(tool_calls)
            response = completion(
                model=agent.model,
                messages=state.messages,
                tools=tools,
                tool_choice="auto",
                **active_params 
            )
