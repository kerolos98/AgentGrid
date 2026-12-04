import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentgrid.client import BackgroundLoop, MCPClient
from agentgrid.components import MCPTool
from agentgrid.orchestrator import (
    ExecutionLimitError,
    Orchestrator,
    ToolPolicyError,
)
from agentgrid.utils.utils import parse_doc


def test_parse_doc_extracts_tool_metadata_and_ignores_empty_docstrings():
    metadata = parse_doc(
        """
        type: tool
        name: sum_data
        description: Sum a list of numbers
        """
    )

    assert metadata == {
        "type": "tool",
        "name": "sum_data",
        "description": "Sum a list of numbers",
    }
    assert parse_doc(None) == {}


def test_multiple_agents_share_the_local_server_mode():
    orchestrator = Orchestrator({})

    orchestrator.add_agent("first", "model-a")
    orchestrator.add_agent("second", "model-b")

    assert orchestrator.agents["first"].server_meta.mode == "local"
    assert orchestrator.agents["second"].server_meta.mode == "local"


def test_run_agent_keeps_tool_call_history_for_followup_completion():
    def add_one(value: int):
        return value + 1

    def multiply_by_two(value: int):
        return value * 2

    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(add_one, {"type": "tool", "name": "add_one", "description": "Add one"})
    )
    orchestrator.tools_list.append(
        MCPTool(
            multiply_by_two,
            {"type": "tool", "name": "multiply_by_two", "description": "Multiply by two"},
        )
    )
    orchestrator.add_agent("worker", "test-model")

    assistant_message = SimpleNamespace(
        tool_calls=[
            SimpleNamespace(
                id="call-1",
                function=SimpleNamespace(
                    name="add_one",
                    arguments=json.dumps({"value": 2}),
                ),
            ),
            SimpleNamespace(
                id="call-2",
                function=SimpleNamespace(
                    name="multiply_by_two",
                    arguments=json.dumps({"value": 2}),
                ),
            ),
        ]
    )
    first_response = SimpleNamespace(
        choices=[SimpleNamespace(message=assistant_message)]
    )
    final_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))]
    )

    with patch(
        "agentgrid.orchestrator.completion",
        side_effect=[first_response, final_response],
    ) as completion:
        orchestrator.run_agent("worker", "calculate")

    followup_messages = completion.call_args_list[1].kwargs["messages"]
    assert followup_messages[0] == {"role": "user", "content": "calculate"}
    assert followup_messages[1] is assistant_message
    assert followup_messages[2] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "3",
    }
    assert followup_messages[3] == {
        "role": "tool",
        "tool_call_id": "call-2",
        "content": "4",
    }


def test_local_client_does_not_start_a_background_event_loop():
    client = MCPClient(mode="local")

    assert client.bg is None


def test_local_client_context_manager_connects_and_closes_cleanly():
    client = MCPClient(
        mode="local",
        orch_kit=SimpleNamespace(tools_list=[], resources_list=[], prompts_list=[]),
    )

    with client as connected:
        assert connected is client
        assert connected.list_tools() == []

    assert client.bg is None


def test_background_loop_can_be_closed_without_leaking_its_thread():
    loop = BackgroundLoop()
    thread = loop.thread

    try:
        assert loop.run(asyncio.sleep(0, result="ready")) == "ready"
    finally:
        loop.close()

    assert not thread.is_alive()


@pytest.mark.parametrize(
    ("limit_name", "limit_value"),
    [
        ("max_steps", 0),
        ("max_steps", True),
        ("max_tool_calls", -1),
        ("max_tool_calls", 1.5),
    ],
)
def test_run_agent_rejects_invalid_execution_limits(limit_name, limit_value):
    orchestrator = Orchestrator({})
    orchestrator.add_agent("worker", "test-model")

    with pytest.raises(ValueError, match=f"{limit_name} must be a positive integer"):
        orchestrator.run_agent("worker", "work", **{limit_name: limit_value})


@pytest.mark.parametrize(
    ("agent_name", "prompt", "error"),
    [
        ("worker", " ", "prompt must be a non-empty string"),
        (" ", "work", "agent_name must be a non-empty string"),
    ],
)
def test_run_agent_rejects_empty_agent_name_or_prompt(agent_name, prompt, error):
    with pytest.raises(ValueError, match=error):
        Orchestrator({}).run_agent(agent_name, prompt)


def test_run_agent_rejects_tool_call_batch_that_exceeds_limit_before_execution():
    executed = []

    def run_tool(value: int):
        executed.append(value)
        return value

    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(run_tool, {"type": "tool", "name": "run_tool"})
    )
    orchestrator.add_agent("worker", "test-model")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(
                                name="run_tool", arguments='{"value": 1}'
                            ),
                        ),
                        SimpleNamespace(
                            id="call-2",
                            function=SimpleNamespace(
                                name="run_tool", arguments='{"value": 2}'
                            ),
                        ),
                    ]
                )
            )
        ]
    )

    with patch(
        "agentgrid.orchestrator.completion", return_value=response
    ), pytest.raises(ExecutionLimitError, match="max_tool_calls=1"):
        orchestrator.run_agent("worker", "work", max_tool_calls=1)

    assert executed == []


def test_run_agent_validates_the_entire_tool_batch_before_execution():
    executed = []

    def run_tool(value: int):
        executed.append(value)
        return value

    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(run_tool, {"type": "tool", "name": "run_tool"})
    )
    orchestrator.add_agent("worker", "test-model")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(
                                name="run_tool", arguments='{"value": 1}'
                            ),
                        ),
                        SimpleNamespace(
                            id="call-2",
                            function=SimpleNamespace(name="run_tool", arguments="{}"),
                        ),
                    ]
                )
            )
        ]
    )

    with patch(
        "agentgrid.orchestrator.completion", return_value=response
    ), pytest.raises(TypeError):
        orchestrator.run_agent("worker", "work")

    assert executed == []


def test_run_agent_raises_when_model_keeps_requesting_tools_after_max_steps():
    executed = []

    def run_tool():
        executed.append(True)
        return "done"

    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(run_tool, {"type": "tool", "name": "run_tool"})
    )
    orchestrator.add_agent("worker", "test-model")

    def tool_response(call_id):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        tool_calls=[
                            SimpleNamespace(
                                id=call_id,
                                function=SimpleNamespace(
                                    name="run_tool", arguments="{}"
                                ),
                            )
                        ]
                    )
                )
            ]
        )

    with patch(
        "agentgrid.orchestrator.completion",
        side_effect=[tool_response("call-1"), tool_response("call-2")],
    ), pytest.raises(ExecutionLimitError, match="max_steps=1"):
        orchestrator.run_agent("worker", "work", max_steps=1)

    assert executed == [True]


@pytest.mark.parametrize("arguments", ["not-json", "[]"])
def test_run_agent_rejects_invalid_tool_argument_payloads(arguments):
    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(lambda: "done", {"type": "tool", "name": "run_tool"})
    )
    orchestrator.add_agent("worker", "test-model")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(
                                name="run_tool", arguments=arguments
                            ),
                        )
                    ]
                )
            )
        ]
    )

    with patch(
        "agentgrid.orchestrator.completion", return_value=response
    ), pytest.raises((ValueError, TypeError), match="arguments"):
        orchestrator.run_agent("worker", "work")


def test_execute_tool_rejects_arguments_outside_the_function_signature():
    def run_tool(value):
        return value

    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(run_tool, {"type": "tool", "name": "run_tool"})
    )
    orchestrator.add_agent("worker", "test-model")

    with pytest.raises(TypeError):
        orchestrator.execute_tool(
            orchestrator.agents["worker"], "run_tool", unexpected=True
        )


def test_background_loop_cancels_pending_tasks_when_closed():
    loop = BackgroundLoop()

    async def create_pending_task():
        return asyncio.create_task(asyncio.sleep(60))

    task = loop.run(create_pending_task())

    loop.close()

    assert task.cancelled()


def _tool_call_response(tool_name, arguments):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(
                                name=tool_name, arguments=json.dumps(arguments)
                            ),
                        )
                    ]
                )
            )
        ]
    )


def _final_response():
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))]
    )


def test_agent_allowlist_allows_configured_tools_and_denies_others_before_execution():
    executed = []
    events = []

    def safe_tool(secret):
        executed.append(secret)
        return "sensitive result"

    def blocked_tool(secret):
        executed.append(secret)
        return "blocked"

    orchestrator = Orchestrator({})
    orchestrator.tools_list.extend(
        [
            MCPTool(safe_tool, {"type": "tool", "name": "safe_tool"}),
            MCPTool(blocked_tool, {"type": "tool", "name": "blocked_tool"}),
        ]
    )
    orchestrator.add_agent("worker", "test-model", allowed_tools=["safe_tool"])
    audit = events.append

    with patch(
        "agentgrid.orchestrator.completion",
        side_effect=[
            _tool_call_response("safe_tool", {"secret": "credential"}),
            _final_response(),
            _tool_call_response("blocked_tool", {"secret": "credential"}),
        ],
    ):
        orchestrator.run_agent("worker", "run safe", audit_callback=audit)
        with pytest.raises(ToolPolicyError, match="not allowed"):
            orchestrator.run_agent("worker", "run blocked", audit_callback=audit)

    assert executed == ["credential"]
    assert [event.event for event in events] == [
        "tool_allowed",
        "tool_started",
        "tool_succeeded",
        "tool_denied",
    ]
    assert all(
        set(event.__dict__)
        == {
            "event",
            "agent_name",
            "tool_name",
            "decision",
            "error_type",
        }
        for event in events
    )
    assert "credential" not in repr(events)
    assert "sensitive result" not in repr(events)

    with pytest.raises(ToolPolicyError, match="not allowed"):
        orchestrator.execute_tool(
            orchestrator.agents["worker"],
            "blocked_tool",
            secret="credential",
        )
    assert executed == ["credential"]


def test_run_policy_receives_only_that_runs_context_and_denial_has_no_side_effects():
    executed = []
    requests = []

    def perform(value):
        executed.append(value)
        return value

    def policy(request):
        requests.append(request)
        return request.context["allow"]

    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(perform, {"type": "tool", "name": "perform"})
    )
    orchestrator.add_agent("worker", "test-model")

    with patch(
        "agentgrid.orchestrator.completion",
        side_effect=[
            _tool_call_response("perform", {"value": "first"}),
            _final_response(),
            _tool_call_response("perform", {"value": "second"}),
            _tool_call_response("perform", {"value": "third"}),
            _final_response(),
        ],
    ):
        orchestrator.run_agent(
            "worker",
            "first run",
            tool_policy=policy,
            tool_context={"run": "first", "allow": True},
        )
        with pytest.raises(ToolPolicyError, match="denied"):
            orchestrator.run_agent(
                "worker",
                "second run",
                tool_policy=policy,
                tool_context={"run": "second", "allow": False},
            )
        orchestrator.run_agent("worker", "third run")

    assert [request.context["run"] for request in requests] == ["first", "second"]
    assert [request.arguments for request in requests] == [
        {"value": "first"},
        {"value": "second"},
    ]
    assert executed == ["first", "third"]


def test_run_policy_preflights_every_call_in_batch_before_executing_any():
    executed = []
    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(
            lambda value: executed.append(value),
            {"type": "tool", "name": "perform"},
        )
    )
    orchestrator.add_agent("worker", "test-model")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(
                                name="perform", arguments='{"value": "first"}'
                            ),
                        ),
                        SimpleNamespace(
                            id="call-2",
                            function=SimpleNamespace(
                                name="perform", arguments='{"value": "second"}'
                            ),
                        ),
                    ]
                )
            )
        ]
    )

    def policy(request):
        return request.arguments["value"] == "first"

    with (
        patch("agentgrid.orchestrator.completion", return_value=response),
        pytest.raises(ToolPolicyError, match="denied"),
    ):
        orchestrator.run_agent("worker", "work", tool_policy=policy)

    assert executed == []


def test_run_policy_callback_errors_are_explicit_and_prevent_tool_execution():
    executed = []
    events = []

    def perform():
        executed.append(True)

    def broken_policy(_request):
        raise RuntimeError("policy service unavailable")

    orchestrator = Orchestrator({})
    orchestrator.tools_list.append(
        MCPTool(perform, {"type": "tool", "name": "perform"})
    )
    orchestrator.add_agent("worker", "test-model")

    with (
        patch(
            "agentgrid.orchestrator.completion",
            return_value=_tool_call_response("perform", {}),
        ),
        pytest.raises(ToolPolicyError, match="callback failed") as error,
    ):
        orchestrator.run_agent(
            "worker",
            "work",
            tool_policy=broken_policy,
            tool_context={"tenant": "x"},
            audit_callback=events.append,
        )

    assert isinstance(error.value.__cause__, RuntimeError)
    assert executed == []
    assert [(event.event, event.error_type) for event in events] == [
        ("tool_policy_error", "RuntimeError")
    ]
    assert "policy service unavailable" not in repr(events)
