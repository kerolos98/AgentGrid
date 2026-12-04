import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

from agentgrid.client import BackgroundLoop, MCPClient
from agentgrid.components import MCPTool
from agentgrid.orchestrator import Orchestrator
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


def test_background_loop_can_be_closed_without_leaking_its_thread():
    loop = BackgroundLoop()
    thread = loop.thread

    try:
        assert loop.run(asyncio.sleep(0, result="ready")) == "ready"
    finally:
        loop.close()

    assert not thread.is_alive()
