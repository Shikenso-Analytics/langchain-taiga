"""The delete tool through a real MCP server (5.8.0).

The dialog's answer reaches the tool in its worker thread, and only Accept deletes. A
fresh ``make_mcp()`` instance, not the shared ``mcp``: AGENTS.md explains why an
in-memory client must not start the shared server's lifespan.
"""

import json

import mcp_types as mt
import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from mcp.shared.exceptions import MCPError

from langchain_taiga.mcp import make_mcp
from tests.unit_tests.test_delete_entity import env  # noqa: F401  (fixture)


def _handler(answer, calls):
    async def handle(message, response_type, params, context):
        calls.append(message)
        return answer

    return handle


async def _delete(**client_kw):
    async with Client(make_mcp(), **client_kw) as client:
        result = await client.call_tool(
            "delete_entity_by_ref_tool",
            {"project_slug": "p", "entity_ref": 5, "entity_type": "task"},
            raise_on_error=False,
        )
    return result


@pytest.mark.asyncio
async def test_accept_through_the_server_deletes(env):  # noqa: F811
    calls = []
    result = await _delete(elicitation_handler=_handler({}, calls))
    assert json.loads(result.content[0].text)["deleted"] is True
    assert env.entity.deleted_calls == ["/tasks/500"]
    assert calls == ['Delete task #5 "Old task" in p? This cannot be undone.']


@pytest.mark.asyncio
async def test_decline_through_the_server_deletes_nothing(env):  # noqa: F811
    calls = []
    result = await _delete(
        elicitation_handler=_handler(ElicitResult(action="decline"), calls)
    )
    assert json.loads(result.content[0].text)["deleted"] is False
    assert env.entity.deleted_calls == []
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_a_client_without_dialogs_deletes_nothing(env):  # noqa: F811
    """The client refuses the dialog itself; the tool never deletes."""
    with pytest.raises(MCPError, match="Elicitation not supported"):
        await _delete()
    assert env.entity.deleted_calls == []


ARGS = {"project_slug": "p", "entity_ref": 5, "entity_type": "task"}


async def _leg(server, arguments, responses=None, state=None):
    """One raw MCP leg: the InputRequiredResult, the tool's text, or the error text."""
    async with Client(server) as client:
        try:
            result = await client.session.call_tool(
                name="delete_entity_by_ref_tool",
                arguments=arguments,
                input_responses=responses,
                request_state=state,
                allow_input_required=True,
            )
        except MCPError as e:
            return f"MCPError: {e}"
    if isinstance(result, mt.InputRequiredResult):
        return result
    return result.content[0].text if result.content else repr(result)


@pytest.mark.asyncio
async def test_a_sealed_confirmation_works_only_where_and_for_what_it_was_asked(env):  # noqa: F811
    """fastmcp seals request_state per process and per call: a restart between the
    legs (a second server) and a replay for another entity are refused before the tool
    runs. The last call is the control: the same answer, on the server and for the
    entity that asked, deletes."""
    server = make_mcp()
    first = await _leg(server, ARGS)
    accept = {"confirm": mt.ElicitResult(action="accept", content={})}
    sealed = first.request_state

    restarted = await _leg(make_mcp(), ARGS, accept, sealed)
    assert "requestState" in restarted and env.entity.deleted_calls == []

    other = await _leg(server, {**ARGS, "entity_ref": 6}, accept, sealed)
    assert "requestState" in other and env.entity.deleted_calls == []

    same = await _leg(server, ARGS, accept, sealed)
    assert json.loads(same)["deleted"] is True
    assert env.entity.deleted_calls == ["/tasks/500"]
