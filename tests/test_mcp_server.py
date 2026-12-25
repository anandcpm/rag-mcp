"""Call the tool through a real MCP client session, connected in memory."""
import asyncio
import json
import os
import subprocess
import sys

import pytest
from mcp.shared.memory import create_connected_server_and_client_session as connect

import mcp_server
import rag_core


def in_session(action):
    async def run():
        async with connect(mcp_server.mcp._mcp_server) as session:
            return await action(session)
    return asyncio.run(run())


def call(**arguments):
    return in_session(lambda session: session.call_tool("ask_faq", arguments))


def test_ask_faq_is_the_only_tool_and_its_schemas_match_the_brief(fake):
    [tool] = in_session(lambda session: session.list_tools()).tools
    assert tool.name == "ask_faq"
    assert tool.annotations.readOnlyHint is True
    assert tool.inputSchema["required"] == ["question"]
    top_k = tool.inputSchema["properties"]["top_k"]
    assert (top_k["default"], top_k["minimum"], top_k["maximum"]) == (4, 1, 10)
    assert set(tool.outputSchema["properties"]) == {"answer", "sources"}
    assert tool.outputSchema["additionalProperties"] is False


def test_result_is_exactly_answer_and_sources(fake):
    result = call(question="How do I reset my password?")
    expected = {"answer": "Use the reset link [faq_auth.md].", "sources": ["faq_auth.md", "faq_employee.md"]}
    assert not result.isError
    assert result.structuredContent == expected
    assert json.loads(result.content[0].text) == expected


@pytest.mark.parametrize("top_k", [1, 10])
def test_top_k_limits_are_inclusive(fake, top_k):
    assert not call(question="PTO?", top_k=top_k).isError


@pytest.mark.parametrize("arguments, field", [
    ({}, "question"),
    ({"question": ""}, "question"),
    ({"question": "  "}, "question"),
    ({"question": None}, "question"),
    ({"question": "PTO?", "top_k": 0}, "top_k"),
    ({"question": "PTO?", "top_k": 11}, "top_k"),
    ({"question": "PTO?", "top_k": 2.5}, "top_k"),
])
def test_bad_input_is_an_error_that_names_the_field(fake, arguments, field):
    result = call(**arguments)
    assert result.isError
    assert field in result.content[0].text
    assert fake.prompts == []  # rejected before any model call


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_internal_failure_hides_details_from_the_client(fake, monkeypatch, caplog, error):
    def fail(*args, **kwargs):
        raise error("secret detail")
    monkeypatch.setattr(rag_core, "_generate_answer", fail)
    result = call(question="PTO?")
    assert result.isError
    assert "could not answer" in result.content[0].text
    assert "secret" not in result.content[0].text
    assert "secret detail" in caplog.text


def test_question_text_is_not_logged(fake, caplog):
    with caplog.at_level("INFO"):
        call(question="password for jane.doe")
    assert "answered in" in caplog.text
    assert "jane" not in caplog.text


@pytest.mark.parametrize("env, message", [
    ({"OPENAI_API_KEY": ""}, "OPENAI_API_KEY is not set"),
    ({"FAQ_DIR": os.devnull}, "No FAQ content"),
])
def test_server_does_not_launch_when_misconfigured(env, message):
    result = subprocess.run([sys.executable, mcp_server.__file__], env={**os.environ, **env},
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert message in result.stderr
    assert result.stdout == ""
