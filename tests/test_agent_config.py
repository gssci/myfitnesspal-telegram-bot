import asyncio

import pytest
from langchain_core.messages import AIMessage

from mfp_agent.agent import MyFitnessPalAgent
from mfp_agent.config import (
    AgentSettings,
    AppConfig,
    _resolve_env,
    load_mcp_connections,
    set_config,
)


def test_resolve_env(monkeypatch):
    monkeypatch.setenv("TEST_AGENT_VALUE", "resolved")
    assert _resolve_env({"key": "prefix-${TEST_AGENT_VALUE}"}) == {"key": "prefix-resolved"}


def test_missing_env_raises(monkeypatch):
    monkeypatch.delenv("TEST_AGENT_MISSING", raising=False)
    with pytest.raises(ValueError, match="TEST_AGENT_MISSING"):
        _resolve_env("${TEST_AGENT_MISSING}")


def test_project_mcp_config_loads():
    connections = load_mcp_connections()
    assert connections["myfitnesspal"]["transport"] == "stdio"


class FakeGraph:
    def __init__(self):
        self.passed_config = None

    async def ainvoke(self, state, config):
        self.passed_config = config
        return {"messages": [*state["messages"], AIMessage(content="OK")]}


def run_one_request(agent_settings: AgentSettings) -> dict:
    config = set_config(AppConfig(agent=agent_settings))
    assert config.agent is agent_settings

    async def exercise():
        agent = MyFitnessPalAgent()
        agent._agent = FakeGraph()
        answer, _ = await agent.ask("hello")
        assert answer == "OK"
        return agent._agent.passed_config

    return asyncio.run(exercise())


def test_agent_limits_unconstrained_by_default():
    passed = run_one_request(AgentSettings())

    assert "recursion_limit" not in passed


def test_agent_recursion_limit_is_applied():
    passed = run_one_request(AgentSettings(recursion_limit=50))

    assert passed["recursion_limit"] == 50


def test_debug_off_attaches_no_trace_callback():
    passed = run_one_request(AgentSettings(debug=False))

    assert [type(callback).__name__ for callback in passed["callbacks"]] == [
        "ToolCallLogger"
    ]


def test_debug_on_attaches_the_trace_callback(tmp_path):
    passed = run_one_request(
        AgentSettings(debug=True, log_path=str(tmp_path / "trace.jsonl"))
    )

    assert "AgentTraceCallback" in [
        type(callback).__name__ for callback in passed["callbacks"]
    ]
