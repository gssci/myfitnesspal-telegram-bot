import asyncio
from contextlib import asynccontextmanager

import pytest
from langchain_openai import ChatOpenAI

from mfp_agent import agent as agent_module
from mfp_agent.agent import AudioNotSupportedError, MyFitnessPalAgent
from mfp_agent.config import (
    MODE_REMOTE,
    MULTIMODALITY_TEXT_ONLY,
    AppConfig,
    LLMSettings,
    set_config,
)


def test_the_model_is_built_from_the_configured_llm_settings():
    set_config(
        AppConfig(
            llm=LLMSettings(
                mode=MODE_REMOTE,
                model="gpt-5.1",
                base_url="https://api.example.invalid/v1",
                api_key="sk-test",
                max_tokens=1024,
            )
        )
    )
    agent = MyFitnessPalAgent()

    model = agent._build_model()

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "gpt-5.1"
    assert model.max_tokens == 1024


def test_the_calculator_joins_the_filtered_mcp_tools(monkeypatch):
    """The agent's toolset is the essential MCP tools plus the local calculator."""
    set_config(AppConfig())
    served = ["mfp_log_food", "mfp_get_diary", "mfp_get_food_details"]

    class _Tool:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Client:
        def __init__(self, connections):
            self.connections = connections

        @asynccontextmanager
        async def session(self, server_name):
            yield server_name

    async def _load_tools(session):
        return [_Tool(name) for name in served]

    monkeypatch.setattr(agent_module, "load_mcp_connections", lambda: {"myfitnesspal": {}})
    monkeypatch.setattr(agent_module, "MultiServerMCPClient", _Client)
    monkeypatch.setattr(agent_module, "load_mcp_tools", _load_tools)
    monkeypatch.setattr(agent_module, "create_agent", lambda **kwargs: object())
    monkeypatch.setattr(MyFitnessPalAgent, "_build_model", lambda self: object())

    async def run() -> list[str]:
        agent = MyFitnessPalAgent()
        try:
            await agent.start()
            return list(agent.tool_names)
        finally:
            await agent.close()

    tool_names = asyncio.run(run())

    assert "calculator" in tool_names
    assert "mfp_log_food" in tool_names
    # Still filtered: a tool the server offers but the agent does not advertise.
    assert "mfp_get_food_details" not in tool_names


def test_audio_is_refused_when_the_model_is_text_only():
    set_config(AppConfig(llm=LLMSettings(multimodality=MULTIMODALITY_TEXT_ONLY)))
    agent = MyFitnessPalAgent()

    with pytest.raises(AudioNotSupportedError, match="text_only"):
        asyncio.run(agent.ask_audio(b"RIFF fake wav"))
