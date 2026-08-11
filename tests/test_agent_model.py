import asyncio

import pytest
from langchain_openai import ChatOpenAI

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


def test_audio_is_refused_when_the_model_is_text_only():
    set_config(AppConfig(llm=LLMSettings(multimodality=MULTIMODALITY_TEXT_ONLY)))
    agent = MyFitnessPalAgent()

    with pytest.raises(AudioNotSupportedError, match="text_only"):
        asyncio.run(agent.ask_audio(b"RIFF fake wav"))
