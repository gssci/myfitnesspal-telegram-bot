import json

import pytest

from mfp_agent import config as config_module
from mfp_agent.config import (
    API_KEY_ENV_VAR,
    DEFAULT_LOCAL_BASE_URL,
    DEFAULT_REMOTE_BASE_URL,
    MODE_LOCAL,
    MODE_REMOTE,
    MULTIMODALITY_TEXT_AUDIO,
    MULTIMODALITY_TEXT_ONLY,
    AppConfig,
    load_config,
)


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch, tmp_path):
    """Resolve configuration from this test alone, not the developer's files."""
    monkeypatch.setattr(config_module, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(config_module, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.delenv(API_KEY_ENV_VAR, raising=False)


def write_config(tmp_path, **sections):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(sections), encoding="utf-8")
    return path


# --- defaults ---------------------------------------------------------------


def test_defaults_apply_without_a_config_file():
    config = load_config()

    assert config == AppConfig()
    assert config.llm.mode == MODE_LOCAL
    assert config.llm.model == "gemma-4-e4b"
    assert config.llm.base_url == DEFAULT_LOCAL_BASE_URL
    assert config.llm.api_key == "not-needed"
    assert config.llm.multimodality == MULTIMODALITY_TEXT_AUDIO
    assert config.agent.timezone == "Europe/Rome"
    assert config.agent.history_turns == 6
    assert config.web.port == 8000


def test_a_partial_section_keeps_the_other_defaults(tmp_path):
    write_config(tmp_path, agent={"timezone": "America/New_York"})

    config = load_config()

    assert config.agent.timezone == "America/New_York"
    assert config.agent.history_turns == 6
    assert config.agent.log_level == "INFO"


# --- llm --------------------------------------------------------------------


def test_llm_section_is_read(tmp_path, monkeypatch):
    write_config(
        tmp_path,
        llm={
            "mode": "remote",
            "model": "gpt-5.1",
            "base_url": "https://api.example.invalid/v1",
            "multimodality": "text_only",
            "max_tokens": 512,
            "temperature": 0.2,
        },
    )
    monkeypatch.setenv(API_KEY_ENV_VAR, "sk-test")

    config = load_config()

    assert config.llm.mode == MODE_REMOTE
    assert config.llm.model == "gpt-5.1"
    assert config.llm.base_url == "https://api.example.invalid/v1"
    assert config.llm.multimodality == MULTIMODALITY_TEXT_ONLY
    assert config.llm.accepts_audio is False
    assert config.llm.max_tokens == 512
    assert config.llm.temperature == 0.2


def test_remote_mode_defaults_to_the_openai_api(tmp_path, monkeypatch):
    write_config(tmp_path, llm={"mode": "remote", "model": "gpt-5.1"})
    monkeypatch.setenv(API_KEY_ENV_VAR, "sk-test")

    config = load_config()

    assert config.llm.base_url == DEFAULT_REMOTE_BASE_URL
    assert config.llm.api_key == "sk-test"


def test_remote_mode_requires_a_model(tmp_path, monkeypatch):
    write_config(tmp_path, llm={"mode": "remote"})
    monkeypatch.setenv(API_KEY_ENV_VAR, "sk-test")

    with pytest.raises(ValueError, match="No model configured"):
        load_config()


def test_remote_mode_requires_the_api_key_from_dotenv(tmp_path):
    write_config(tmp_path, llm={"mode": "remote", "model": "gpt-5.1"})

    with pytest.raises(ValueError, match=f"set {API_KEY_ENV_VAR} in .env"):
        load_config()


def test_the_api_key_cannot_be_configured_in_the_file(tmp_path):
    write_config(tmp_path, llm={"api_key": "sk-leaked"})

    with pytest.raises(ValueError, match=f"read from {API_KEY_ENV_VAR} in .env"):
        load_config()


def test_mode_argument_overrides_the_file(tmp_path, monkeypatch):
    write_config(tmp_path, llm={"mode": "remote", "model": "gpt-5.1"})
    monkeypatch.setenv(API_KEY_ENV_VAR, "sk-test")

    config = load_config(mode="local")

    assert config.llm.mode == MODE_LOCAL
    assert config.llm.base_url == DEFAULT_LOCAL_BASE_URL


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="Unknown llm.mode"):
        load_config(mode="bogus")


def test_planned_multimodality_fails_clearly(tmp_path):
    write_config(tmp_path, llm={"multimodality": "audio_transcription"})

    with pytest.raises(ValueError, match="not implemented yet"):
        load_config()


def test_unknown_multimodality_is_rejected(tmp_path):
    write_config(tmp_path, llm={"multimodality": "video"})

    with pytest.raises(ValueError, match="Unknown llm.multimodality"):
        load_config()


# --- validation -------------------------------------------------------------


def test_a_misspelled_key_is_rejected(tmp_path):
    write_config(tmp_path, llm={"base_ur1": "http://example.invalid/v1"})

    with pytest.raises(ValueError, match="Unknown key 'base_ur1' in config.json llm"):
        load_config()


def test_an_unknown_section_is_rejected(tmp_path):
    write_config(tmp_path, telegram={"token": "nope"})

    with pytest.raises(ValueError, match="Unknown key 'telegram' in config.json"):
        load_config()


def test_comment_keys_are_allowed(tmp_path):
    write_config(tmp_path, _comment=["notes"], llm={"_note": "hi", "model": "m"})

    assert load_config().llm.model == "m"


def test_history_turns_must_be_positive(tmp_path):
    write_config(tmp_path, agent={"history_turns": 0})

    with pytest.raises(ValueError, match="history_turns must be a positive integer"):
        load_config()


def test_a_wrongly_typed_value_is_reported(tmp_path):
    write_config(tmp_path, agent={"debug": "yes"})

    with pytest.raises(ValueError, match="agent.debug must be true or false"):
        load_config()


def test_max_tokens_must_be_an_integer(tmp_path):
    write_config(tmp_path, llm={"max_tokens": "lots"})

    with pytest.raises(ValueError, match="llm.max_tokens must be an integer"):
        load_config()


def test_an_explicit_missing_path_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(tmp_path / "absent.json")
