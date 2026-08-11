"""Configuration for the agent.

There are two files, and they never overlap:

- ``config.json`` holds every setting. It is committed, and it is the only
  place a setting can come from.
- ``.env`` holds only secrets — the MyFitnessPal credentials, the Telegram bot
  token and allowlist, and the LLM API key. Nothing there configures behaviour.

``mcp.json`` stays separate because it is the standard MCP client format,
shared with other MCP clients; its ``${ENV_VAR}`` placeholders read secrets
from ``.env``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATTERN = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")

CONFIG_FILE = PROJECT_ROOT / "config.json"
# The one LLM value that is a secret, so the one that lives in .env instead.
API_KEY_ENV_VAR = "OPENAI_API_KEY"

# Where the agent reaches the model. "local" points at an OpenAI-compatible
# server on this machine (llama-server, LM Studio, vLLM, Ollama's /v1
# endpoint...); "remote" points at a hosted OpenAI-compatible API. The two
# differ only in their defaults and in whether an API key is required, so any
# provider speaking that protocol works in either mode.
MODE_LOCAL = "local"
MODE_REMOTE = "remote"
SUPPORTED_MODES = (MODE_LOCAL, MODE_REMOTE)
DEFAULT_MODE = MODE_LOCAL

DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_REMOTE_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LOCAL_MODEL = "gemma-4-e4b"
# Local servers ignore the key, but the OpenAI client refuses to start without one.
LOCAL_API_KEY_PLACEHOLDER = "not-needed"

# What the model itself can accept. Audio is sent to the model raw, which only
# a multimodal model can handle, so anything else has to be told to stay in
# text. The last two are recognised names for capabilities that are not built
# yet; selecting one fails with a clear message rather than silently behaving
# like something else.
MULTIMODALITY_TEXT_ONLY = "text_only"
MULTIMODALITY_TEXT_AUDIO = "text_audio"
MULTIMODALITY_TEXT_IMAGE = "text_image"
MULTIMODALITY_AUDIO_TRANSCRIPTION = "audio_transcription"
SUPPORTED_MULTIMODALITY = (MULTIMODALITY_TEXT_ONLY, MULTIMODALITY_TEXT_AUDIO)
PLANNED_MULTIMODALITY = (MULTIMODALITY_TEXT_IMAGE, MULTIMODALITY_AUDIO_TRANSCRIPTION)
DEFAULT_MULTIMODALITY = MULTIMODALITY_TEXT_AUDIO


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """Everything needed to reach one OpenAI-compatible chat model."""

    mode: str = DEFAULT_MODE
    model: str = DEFAULT_LOCAL_MODEL
    base_url: str = DEFAULT_LOCAL_BASE_URL
    api_key: str = LOCAL_API_KEY_PLACEHOLDER
    multimodality: str = DEFAULT_MULTIMODALITY
    max_tokens: int | None = None
    temperature: float = 0.0

    @property
    def accepts_audio(self) -> bool:
        """Whether audio can be handed to the model as-is."""
        return self.multimodality == MULTIMODALITY_TEXT_AUDIO


@dataclass(frozen=True, slots=True)
class AgentSettings:
    timezone: str = "Europe/Rome"
    history_turns: int = 6
    recursion_limit: int | None = None
    debug: bool = False
    log_path: str = "logs/agent-debug.jsonl"
    log_prompts: bool = False
    log_level: str = "INFO"


@dataclass(frozen=True, slots=True)
class WebSettings:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass(frozen=True, slots=True)
class AppConfig:
    llm: LLMSettings = field(default_factory=LLMSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    web: WebSettings = field(default_factory=WebSettings)


_CONFIG: AppConfig | None = None


def get_config() -> AppConfig:
    """Return the process-wide configuration, loading config.json once."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG


def set_config(config: AppConfig) -> AppConfig:
    """Install the configuration every later get_config() call will see.

    Entry points call this once at startup when they have a command-line
    override to apply; tests use it to run against a configuration of their own.
    """
    global _CONFIG
    _CONFIG = config
    return config


def reset_config() -> None:
    """Forget the loaded configuration so the next read goes back to the file."""
    global _CONFIG
    _CONFIG = None


def load_config(path: Path | None = None, *, mode: str | None = None) -> AppConfig:
    """Read config.json, falling back to the defaults for anything it omits.

    `mode` overrides ``llm.mode`` for this run, which is how the Telegram CLI's
    optional local/remote argument works. .env is loaded here too, but only so
    that the secrets it holds are readable.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    raw = _read_config_file(path)
    _reject_unknown(raw, {"llm", "agent", "web"}, "config.json")
    return AppConfig(
        llm=_build_llm(raw.get("llm", {}), mode),
        agent=_build_agent(raw.get("agent", {})),
        web=_build_web(raw.get("web", {})),
    )


def load_mcp_connections(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load a standard mcp.json and resolve ${ENV_VAR} placeholders."""
    load_dotenv(PROJECT_ROOT / ".env")
    config_path = path or PROJECT_ROOT / "mcp.json"
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    servers = raw.get("mcpServers")
    if not isinstance(servers, dict) or not servers:
        raise ValueError(f"No mcpServers found in {config_path}")

    resolved = _resolve_env(servers)
    for name, connection in resolved.items():
        connection.setdefault("transport", "stdio")
        command = connection.get("command")
        if command and not Path(command).is_file():
            raise FileNotFoundError(f"MCP server '{name}' command not found: {command}")
    return resolved


def _read_config_file(path: Path | None) -> dict[str, Any]:
    """Read config.json. A path asked for explicitly has to exist."""
    config_path = path or CONFIG_FILE
    if not config_path.is_file():
        if path is not None:
            raise FileNotFoundError(f"Config file not found: {config_path}")
        return {}
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    return raw


def _build_llm(section: dict[str, Any], mode: str | None) -> LLMSettings:
    _reject_unknown(
        section,
        {"mode", "model", "base_url", "multimodality", "max_tokens", "temperature"},
        "config.json llm",
        # The key is a secret, so it is deliberately not settable here.
        hints={"api_key": f"the API key is read from {API_KEY_ENV_VAR} in .env"},
    )

    resolved_mode = _text("llm.mode", mode or section.get("mode") or DEFAULT_MODE).lower()
    if resolved_mode not in SUPPORTED_MODES:
        raise ValueError(
            f"Unknown llm.mode {resolved_mode!r}; expected one of {SUPPORTED_MODES}"
        )
    is_local = resolved_mode == MODE_LOCAL

    model = section.get("model") or (DEFAULT_LOCAL_MODEL if is_local else None)
    if not model:
        raise ValueError(
            'No model configured: set "model" in the llm section of config.json '
            "to the name the remote API expects."
        )

    api_key = os.getenv(API_KEY_ENV_VAR) or (
        LOCAL_API_KEY_PLACEHOLDER if is_local else None
    )
    if not api_key:
        raise ValueError(
            f"No API key for the remote LLM: set {API_KEY_ENV_VAR} in .env "
            "(secrets live there, not in config.json)."
        )

    multimodality = _text(
        "llm.multimodality", section.get("multimodality") or DEFAULT_MULTIMODALITY
    ).lower()
    if multimodality in PLANNED_MULTIMODALITY:
        raise ValueError(
            f"llm.multimodality {multimodality!r} is recognised but not implemented "
            f"yet; use one of {SUPPORTED_MULTIMODALITY}"
        )
    if multimodality not in SUPPORTED_MULTIMODALITY:
        raise ValueError(
            f"Unknown llm.multimodality {multimodality!r}; expected one of "
            f"{SUPPORTED_MULTIMODALITY}"
        )

    return LLMSettings(
        mode=resolved_mode,
        model=_text("llm.model", model),
        base_url=_text(
            "llm.base_url",
            section.get("base_url")
            or (DEFAULT_LOCAL_BASE_URL if is_local else DEFAULT_REMOTE_BASE_URL),
        ),
        api_key=api_key,
        multimodality=multimodality,
        max_tokens=_optional_int("llm.max_tokens", section.get("max_tokens")),
        temperature=_number("llm.temperature", section.get("temperature", 0.0)),
    )


def _build_agent(section: dict[str, Any]) -> AgentSettings:
    defaults = AgentSettings()
    _reject_unknown(
        section,
        {
            "timezone",
            "history_turns",
            "recursion_limit",
            "debug",
            "log_path",
            "log_prompts",
            "log_level",
        },
        "config.json agent",
    )
    history_turns = _optional_int("agent.history_turns", section.get("history_turns"))
    if history_turns is not None and history_turns < 1:
        raise ValueError("agent.history_turns must be a positive integer")
    return AgentSettings(
        timezone=_text("agent.timezone", section.get("timezone", defaults.timezone)),
        history_turns=defaults.history_turns if history_turns is None else history_turns,
        recursion_limit=_optional_int(
            "agent.recursion_limit", section.get("recursion_limit")
        ),
        debug=_flag("agent.debug", section.get("debug", defaults.debug)),
        log_path=_text("agent.log_path", section.get("log_path", defaults.log_path)),
        log_prompts=_flag(
            "agent.log_prompts", section.get("log_prompts", defaults.log_prompts)
        ),
        log_level=_text(
            "agent.log_level", section.get("log_level", defaults.log_level)
        ).upper(),
    )


def _build_web(section: dict[str, Any]) -> WebSettings:
    defaults = WebSettings()
    _reject_unknown(section, {"host", "port"}, "config.json web")
    port = _optional_int("web.port", section.get("port"))
    return WebSettings(
        host=_text("web.host", section.get("host", defaults.host)),
        port=defaults.port if port is None else port,
    )


def _reject_unknown(
    section: dict[str, Any],
    allowed: set[str],
    where: str,
    hints: dict[str, str] | None = None,
) -> None:
    """Fail on a key nobody reads, so a typo is never silently ignored."""
    if not isinstance(section, dict):
        raise ValueError(f"The {where} section must be a JSON object")
    for key in section:
        if key in allowed or key.startswith("_"):
            continue
        hint = (hints or {}).get(key)
        detail = f" — {hint}" if hint else f"; expected one of {sorted(allowed)}"
        raise ValueError(f"Unknown key {key!r} in {where}{detail}")


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def _optional_int(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def _resolve_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        result = os.getenv(name)
        if result is None:
            raise ValueError(f"Required environment variable {name} is not set")
        return result

    return ENV_PATTERN.sub(replace, value)
