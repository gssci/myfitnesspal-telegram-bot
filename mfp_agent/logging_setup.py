from __future__ import annotations

import logging

from .config import get_config


def configure_logging() -> None:
    """Configure process-wide logging once, at the configured level.

    Every entry point (CLI, web, Telegram) calls this before it can log
    anything, so `agent.log_level` and the message format stay consistent no
    matter how the agent is run. Safe to call more than once:
    `logging.basicConfig` is a no-op after the first call unless a handler is
    already configured.
    """
    logging.basicConfig(
        level=get_config().agent.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx logs full request URLs, which can include the Telegram bot token
    # or MCP session cookies. Keep it quiet unless something goes wrong.
    logging.getLogger("httpx").setLevel(logging.WARNING)
