from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from telegram import Message, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from telegram.helpers import escape_markdown

from .agent import MyFitnessPalAgent
from .audio import convert_to_model_wav
from .config import PROJECT_ROOT, SUPPORTED_MODES, load_config, set_config
from .logging_setup import configure_logging

LOGGER = logging.getLogger(__name__)
TELEGRAM_MESSAGE_LIMIT = 4096
# Escaping can double a chunk's length, so both limits are held below half of
# TELEGRAM_MESSAGE_LIMIT to keep the escaped message sendable.
TELEGRAM_MARKDOWN_CHUNK_LIMIT = 2000
TELEGRAM_FALLBACK_CHUNK_LIMIT = 1800

# MarkdownV2 reserves these characters: any one of them meant literally has to
# be backslash-escaped, or Telegram rejects the whole message.
MARKDOWN_V2_RESERVED = frozenset(r"_*[]()~`>#+-=|{}.!")

# Auto-restart tuning: if the bot process crashes, relaunch it with
# exponential backoff instead of exiting. The backoff resets once a run has
# stayed healthy for RESTART_HEALTHY_UPTIME seconds, so one bad crash doesn't
# slow down recovery from a later, unrelated one.
DEFAULT_RESTART_DELAY = 5.0
MAX_RESTART_DELAY = 300.0
RESTART_HEALTHY_UPTIME = 60.0


@dataclass(slots=True)
class _AgentRequest:
    content: str | bytes
    history: list[BaseMessage] | None
    session_id: str
    result: asyncio.Future[tuple[str, list[BaseMessage]]]


def parse_allowed_user_ids(value: str | None) -> set[int]:
    """Parse a comma-separated Telegram user ID allowlist, closed by default."""
    if value is None or not value.strip():
        return set()
    try:
        return {int(item.strip()) for item in value.split(",") if item.strip()}
    except ValueError as exc:
        raise ValueError(
            "TELEGRAM_ALLOWED_USER_IDS must contain comma-separated numeric IDs"
        ) from exc


def split_telegram_text(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Split a response into Telegram-safe messages, preferring line boundaries."""
    if limit < 1:
        raise ValueError("limit must be positive")
    chunks: list[str] = []
    remaining = text or "The agent returned no text response."
    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit + 1)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, limit + 1)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def count_unescaped_asterisks(text: str) -> int:
    """Count the asterisks that MarkdownV2 would read as bold markers."""
    count = 0
    index = 0
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == "*":
            count += 1
        index += 1
    return count


def harden_markdown_v2(text: str) -> str:
    """Escape an agent reply for MarkdownV2, keeping balanced *bold* markers.

    The agent is told to write plain text plus ``*bold*``, but a small local
    model cannot be trusted to escape MyFitnessPal's punctuation-heavy output
    (``Greek yogurt 0.1% (170 g)``) on every reply. Escaping here instead of in
    the prompt leaves the model one formatting rule to follow and makes a
    rejected message very unlikely. Asterisks survive only when they pair up,
    since a stray one would make Telegram reject the message; any backslash
    escape the model did emit is left as it is.
    """
    keep_bold = count_unescaped_asterisks(text) % 2 == 0
    escaped: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            # Preserve an escape the model already wrote; escape a lone slash.
            if index + 1 < len(text) and text[index + 1] in MARKDOWN_V2_RESERVED:
                escaped.append(text[index : index + 2])
                index += 2
                continue
            escaped.append("\\\\")
        elif char == "*" and keep_bold:
            escaped.append(char)
        elif char in MARKDOWN_V2_RESERVED:
            escaped.append("\\" + char)
        else:
            escaped.append(char)
        index += 1
    return "".join(escaped)


async def send_agent_response(message: Message, text: str) -> None:
    """Send MarkdownV2, falling back to fully escaped text if Telegram refuses."""
    # Split before escaping so a chunk boundary can never land inside an escape
    # pair, and so each chunk's escaped length stays within the message limit.
    for chunk in split_telegram_text(text, limit=TELEGRAM_MARKDOWN_CHUNK_LIMIT):
        try:
            await message.reply_text(
                harden_markdown_v2(chunk), parse_mode=ParseMode.MARKDOWN_V2
            )
        except BadRequest:
            LOGGER.warning(
                "Telegram rejected the agent's MarkdownV2; sending escaped fallback"
            )
            for fallback_chunk in split_telegram_text(
                chunk, limit=TELEGRAM_FALLBACK_CHUNK_LIMIT
            ):
                await message.reply_text(
                    escape_markdown(fallback_chunk, version=2),
                    parse_mode=ParseMode.MARKDOWN_V2,
                )


class TelegramAgentBot:
    def __init__(
        self,
        agent: MyFitnessPalAgent | None = None,
        allowed_user_ids: set[int] | None = None,
    ) -> None:
        self.agent = agent or MyFitnessPalAgent()
        self.allowed_user_ids = allowed_user_ids or set()
        self.histories: dict[str, list[BaseMessage]] = {}
        self._session_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._requests: asyncio.Queue[_AgentRequest | None] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._worker_ready: asyncio.Future[None] | None = None

    async def startup(self, application: Application) -> None:
        loop = asyncio.get_running_loop()
        self._worker_ready = loop.create_future()
        self._worker_task = loop.create_task(
            self._run_agent_worker(), name="mfp-telegram-agent"
        )
        await self._worker_ready
        LOGGER.info("Telegram bot started with %d agent tools", len(self.agent.tools))

    async def shutdown(self, application: Application) -> None:
        if self._worker_task is None:
            return
        if not self._worker_task.done():
            await self._requests.put(None)
        await self._worker_task
        self._worker_task = None

    async def _run_agent_worker(self) -> None:
        try:
            await self.agent.start()
        except BaseException as exc:
            if self._worker_ready and not self._worker_ready.done():
                self._worker_ready.set_exception(exc)
            return

        if self._worker_ready and not self._worker_ready.done():
            self._worker_ready.set_result(None)
        try:
            while request := await self._requests.get():
                try:
                    if isinstance(request.content, bytes):
                        response = await self.agent.ask_audio(
                            request.content,
                            request.history,
                            session_id=request.session_id,
                        )
                    else:
                        response = await self.agent.ask(
                            request.content,
                            request.history,
                            session_id=request.session_id,
                        )
                except BaseException as exc:
                    if not request.result.done():
                        request.result.set_exception(exc)
                else:
                    if not request.result.done():
                        request.result.set_result(response)
        finally:
            await self.agent.close()

    async def ask_agent(
        self,
        text: str,
        history: list[BaseMessage] | None,
        session_id: str,
    ) -> tuple[str, list[BaseMessage]]:
        if self._worker_task is None or self._worker_task.done():
            raise RuntimeError("Telegram agent worker is not running")
        result = asyncio.get_running_loop().create_future()
        await self._requests.put(
            _AgentRequest(
                content=text,
                history=history,
                session_id=session_id,
                result=result,
            )
        )
        return await result

    async def ask_agent_audio(
        self,
        wav_audio: bytes,
        history: list[BaseMessage] | None,
        session_id: str,
    ) -> tuple[str, list[BaseMessage]]:
        if self._worker_task is None or self._worker_task.done():
            raise RuntimeError("Telegram agent worker is not running")
        result = asyncio.get_running_loop().create_future()
        await self._requests.put(
            _AgentRequest(
                content=wav_audio,
                history=history,
                session_id=session_id,
                result=result,
            )
        )
        return await result

    def _is_allowed(self, update: Update) -> bool:
        user = update.effective_user
        return bool(user and user.id in self.allowed_user_ids)

    async def _reject_if_unauthorized(self, update: Update) -> bool:
        if self._is_allowed(update):
            return False
        if update.effective_message:
            await update.effective_message.reply_text("This bot is private.")
        return True

    @staticmethod
    def _session_id(update: Update) -> str:
        chat = update.effective_chat
        user = update.effective_user
        if chat is None or user is None:
            raise ValueError("Telegram update has no chat or user")
        return f"telegram:{chat.id}:{user.id}"

    async def start_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        message = update.effective_message
        user = update.effective_user
        if message is None or user is None:
            return
        if not self._is_allowed(update):
            await message.reply_text(
                "This bot is private and your account is not authorized. "
                f"Your Telegram user ID is {user.id}. Add this number to "
                "TELEGRAM_ALLOWED_USER_IDS and restart the bot."
            )
            return
        if self.agent.settings.accepts_audio:
            accepted = "in text, as a voice message, or as an audio file"
        else:
            accepted = "in text (the configured model does not accept audio)"
        await message.reply_text(
            f"Send me a MyFitnessPal request {accepted}. I remember the most "
            "recent conversation turns for follow-up messages. Use /reset to "
            "clear that context."
        )

    async def reset_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if await self._reject_if_unauthorized(update):
            return
        session_id = self._session_id(update)
        async with self._session_locks[session_id]:
            self.histories.pop(session_id, None)
        await update.effective_message.reply_text("Chat context cleared.")

    async def handle_text(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if await self._reject_if_unauthorized(update):
            return
        message = update.effective_message
        chat = update.effective_chat
        if message is None or chat is None or not message.text:
            return

        session_id = self._session_id(update)
        async with self._session_locks[session_id]:
            try:
                await context.bot.send_chat_action(
                    chat_id=chat.id, action=ChatAction.TYPING
                )
                answer, updated = await self.ask_agent(
                    message.text,
                    self.histories.get(session_id),
                    session_id,
                )
                self.histories[session_id] = updated
            except Exception:
                LOGGER.exception("Telegram agent request failed for %s", session_id)
                await message.reply_text(
                    "I couldn't process that request. Check the bot logs and try again."
                )
                return

        await send_agent_response(message, answer)

    async def handle_audio(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if await self._reject_if_unauthorized(update):
            return
        message = update.effective_message
        chat = update.effective_chat
        if message is None or chat is None:
            return
        media = message.audio or message.voice
        if media is None:
            return
        if not self.agent.settings.accepts_audio:
            await message.reply_text(
                "This bot is configured for a text-only model, so I can't listen "
                "to voice messages. Send your request as text, or point it at a "
                "model that accepts audio (llm.multimodality in config.json)."
            )
            return

        session_id = self._session_id(update)
        async with self._session_locks[session_id]:
            try:
                await context.bot.send_chat_action(
                    chat_id=chat.id, action=ChatAction.TYPING
                )
                with TemporaryDirectory(prefix="mfp-audio-") as temporary_dir:
                    source = Path(temporary_dir) / "telegram-audio"
                    wav = Path(temporary_dir) / "model-input.wav"
                    telegram_file = await context.bot.get_file(media.file_id)
                    await telegram_file.download_to_drive(custom_path=source)
                    await convert_to_model_wav(source, wav)
                    wav_audio = wav.read_bytes()

                answer, updated = await self.ask_agent_audio(
                    wav_audio,
                    self.histories.get(session_id),
                    session_id,
                )
                self.histories[session_id] = updated
            except Exception:
                LOGGER.exception("Telegram audio request failed for %s", session_id)
                await message.reply_text(
                    "I couldn't process that audio message. Check that ffmpeg is "
                    "installed and that the configured model really accepts audio "
                    "input, then try again."
                )
                return

        await send_agent_response(message, answer)


def build_application(token: str) -> Application:
    allowed_user_ids = parse_allowed_user_ids(
        os.getenv("TELEGRAM_ALLOWED_USER_IDS")
    )
    service = TelegramAgentBot(allowed_user_ids=allowed_user_ids)
    application = (
        ApplicationBuilder()
        .token(token)
        .post_init(service.startup)
        .post_shutdown(service.shutdown)
        .build()
    )
    application.bot_data["telegram_agent_service"] = service
    application.add_handler(CommandHandler("start", service.start_command))
    application.add_handler(CommandHandler("reset", service.reset_command))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, service.handle_text)
    )
    application.add_handler(
        MessageHandler(filters.AUDIO | filters.VOICE, service.handle_audio)
    )
    return application


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mfp-telegram",
        description="Run the MyFitnessPal Telegram bot.",
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=SUPPORTED_MODES,
        default=None,
        help=(
            "Where to reach the model for this run: 'local' for an OpenAI-compatible "
            "server on this machine, 'remote' for a hosted OpenAI-compatible API. "
            "Overrides llm.mode in config.json; omit it to use what that file says."
        ),
    )
    return parser.parse_args(argv)


def run_forever_with_restart(token: str) -> None:
    """Run the bot, automatically relaunching it if it crashes.

    Application.run_polling() only returns without raising on a clean shutdown
    (SIGINT/SIGTERM); any exception escaping it means the bot crashed
    unexpectedly. On a crash we rebuild a fresh Application and keep polling,
    backing off exponentially between attempts (capped at MAX_RESTART_DELAY).
    """
    delay = DEFAULT_RESTART_DELAY
    attempt = 0
    while True:
        attempt += 1
        started = time.monotonic()
        try:
            build_application(token).run_polling(
                allowed_updates=Update.ALL_TYPES
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            uptime = time.monotonic() - started
            if uptime >= RESTART_HEALTHY_UPTIME:
                delay = DEFAULT_RESTART_DELAY
            LOGGER.exception(
                "Telegram bot crashed after %.1fs (attempt %d); restarting in %.0fs",
                uptime,
                attempt,
                delay,
            )
            time.sleep(delay)
            delay = min(delay * 2, MAX_RESTART_DELAY)
        else:
            LOGGER.info("Telegram bot stopped cleanly; not restarting")
            return


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set in .env")
    # Install the configuration, with the optional mode argument applied, before
    # anything reads it — every restart below then shares the same one.
    set_config(load_config(mode=_parse_args(sys.argv[1:]).mode))
    configure_logging()
    run_forever_with_restart(token)


if __name__ == "__main__":
    main()
