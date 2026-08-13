# MyFitnessPal Telegram Bot

Tell a Telegram bot what you ate — by text or by voice note — and it writes the
entries to your MyFitnessPal diary: the right foods, under the right meal, on
the right date. No food search, no forms, no manual data entry.

Behind the chat is a [LangChain](https://python.langchain.com) agent driving a
MyFitnessPal MCP server. It talks to any OpenAI-compatible `/v1` endpoint, so
the same code runs against a model on your own machine or a hosted API. Running
entirely locally is the default, and the project is developed against a local
Gemma 4 E4B.

**Example.** Send *"a 250 g greek yogurt, 2 kiwis and 35 g of wholegrain
rusks"*, and the reply comes back as:

```
*Added to Snacks* (2026-08-04)
🍶 *Yogurt greco 0%* — 250 g, 142.5 kcal, P 24.0 g, C 9.5 g, F 0.2 g
🥝 *Kiwi* — 2 count, 92.0 kcal, P 1.7 g, C 22.0 g, F 0.8 g
🍞 *Fette biscottate integrali* — 35 g, 140.0 kcal, P 4.3 g, C 26.7 g, F 2.4 g

*Snacks so far* — 374.5 kcal, P 30.0 g, C 58.2 g, F 3.4 g
*Today so far* — 1469.0 kcal, P 160.0 g, C 121.0 g, F 29.0 g
```

## How it works

```mermaid
flowchart LR
    T["Telegram<br/>text or voice"] --> F["ffmpeg<br/>(voice → WAV)"]
    F --> A["LangChain agent"]
    T --> A
    A --> M["MCP client<br/>(stdio)"]
    M --> S["myfitnesspal-mcp-python"]
    S --> P[("MyFitnessPal")]
```

A voice note is converted to WAV with `ffmpeg` and handed to the model as raw
audio; the transcription, not the audio, is what enters the conversation
history. From there text and voice follow the same path: the agent resolves
relative dates ("yesterday", "this morning") against a timezone-aware calendar
anchor, then logs each food through a single MCP tool call that searches, ranks
candidates, and writes the entry server side.

The confirmation is built entirely from the write call's own response — calories
and macros per entry, plus running totals for the meal and the day — so the bot
never re-reads the diary to tell you what it just did.

## Prerequisites

- A model behind an OpenAI-compatible `/v1` API — by default a local server at
  `http://127.0.0.1:8081/v1`, see [Configuration](#configuration). Voice
  messages are sent as raw audio, so they need an audio-capable multimodal
  model; without one, set `llm.multimodality` to `text_only`.
- `ffmpeg` on `PATH`, for Telegram audio conversion.
- The [myfitnesspal-mcp-python](https://github.com/gssci/myfitnesspal-mcp-python)
  server, with its Python environment set up at the path referenced in
  `mcp.json`. Leave its own `.env` without MyFitnessPal credentials: this
  project passes them in, and a second copy there would be a stale shadow with
  nothing to say which of the two was authenticating.

## Setup

```bash
uv sync
cp .env.example .env  # skip if .env already exists
```

Set `MFP_USERNAME` and `MFP_PASSWORD` in `.env`. Everything that is not a
secret is configured in `config.json` — see [Configuration](#configuration).

## Telegram interface

The primary way to use the bot. Create a bot with BotFather, add its token to
`.env`, and start the service:

```dotenv
TELEGRAM_BOT_TOKEN=replace-with-your-token
# Required for access (comma-separated numeric IDs):
TELEGRAM_ALLOWED_USER_IDS=123456789
```

```bash
uv run mfp-telegram         # the mode config.json sets (local by default)
uv run mfp-telegram remote  # override llm.mode for this run
```

Access is denied by default: send `/start` to retrieve your Telegram user ID,
add it to `TELEGRAM_ALLOWED_USER_IDS`, and restart the process. `/reset` clears
the conversation; otherwise a handful of recent turns are retained per chat, in
memory only, so a restart clears the history too. Requests are serialized per
process, long replies are split to fit Telegram's message limit, and an
unhandled crash restarts the service rather than ending it.

## Development interfaces

The browser and terminal interfaces remain available as development aids:

```bash
uv run mfp-chat  # browser chat at http://127.0.0.1:8000
uv run mfp-agent # terminal chat
```

## Configuration

Two files, with no overlap between them:

- **`config.json`** holds every setting, and is the only place any of them can
  come from. It is committed; anything it omits falls back to its default.
- **`.env`** holds only secrets: `MFP_USERNAME`, `MFP_PASSWORD`,
  `OPENAI_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_IDS`.

### `llm`

Switching between a local model and a hosted one is a matter of these values;
there is no code change and no provider-specific path.

| Key | Default | Meaning |
| --- | --- | --- |
| `mode` | `local` | `local` for a server on this machine, `remote` for a hosted API. Sets the defaults below and whether an API key is required. |
| `model` | `gemma-4-e4b` (local) | Model name as the server knows it. Required when remote. |
| `base_url` | `http://127.0.0.1:8081/v1` local, `https://api.openai.com/v1` remote | Must include `/v1`. |
| `multimodality` | `text_audio` | `text_audio` sends voice messages to the model as raw audio; `text_only` declines them. `text_image` and `audio_transcription` are reserved for future support and rejected for now. |
| `max_tokens` | `null` | Bound on each model response. |
| `temperature` | `0` | Sampling temperature. |

The API key is the one LLM value that is a secret, so it is the one that is not
here: it is read from `OPENAI_API_KEY` in `.env`, and is required only when
`mode` is `remote`.

### `agent` and `web`

| Key | Default | Meaning |
| --- | --- | --- |
| `agent.timezone` | `Europe/Rome` | Local calendar date used to resolve relative dates, recomputed before every model call so a long-running server stays correct across midnight. |
| `agent.history_turns` | `6` | Recent turns retained per chat. |
| `agent.recursion_limit` | `null` | Cap on the tool-call turns one request may take. |
| `agent.debug` / `agent.log_path` / `agent.log_prompts` | `false` / `logs/agent-debug.jsonl` / `false` | Local request trace. Prompts are only written when explicitly asked for. |
| `agent.log_level` | `INFO` | Process-wide log level. |
| `web.host` / `web.port` | `127.0.0.1` / `8000` | Where `mfp-chat` listens. |

The MCP server command, arguments, environment, and transport stay in
`mcp.json`, which is the standard MCP client format; its `${ENV_VAR}`
placeholders read the credentials from `.env`.

## Tests

```bash
uv run pytest
```

The suite covers configuration loading and its rejection of invalid input,
history compaction and trimming, timezone-aware date anchoring, MarkdownV2
escaping and message splitting, the audio path and its text-only refusal, trace
redaction of secrets and audio, and the agent's prompt contract.

## Built with

Python 3.10+, [LangChain](https://python.langchain.com) ·
[Model Context Protocol](https://modelcontextprotocol.io) ·
[python-telegram-bot](https://python-telegram-bot.org) · FastAPI · uv

The tools the agent calls are implemented by
[myfitnesspal-mcp-python](https://github.com/gssci/myfitnesspal-mcp-python), a
fork of AdamWalt's original repo.
