# MyFitnessPal Telegram Bot

A LangChain agent, exposed via a Telegram bot, that logs food to MyFitnessPal
on your behalf. It works with any model behind an OpenAI-compatible API, local
or hosted. Running entirely on your own machine is the default; tested with a
local Gemma 4 E4B model.

**Example:** send the bot a text or voice message such as *"For dinner I had
200 g chicken breast, 70 g rice, and 250 g broccoli"* and it logs each item to
your MyFitnessPal diary under the right meal — no manual food search or
data entry required.

The tools the agent calls are implemented by
[myfitnesspal-mcp-python](https://github.com/gssci/myfitnesspal-mcp-python), a
fork of AdamWalt's original repo.

## Prerequisites

- A model behind an OpenAI-compatible `/v1` API — by default a local server at
  `http://127.0.0.1:8081/v1`, see [Configuration](#configuration). Voice
  messages are sent to it as raw audio, so they need an audio-capable
  multimodal model; without one, set `llm.multimodality` to `text_only`.
- `ffmpeg` on `PATH`, for Telegram audio conversion.
- The [myfitnesspal-mcp-python](https://github.com/gssci/myfitnesspal-mcp-python)
  project, with its Python environment set up at the path referenced in `mcp.json`.

## Setup

```bash
uv sync
cp .env.example .env  # skip if .env already exists
```

Set `MFP_USERNAME` and `MFP_PASSWORD` in `.env` — it holds nothing but secrets,
and everything else is configured in `config.json` (see
[Configuration](#configuration)). The checked-in `mcp.json` uses `${...}`
placeholders, so credentials never live in source control.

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

Access is denied by default. Send `/start` to retrieve your Telegram user ID,
add it to `TELEGRAM_ALLOWED_USER_IDS`, and restart the process. Both text and
voice messages are supported — audio is transcribed locally before being
passed to the agent. `/reset` clears the conversation; otherwise a handful of
recent turns are retained per chat, in memory only, so a restart also clears
history. On an unhandled crash, the process restarts automatically.

After logging food, the bot confirms with the calories and macros of each entry
it added — each line led by an emoji matching the food — plus the running totals
for that meal and for the day, all read from the write call's own response
rather than a second diary fetch. Replies are sent as MarkdownV2: the
model is asked for plain text with `*bold*`, and every reserved character is
escaped on the way out, so a punctuation-heavy food name cannot break a message.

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
  `OPENAI_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_IDS`. Nothing
  there configures behaviour.

An unknown or misspelled key in `config.json` is an error rather than a setting
that silently does nothing.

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

## Prompt cost

The prompt is re-read by the model on every turn of a request, so its size is
multiplied by the number of tool calls a request makes. Two things follow, and
both are deliberate in this codebase:

- **The static prefix must not change.** The system prompt sits ahead of the
  tool schemas and the whole conversation, so a single changed token in it
  invalidates the server's cache for everything after. The temporal anchor
  therefore carries a calendar date and no clock time: it used to carry a
  second-precision timestamp, which meant ~1,700 tokens of prefix were reused
  and ~23,000 reprocessed on every turn — 148k tokens of prompt processing for
  one three-food request, over 95% of its wall time.
- **Tool results must be small, and few.** Anything a tool returns is carried
  for the rest of the request. `mfp_log_food` exists for this reason: it runs
  the whole search-rank-add loop server side, so logging a food costs one model
  round trip and one small confirmation rather than four turns and a full
  candidate listing in context.
