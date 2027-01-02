# Voice to Text (Whisper)

## Run on Windows (PowerShell)
Needs Python 3.10 or newer.

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000. The first transcription downloads the model, so it is slow.

## API
- `GET /health` — liveness check (`status`, `model`, `loaded`)
- `GET /ready` — readiness check (`200` when model is loaded, `503` otherwise)
- `POST /v1/transcribe` (multipart form), auth via `X-API-Key: <key>` **or** `Authorization: Bearer <key>`
- `POST /v1/audio/transcriptions` — **OpenAI-compatible** transcription endpoint (same auth, limits, rate limiting, and usage tracking)

| Field | Value |
|---|---|
| file | audio file (webm, wav, mp3, m4a, ogg) |
| language | empty for auto, or a valid Whisper code such as `en`, `hi`, `gu` |
| task | `transcribe` (default) or `translate` (to English) (`/v1/transcribe` only) |

### OpenAI-compatible usage (`/v1/audio/transcriptions`)
Supports `file`, `model` (accepted for SDK compatibility; server uses `WHISPER_MODEL`), `language`, `prompt` (mapped to `initial_prompt`), `temperature` (`0.0`–`1.0`), and `response_format` (`json`, `text`, `verbose_json`, `srt`, `vtt`).

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="stt_live_YOUR_KEY")
with open("recording.mp3", "rb") as f:
    res = client.audio.transcriptions.create(model="whisper-1", file=f)
print(res.text)
```

### IndicConformer Hybrid Routing (Hindi, Gujarati & 20 Indic languages)
Enable the lightweight INT8 ONNX engine (`onnxruntime`, no PyTorch required) with:

```powershell
$env:INDIC_ENABLED="true"
```

Pass optional form field `engine` (`auto`, `whisper`, or `indic`):
- `auto` (default): routes explicit Indic languages (`hi`, `gu`, etc.) to IndicConformer; for auto-detect, uses Whisper's fast `detect_language` and hands Indic audio to IndicConformer; keeps `en`, other global languages, and `task=translate` on Whisper.
- `whisper`: always uses Whisper.
- `indic`: forces IndicConformer (`task=transcribe` only).

### Self-Service Developer Dashboard (`/dashboard`)
Users can sign up, sign in, generate their own `stt_live_...` API keys, inspect usage, and revoke keys at `http://127.0.0.1:8000/dashboard`.
- Passwords are hashed with `hashlib.scrypt` (random salt) and sessions are SHA-256 hashed in SQLite (`HttpOnly`, `SameSite=Lax` cookie, `Secure` in production).
- Keys are scoped per user, capped at `MAX_KEYS_PER_USER` active keys and `SELF_SERVICE_MAX_RPM`.

### Admin API Key Endpoints
Authenticate with `ADMIN_API_KEY` (via `X-API-Key` or `Authorization: Bearer`):
- `POST /v1/admin/keys` — create a key (`name`, `rate_limit_rpm`, `allowed_origins`, `allowed_ips`); returns raw `key` **once**
- `GET /v1/admin/keys?include_revoked=true` — list keys and usage stats
- `GET /v1/admin/keys/{id}` — get a single key and usage stats
- `PATCH /v1/admin/keys/{id}` — update name, rate limit, or allowlists
- `DELETE /v1/admin/keys/{id}` — revoke a key (keeps usage history)

### CLI Key Management
    .venv\Scripts\python manage_keys.py create "My App" --rpm 30 --origin https://myapp.com --ip 203.0.113.10
    .venv\Scripts\python manage_keys.py list
    .venv\Scripts\python manage_keys.py update 1 --rpm 120 --origins "https://myapp.com"
    .venv\Scripts\python manage_keys.py revoke 1

Interactive docs: http://127.0.0.1:8000/docs

## Settings (environment variables)
| Name | Default | Notes |
|---|---|---|
| ENV | development | Set `production` to enforce a strong `ADMIN_API_KEY`, disable default `dev-key`, and disable static demo hosting by default |
| ADMIN_API_KEY | dev-admin-key (dev only) | Required & non-default when `ENV=production` |
| STT_API_KEY | dev-key (dev only) | Optional legacy/single fallback key (empty in production) |
| KEYS_DB_PATH | data/keys.db | SQLite database path for API keys and usage stats |
| DEFAULT_RATE_LIMIT_RPM | 60 | Rate limit for fallback `STT_API_KEY` (`0` = unlimited) |
| TRUST_PROXY_HEADERS | false | Set `true` only behind a trusted reverse proxy to read `X-Forwarded-For` for IP allowlists |
| WHISPER_MODEL | small | `tiny`, `base`, `small`, `medium`, `large-v3` |
| WHISPER_DEVICE | cpu | `cpu` or `cuda` |
| WHISPER_COMPUTE | int8 | `int8` on CPU, `float16` on GPU |
| ALLOWED_ORIGINS | (none) | Global CORS origins, comma separated, e.g. `https://mysite.com` |
| MAX_MB | 10 | Max upload size checked in app (also enforce at reverse proxy) |
| MAX_SECONDS | 120 | Max audio duration in seconds |
| MAX_CONCURRENT | 2 | Max simultaneous transcriptions |
| CONCURRENCY_TIMEOUT | 5 | Seconds to wait for a free worker slot before returning `503` |
| SERVE_STATIC | true (dev) / false (prod) | Serves `static/` demo and `voice.js` |
| LOG_LEVEL | INFO | Python logging level |

PowerShell example: `$env:ADMIN_API_KEY="a-long-random-string"`

## Docker
Persist both the Whisper model cache and the SQLite keys database across restarts by mounting `/data`:

    docker build -t voice-to-text .
    docker run -p 8000:8000 `
      -e ENV=production `
      -e ADMIN_API_KEY="a-long-random-admin-string" `
      -v stt-data:/data `
      voice-to-text

Note: `requirements.txt` pins `av==18.1.1` because `faster-whisper==1.2.1` is incompatible with PyAV 19+.

## Add to another website (Embeddable Widget)
`GET /voice.js` is always served (even when `SERVE_STATIC=false` in production) and renders inside an isolated Shadow DOM so the host site's CSS won't break it.

1. Deploy this server behind HTTPS.
2. Proxy `/v1/transcribe` through your website's backend so no API key is exposed in HTML (for internal-only tools you can pass `data-key` + configure `ALLOWED_ORIGINS`).
3. Paste either mode:

```html
<!-- Inline styled pill right after #msg -->
<script src="https://YOUR-SERVER/voice.js"
  data-target="#msg"
  data-api="https://YOUR-SITE/api/transcribe"
  data-language="gu"
  data-engine="auto"></script>

<!-- Floating mic button (inserts into data-target or last focused field) -->
<script src="https://YOUR-SERVER/voice.js"
  data-mode="floating"
  data-position="bottom-right"
  data-api="https://YOUR-SITE/api/transcribe"></script>
```

Supported widget attributes: `data-target`, `data-api`, `data-key`, `data-language`, `data-engine` (`auto`/`whisper`/`indic`), `data-task` (`transcribe`/`translate`), `data-mode` (`inline`/`floating`), `data-position` (`bottom-right`/`bottom-left`), `data-theme` (`auto`/`light`/`dark`), `data-label`, `data-timeout-ms`, `data-max-seconds`.

## Before going public
- Run with `ENV=production` and a strong `STT_API_KEY`.
- A key in a web page is visible to visitors. Call `/v1/transcribe` from your website's backend (and omit `data-key` from `voice.js`).
- Enforce upload size (`client_max_body_size`) and rate limiting at your reverse proxy too: Starlette parses multipart uploads before the app checks size.

## Tests
    .venv\Scripts\python -m pip install pytest httpx
    .venv\Scripts\python -m pytest
