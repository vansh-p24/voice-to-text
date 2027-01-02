"""Voice-to-text API built on Whisper (through faster-whisper)."""
import io
import logging
import os
import secrets
import threading
import time
from pathlib import Path

# pyrefly: ignore[missing-import]
import av
# pyrefly: ignore[missing-import]
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
# pyrefly: ignore[missing-import]
from fastapi.middleware.cors import CORSMiddleware
# pyrefly: ignore[missing-import]
from fastapi.responses import FileResponse, PlainTextResponse
# pyrefly: ignore[missing-import]
from fastapi.staticfiles import StaticFiles
# pyrefly: ignore[missing-import]
from faster_whisper import WhisperModel
# pyrefly: ignore[missing-import]
from faster_whisper.tokenizer import _LANGUAGE_CODES
# pyrefly: ignore[missing-import]
from pydantic import BaseModel, Field

from engines import (
    INDIC_LANGUAGES,
    SAMPLE_RATE,
    SUPPORTED_ENGINES,
    IndicConformerEngine,
    decode_audio_16k_mono,
    resolve_engine,
)
from keys import KeyStore, SlidingWindowRateLimiter, check_allowlists
from portal import SESSION_COOKIE_NAME, SESSION_TTL_DAYS, UserRecord, UserStore

# Settings come from environment variables
ENV = os.getenv("ENV", "development").strip().lower()
IS_PROD = ENV == "production"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("stt_api")

MODEL_NAME = os.getenv("WHISPER_MODEL", "small")  # tiny, base, small, medium, large-v3
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")       # cpu or cuda
COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")    # int8 on CPU, float16 on GPU
INDIC_ENABLED = os.getenv("INDIC_ENABLED", "false").strip().lower() in ("1", "true", "yes")
INDIC_REPO_ID = os.getenv("INDIC_REPO_ID", "yashwork-byte/indic-conformer-600m-int8-onnx").strip()
INDIC_FRAME_DURATION_SEC = float(os.getenv("INDIC_FRAME_DURATION_SEC", "0.08"))
INDIC_DETECT_THRESHOLD = float(os.getenv("INDIC_DETECT_THRESHOLD", "0.5"))
API_KEY = os.getenv("STT_API_KEY", "" if IS_PROD else "dev-key")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "" if IS_PROD else "dev-admin-key")
KEYS_DB_PATH = os.getenv("KEYS_DB_PATH", str(Path(__file__).parent / "data" / "keys.db"))
DEFAULT_RATE_LIMIT_RPM = max(0, int(os.getenv("DEFAULT_RATE_LIMIT_RPM", "60")))
TRUST_PROXY_HEADERS = os.getenv("TRUST_PROXY_HEADERS", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)
ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
MAX_BYTES = int(os.getenv("MAX_MB", "10")) * 1024 * 1024
MAX_SECONDS = float(os.getenv("MAX_SECONDS", "120"))
MAX_CONCURRENT = max(1, int(os.getenv("MAX_CONCURRENT", "2")))
CONCURRENCY_TIMEOUT = float(os.getenv("CONCURRENCY_TIMEOUT", "5"))
SERVE_STATIC = os.getenv("SERVE_STATIC", "false" if IS_PROD else "true").strip().lower() in (
    "1",
    "true",
    "yes",
)
ENABLE_PORTAL = os.getenv("ENABLE_PORTAL", "true").strip().lower() in ("1", "true", "yes")
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true" if IS_PROD else "false").strip().lower() in (
    "1",
    "true",
    "yes",
)
MAX_KEYS_PER_USER = max(1, int(os.getenv("MAX_KEYS_PER_USER", "5")))
SELF_SERVICE_MAX_RPM = max(1, int(os.getenv("SELF_SERVICE_MAX_RPM", "30")))
AUTH_RATE_LIMIT_RPM = max(1, int(os.getenv("AUTH_RATE_LIMIT_RPM", "20")))

SUPPORTED_LANGUAGES = frozenset(_LANGUAGE_CODES)

if IS_PROD:
    if not ADMIN_API_KEY or ADMIN_API_KEY == "dev-admin-key":
        raise RuntimeError(
            "ADMIN_API_KEY must be set to a strong non-default value when ENV=production"
        )
    if API_KEY == "dev-key":
        raise RuntimeError("STT_API_KEY must not be 'dev-key' when ENV=production")
else:
    if API_KEY == "dev-key":
        logger.warning(
            "Using default development STT_API_KEY='dev-key'. Set STT_API_KEY or disable it before exposing publicly."
        )
    if ADMIN_API_KEY == "dev-admin-key":
        logger.warning(
            "Using default development ADMIN_API_KEY='dev-admin-key'. Set ADMIN_API_KEY before exposing publicly."
        )

key_store = KeyStore(KEYS_DB_PATH)
user_store = UserStore(KEYS_DB_PATH)
rate_limiter = SlidingWindowRateLimiter()
indic_engine = IndicConformerEngine(INDIC_REPO_ID, frame_duration_sec=INDIC_FRAME_DURATION_SEC)

app = FastAPI(title="Voice to Text API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,  # other websites allowed to call this API
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

_model = None
_model_lock = threading.Lock()
_transcribe_sem = threading.Semaphore(MAX_CONCURRENT)


class CreateKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    rate_limit_rpm: int = Field(60, ge=0)
    allowed_origins: list[str] = Field(default_factory=list)
    allowed_ips: list[str] = Field(default_factory=list)


class UpdateKeyRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    rate_limit_rpm: int | None = Field(default=None, ge=0)
    allowed_origins: list[str] | None = None
    allowed_ips: list[str] | None = None


class AuthRequest(BaseModel):
    email: str = Field(..., min_length=1, max_length=254)
    password: str = Field(..., min_length=1, max_length=256)


class SelfServiceCreateKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    rate_limit_rpm: int = Field(30, ge=1)
    allowed_origins: list[str] = Field(default_factory=list)
    allowed_ips: list[str] = Field(default_factory=list)


def _portal_limits() -> dict:
    return {"max_keys_per_user": MAX_KEYS_PER_USER, "max_rpm": SELF_SERVICE_MAX_RPM}


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=COOKIE_SECURE,
        max_age=SESSION_TTL_DAYS * 86400,
        path="/",
    )


def _require_portal_enabled() -> None:
    if not ENABLE_PORTAL:
        raise HTTPException(404, "Self-service portal is disabled")


def _rate_limit_auth(request: Request, action: str) -> None:
    ip = _get_client_ip(request) or "unknown"
    allowed, retry_after = rate_limiter.allow(f"auth:{action}:{ip}", AUTH_RATE_LIMIT_RPM)
    if not allowed:
        raise HTTPException(
            429,
            "Too many attempts, please retry shortly",
            headers={"Retry-After": str(retry_after)},
        )


def require_user(request: Request) -> UserRecord:
    _require_portal_enabled()
    user = user_store.get_user_by_session(request.cookies.get(SESSION_COOKIE_NAME))
    if user is None:
        raise HTTPException(401, "Not signed in")
    return user


def _extract_api_key(x_api_key: str, authorization: str) -> str:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def _get_client_ip(request: Request) -> str | None:
    if TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else None


def require_admin(
    x_api_key: str = Header(""),
    authorization: str = Header(""),
) -> None:
    presented = _extract_api_key(x_api_key, authorization)
    if (
        not ADMIN_API_KEY
        or not presented
        or not secrets.compare_digest(presented.encode("utf-8"), ADMIN_API_KEY.encode("utf-8"))
    ):
        raise HTTPException(401, "Invalid admin API key")


def get_model():
    """Load the model once on first use in a thread-safe way."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                start = time.monotonic()
                logger.info(
                    "Loading Whisper model=%s device=%s compute=%s",
                    MODEL_NAME,
                    DEVICE,
                    COMPUTE,
                )
                _model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE)
                logger.info("Loaded Whisper model=%s in %.2fs", MODEL_NAME, time.monotonic() - start)
    return _model


def _probe_duration_seconds(data: bytes) -> float | None:
    """Return container duration in seconds if available without decoding the whole stream."""
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            if container.duration is not None and container.duration > 0:
                return float(container.duration / av.time_base)
    except Exception:
        return None
    return None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "loaded": _model is not None,
        "indic_enabled": INDIC_ENABLED,
        "indic_loaded": indic_engine.loaded,
    }


@app.get("/ready")
def ready():
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    return {"status": "ready", "model": MODEL_NAME}


@app.get("/voice.js", include_in_schema=False)
def voice_widget():
    """Always serve the embeddable widget, even when SERVE_STATIC=false in production."""
    return FileResponse(
        Path(__file__).parent / "static" / "voice.js",
        media_type="application/javascript; charset=utf-8",
        headers={"Cache-Control": "public, max-age=300"},
    )


@app.get("/dashboard", include_in_schema=False)
def dashboard_page():
    _require_portal_enabled()
    return FileResponse(Path(__file__).parent / "static" / "dashboard.html")


@app.post("/v1/auth/register", status_code=201)
def auth_register(payload: AuthRequest, request: Request, response: Response):
    _require_portal_enabled()
    _rate_limit_auth(request, "register")
    try:
        user = user_store.register(payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except FileExistsError as exc:
        raise HTTPException(409, str(exc))
    token = user_store.create_session(user.id)
    _set_session_cookie(response, token)
    logger.info("Registered portal user id=%s", user.id)
    return {"user": user.to_dict(), "limits": _portal_limits()}


@app.post("/v1/auth/login")
def auth_login(payload: AuthRequest, request: Request, response: Response):
    _require_portal_enabled()
    _rate_limit_auth(request, "login")
    user = user_store.authenticate(payload.email, payload.password)
    if user is None:
        raise HTTPException(401, "Invalid email or password")
    token = user_store.create_session(user.id)
    _set_session_cookie(response, token)
    logger.info("Portal user logged in id=%s", user.id)
    return {"user": user.to_dict(), "limits": _portal_limits()}


@app.post("/v1/auth/logout")
def auth_logout(request: Request, response: Response):
    _require_portal_enabled()
    user_store.delete_session(request.cookies.get(SESSION_COOKIE_NAME))
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "ok"}


@app.get("/v1/auth/me")
def auth_me(user: UserRecord = Depends(require_user)):
    return {"user": user.to_dict(), "limits": _portal_limits()}


@app.get("/v1/me/keys")
def me_list_keys(user: UserRecord = Depends(require_user)):
    records = key_store.list_keys(include_revoked=True, user_id=user.id)
    return {"keys": [rec.to_dict() for rec in records], "limits": _portal_limits()}


@app.post("/v1/me/keys", status_code=201)
def me_create_key(payload: SelfServiceCreateKeyRequest, user: UserRecord = Depends(require_user)):
    if key_store.count_active_keys(user.id) >= MAX_KEYS_PER_USER:
        raise HTTPException(
            400,
            f"Maximum of {MAX_KEYS_PER_USER} active API keys reached. Revoke an existing key first.",
        )
    if payload.rate_limit_rpm > SELF_SERVICE_MAX_RPM:
        raise HTTPException(400, f"rate_limit_rpm cannot exceed {SELF_SERVICE_MAX_RPM}")
    try:
        raw_key, record = key_store.create_key(
            payload.name,
            user_id=user.id,
            rate_limit_rpm=payload.rate_limit_rpm,
            allowed_origins=payload.allowed_origins,
            allowed_ips=payload.allowed_ips,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    logger.info("Portal user id=%s created key id=%s prefix=%s", user.id, record.id, record.key_prefix)
    return {"key": raw_key, **record.to_dict()}


@app.delete("/v1/me/keys/{key_id}")
def me_revoke_key(key_id: int, user: UserRecord = Depends(require_user)):
    record = key_store.revoke_key(key_id, user_id=user.id)
    if record is None:
        raise HTTPException(404, "API key not found")
    logger.info("Portal user id=%s revoked key id=%s prefix=%s", user.id, record.id, record.key_prefix)
    return record.to_dict()


@app.post("/v1/admin/keys", status_code=201, dependencies=[Depends(require_admin)])
def admin_create_key(payload: CreateKeyRequest):
    try:
        raw_key, record = key_store.create_key(
            payload.name,
            rate_limit_rpm=payload.rate_limit_rpm,
            allowed_origins=payload.allowed_origins,
            allowed_ips=payload.allowed_ips,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    logger.info("Created API key id=%s prefix=%s rpm=%d", record.id, record.key_prefix, record.rate_limit_rpm)
    return {"key": raw_key, **record.to_dict()}


@app.get("/v1/admin/keys", dependencies=[Depends(require_admin)])
def admin_list_keys(include_revoked: bool = Query(True)):
    return {"keys": [rec.to_dict() for rec in key_store.list_keys(include_revoked=include_revoked)]}


@app.get("/v1/admin/keys/{key_id}", dependencies=[Depends(require_admin)])
def admin_get_key(key_id: int):
    record = key_store.get_key(key_id)
    if record is None:
        raise HTTPException(404, "API key not found")
    return record.to_dict()


@app.patch("/v1/admin/keys/{key_id}", dependencies=[Depends(require_admin)])
def admin_update_key(key_id: int, payload: UpdateKeyRequest):
    try:
        record = key_store.update_key(
            key_id,
            name=payload.name,
            rate_limit_rpm=payload.rate_limit_rpm,
            allowed_origins=payload.allowed_origins,
            allowed_ips=payload.allowed_ips,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if record is None:
        raise HTTPException(404, "API key not found")
    logger.info("Updated API key id=%s prefix=%s", record.id, record.key_prefix)
    return record.to_dict()


@app.delete("/v1/admin/keys/{key_id}", dependencies=[Depends(require_admin)])
def admin_revoke_key(key_id: int):
    record = key_store.revoke_key(key_id)
    if record is None:
        raise HTTPException(404, "API key not found")
    logger.info("Revoked API key id=%s prefix=%s", record.id, record.key_prefix)
    return record.to_dict()


SUPPORTED_RESPONSE_FORMATS = frozenset({"json", "text", "verbose_json", "srt", "vtt"})


def _format_timestamp(seconds: float, sep: str) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def _to_srt(segments: list[dict]) -> str:
    blocks = [
        f"{idx}\n{_format_timestamp(seg['start'], ',')} --> {_format_timestamp(seg['end'], ',')}\n{seg['text']}"
        for idx, seg in enumerate(segments, start=1)
    ]
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _to_vtt(segments: list[dict]) -> str:
    blocks = [
        f"{_format_timestamp(seg['start'], '.')} --> {_format_timestamp(seg['end'], '.')}\n{seg['text']}"
        for seg in segments
    ]
    body = "\n\n".join(blocks)
    return f"WEBVTT\n\n{body}\n" if body else "WEBVTT\n"


def _run_transcription(
    *,
    request: Request,
    file: UploadFile,
    language: str,
    task: str,
    x_api_key: str,
    authorization: str,
    engine: str = "auto",
    initial_prompt: str | None = None,
    temperature: float | None = None,
) -> dict:
    presented = _extract_api_key(x_api_key, authorization)
    if not presented:
        raise HTTPException(401, "Invalid API key")

    record = key_store.verify_key(presented)
    if record is not None:
        allow_err = check_allowlists(
            record,
            origin=request.headers.get("origin"),
            client_ip=_get_client_ip(request),
        )
        if allow_err is not None:
            logger.warning("Blocked API key id=%s prefix=%s: %s", record.id, record.key_prefix, allow_err)
            raise HTTPException(403, allow_err)
        bucket_key = f"key:{record.id}"
        limit_rpm = record.rate_limit_rpm
        key_label = f"id={record.id}"
    elif API_KEY and secrets.compare_digest(presented.encode("utf-8"), API_KEY.encode("utf-8")):
        bucket_key = "env:default"
        limit_rpm = DEFAULT_RATE_LIMIT_RPM
        key_label = "env"
    else:
        raise HTTPException(401, "Invalid API key")

    allowed, retry_after = rate_limiter.allow(bucket_key, limit_rpm)
    if not allowed:
        logger.warning("Rate limited key=%s limit_rpm=%d", key_label, limit_rpm)
        raise HTTPException(
            429,
            "Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )

    task = task.strip().lower()
    if task not in ("transcribe", "translate"):
        raise HTTPException(400, "task must be transcribe or translate")

    language = language.strip().lower()
    if language and language not in SUPPORTED_LANGUAGES:
        raise HTTPException(400, f"Unsupported language code: {language}")

    engine = engine.strip().lower()
    if engine not in SUPPORTED_ENGINES:
        raise HTTPException(400, "engine must be auto, whisper, or indic")

    try:
        prelim_engine = resolve_engine(
            engine,
            task=task,
            language=language,
            indic_enabled=INDIC_ENABLED,
        )
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    if temperature is not None and not (0.0 <= temperature <= 1.0):
        raise HTTPException(400, "temperature must be between 0.0 and 1.0")

    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File too large (max {MAX_BYTES // (1024 * 1024)} MB)")

    probed_duration = _probe_duration_seconds(data)
    if probed_duration is not None and probed_duration > MAX_SECONDS:
        raise HTTPException(413, f"Audio too long (max {int(MAX_SECONDS)}s)")

    if not _transcribe_sem.acquire(timeout=CONCURRENCY_TIMEOUT):
        logger.warning("Rejected request: transcription concurrency limit (%d) reached", MAX_CONCURRENT)
        raise HTTPException(
            503,
            "Server busy, please retry shortly",
            headers={"Retry-After": "5"},
        )

    req_start = time.monotonic()
    try:
        chosen_engine = prelim_engine
        decoded_wav = None
        detected_lang: str | None = None

        need_decode_for_indic = chosen_engine == "indic"
        need_auto_detect = (
            engine == "auto" and INDIC_ENABLED and task == "transcribe" and not language
        )
        need_forced_indic_detect = engine == "indic" and not language

        if need_decode_for_indic or need_auto_detect or need_forced_indic_detect:
            try:
                decoded_wav = decode_audio_16k_mono(data)
            except Exception as exc:
                logger.exception("Audio decode failed key=%s bytes=%d", key_label, len(data))
                raise HTTPException(400, f"Could not decode audio: {type(exc).__name__}")
            if len(decoded_wav) == 0:
                raise HTTPException(400, "Empty audio")
            if (len(decoded_wav) / SAMPLE_RATE) > MAX_SECONDS:
                raise HTTPException(413, f"Audio too long (max {int(MAX_SECONDS)}s)")

        if need_auto_detect or need_forced_indic_detect:
            try:
                whisper_model = get_model()
            except Exception as exc:
                logger.exception("Failed to load Whisper model=%s", MODEL_NAME)
                raise HTTPException(503, f"Could not load the Whisper model: {type(exc).__name__}")
            try:
                det_lang, det_prob, _ = whisper_model.detect_language(
                    audio=decoded_wav,
                    vad_filter=True,
                )
            except Exception as exc:
                logger.exception("Language detection failed key=%s", key_label)
                raise HTTPException(400, f"Could not detect language: {type(exc).__name__}")

            if need_forced_indic_detect:
                if det_lang not in INDIC_LANGUAGES:
                    raise HTTPException(
                        400,
                        f"Detected language '{det_lang}' is not supported by IndicConformer",
                    )
                detected_lang = det_lang
                chosen_engine = "indic"
            else:
                detected_lang = det_lang if det_prob >= INDIC_DETECT_THRESHOLD else None
                chosen_engine = resolve_engine(
                    engine,
                    task=task,
                    language=language,
                    indic_enabled=INDIC_ENABLED,
                    detected_language=detected_lang,
                )
                if chosen_engine == "whisper" and not language:
                    language = det_lang

        if chosen_engine == "indic":
            target_lang = language or detected_lang or ""
            try:
                result = indic_engine.transcribe(decoded_wav, target_lang)
            except Exception as exc:
                logger.exception(
                    "IndicConformer transcription failed key=%s bytes=%d lang=%s",
                    key_label,
                    len(data),
                    target_lang,
                )
                raise HTTPException(400, f"Could not transcribe audio: {type(exc).__name__}")
            duration = result["duration"]
            out_lang = result["language"]
            parts = result["segments"]
            text = result["text"]
        else:
            try:
                model = get_model()
            except Exception as exc:
                logger.exception("Failed to load Whisper model=%s", MODEL_NAME)
                raise HTTPException(503, f"Could not load the Whisper model: {type(exc).__name__}")

            try:
                transcribe_kwargs: dict = {
                    "language": language or None,
                    "task": task,
                    "vad_filter": True,  # skip silence
                }
                if initial_prompt:
                    transcribe_kwargs["initial_prompt"] = initial_prompt
                if temperature is not None:
                    transcribe_kwargs["temperature"] = temperature

                audio_input = decoded_wav if decoded_wav is not None else io.BytesIO(data)
                segments, info = model.transcribe(audio_input, **transcribe_kwargs)
                if info.duration is not None and info.duration > MAX_SECONDS:
                    raise HTTPException(413, f"Audio too long (max {int(MAX_SECONDS)}s)")
                parts = [
                    {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
                    for s in segments
                ]
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception(
                    "Transcription failed key=%s bytes=%d task=%s lang=%s",
                    key_label,
                    len(data),
                    task,
                    language or "auto",
                )
                raise HTTPException(400, f"Could not transcribe audio: {type(exc).__name__}")
            duration = round(info.duration, 2)
            out_lang = info.language
            text = " ".join(p["text"] for p in parts)

        if record is not None and record.id is not None:
            try:
                key_store.record_usage(record.id, duration or 0.0)
            except Exception:
                logger.exception("Failed to record usage for key id=%s", record.id)

        elapsed = time.monotonic() - req_start
        logger.info(
            "Transcribed engine=%s key=%s bytes=%d duration=%.2fs lang=%s task=%s elapsed=%.2fs segments=%d",
            chosen_engine,
            key_label,
            len(data),
            duration,
            out_lang,
            task,
            elapsed,
            len(parts),
        )
        return {
            "text": text,
            "language": out_lang,
            "duration": duration,
            "segments": parts,
            "engine": chosen_engine,
        }
    finally:
        _transcribe_sem.release()


@app.post("/v1/transcribe")
def transcribe(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form(""),        # "" = auto detect, or "en", "hi", "gu"
    task: str = Form("transcribe"),  # "translate" gives English output
    engine: str = Form("auto"),      # auto, whisper, or indic
    x_api_key: str = Header(""),
    authorization: str = Header(""),
):
    return _run_transcription(
        request=request,
        file=file,
        language=language,
        task=task,
        engine=engine,
        x_api_key=x_api_key,
        authorization=authorization,
    )


@app.post("/v1/audio/transcriptions")
def openai_transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),         # accepted for OpenAI SDK compatibility
    language: str = Form(""),
    prompt: str = Form(""),
    response_format: str = Form("json"),      # json, text, verbose_json, srt, vtt
    temperature: float = Form(0.0),
    engine: str = Form("auto"),               # optional: auto, whisper, or indic
    x_api_key: str = Header(""),
    authorization: str = Header(""),
):
    _ = model  # Server uses configured WHISPER_MODEL
    fmt = response_format.strip().lower()
    if fmt not in SUPPORTED_RESPONSE_FORMATS:
        raise HTTPException(
            400,
            f"Unsupported response_format: {response_format}. Use one of: json, text, verbose_json, srt, vtt",
        )

    result = _run_transcription(
        request=request,
        file=file,
        language=language,
        task="transcribe",
        engine=engine,
        x_api_key=x_api_key,
        authorization=authorization,
        initial_prompt=prompt or None,
        temperature=temperature,
    )

    if fmt == "json":
        return {"text": result["text"]}
    if fmt == "text":
        return PlainTextResponse(result["text"])
    if fmt == "srt":
        return PlainTextResponse(_to_srt(result["segments"]), media_type="application/x-subrip; charset=utf-8")
    if fmt == "vtt":
        return PlainTextResponse(_to_vtt(result["segments"]), media_type="text/vtt; charset=utf-8")
    return {
        "task": "transcribe",
        "language": result["language"],
        "duration": result["duration"],
        "text": result["text"],
        "segments": [
            {"id": idx, **seg} for idx, seg in enumerate(result["segments"])
        ],
    }


# Serves the widget and demo page (disabled by default when ENV=production).
# Keep this last so API routes match first.
if SERVE_STATIC:
    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
