import threading

from fastapi.testclient import TestClient

import app as app_module
from app import MAX_BYTES, MAX_SECONDS, app

client = TestClient(app)
KEY = {"X-API-Key": "dev-key"}


def post(data, headers=KEY, **form):
    return client.post("/v1/transcribe", headers=headers, files={"file": ("a", data)}, data=form)


def _make_fake(segments=None, language="en", duration=1.5, capture=None):
    class Segment:
        start, end, text = 0.0, 1.5, " hello "

    class Info:
        def __init__(self):
            self.language = language
            self.duration = duration

    class Fake:
        def transcribe(self, audio, **kwargs):
            if capture is not None:
                capture.update(kwargs)
            items = [Segment()] if segments is None else segments
            return iter(items), Info()

    return Fake()


def test_health_ready_and_static(monkeypatch):
    monkeypatch.setattr(app_module, "_model", None)
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["loaded"] is False
    assert client.get("/ready").status_code == 503

    monkeypatch.setattr(app_module, "_model", object())
    assert client.get("/health").json()["loaded"] is True
    assert client.get("/ready").status_code == 200

    assert client.get("/").status_code == 200
    js = client.get("/voice.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]
    assert "max-age=300" in js.headers["cache-control"]
    assert "attachShadow" in js.text
    assert 'form.append("engine", engine)' in js.text
    assert 'form.append("task", task)' in js.text
    # Dedicated route exists directly on app even when SERVE_STATIC=false in production
    assert any(getattr(r, "path", None) == "/voice.js" for r in app.routes)


def test_rejects_bad_requests():
    assert post(b"x", headers={}).status_code == 401
    assert post(b"x", headers={"X-API-Key": "wrong-key"}).status_code == 401
    assert post(b"").status_code == 400
    assert post(b"x", task="sing").status_code == 400
    assert post(b"x", language="zz-invalid").status_code == 400
    assert post(b"0" * (MAX_BYTES + 1)).status_code == 413


def test_response_shape_and_option_forwarding(monkeypatch):
    """Checks our code without downloading Whisper."""
    seen = {}
    monkeypatch.setattr("app.get_model", lambda: _make_fake(language="hi", duration=2.25, capture=seen))
    res = post(b"audio", language="HI", task="translate")
    assert res.status_code == 200
    body = res.json()
    assert body["text"] == "hello"
    assert body["language"] == "hi"
    assert body["duration"] == 2.25
    assert seen["language"] == "hi"
    assert seen["task"] == "translate"
    assert seen["vad_filter"] is True


def test_empty_speech_returns_empty_text(monkeypatch):
    monkeypatch.setattr("app.get_model", lambda: _make_fake(segments=[]))
    res = post(b"audio")
    assert res.status_code == 200
    assert res.json()["text"] == ""
    assert res.json()["segments"] == []


def test_rejects_too_long_audio_from_probe(monkeypatch):
    monkeypatch.setattr("app._probe_duration_seconds", lambda data: MAX_SECONDS + 1)
    assert post(b"audio").status_code == 413


def test_rejects_too_long_audio_from_info_before_consuming_segments(monkeypatch):
    consumed = {"called": False}

    def bad_gen():
        consumed["called"] = True
        yield from ()

    monkeypatch.setattr("app.get_model", lambda: _make_fake(segments=bad_gen(), duration=MAX_SECONDS + 5))
    assert post(b"audio").status_code == 413
    assert consumed["called"] is False


def test_model_load_failure_returns_503(monkeypatch):
    def boom():
        raise RuntimeError("offline")

    monkeypatch.setattr("app.get_model", boom)
    res = post(b"audio")
    assert res.status_code == 503
    assert "RuntimeError" in res.json()["detail"]


def test_transcription_failure_returns_400(monkeypatch):
    class Broken:
        def transcribe(self, audio, **kwargs):
            raise ValueError("corrupt")

    monkeypatch.setattr("app.get_model", lambda: Broken())
    res = post(b"audio")
    assert res.status_code == 400
    assert "ValueError" in res.json()["detail"]


def test_concurrency_limit_returns_503(monkeypatch):
    monkeypatch.setattr(app_module, "_transcribe_sem", threading.Semaphore(0))
    monkeypatch.setattr(app_module, "CONCURRENCY_TIMEOUT", 0.05)
    res = post(b"audio")
    assert res.status_code == 503
    assert res.headers.get("retry-after") == "5"


def test_openai_transcriptions_formats_and_options(monkeypatch):
    class Segment:
        def __init__(self, start, end, text):
            self.start, self.end, self.text = start, end, text

    class Info:
        language, duration = "en", 61.25

    captured = {}

    class Fake:
        def transcribe(self, audio, **kwargs):
            captured.update(kwargs)
            return iter([Segment(0.0, 1.5, "Hello"), Segment(59.9999, 61.25, "world")]), Info()

    monkeypatch.setattr("app.get_model", lambda: Fake())
    headers = {"Authorization": "Bearer dev-key"}

    def call(**form):
        return client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": ("clip.wav", b"audio")},
            data=form,
        )

    # Default json format + option forwarding
    r_json = call(model="whisper-1", language="en", prompt="Acme", temperature="0.2")
    assert r_json.status_code == 200
    assert r_json.json() == {"text": "Hello world"}
    assert captured["language"] == "en"
    assert captured["task"] == "transcribe"
    assert captured["initial_prompt"] == "Acme"
    assert captured["temperature"] == 0.2

    # verbose_json
    r_verbose = call(response_format="verbose_json")
    assert r_verbose.status_code == 200
    vb = r_verbose.json()
    assert vb["task"] == "transcribe"
    assert vb["language"] == "en"
    assert vb["duration"] == 61.25
    assert vb["text"] == "Hello world"
    assert vb["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.5, "text": "Hello"},
        {"id": 1, "start": 60.0, "end": 61.25, "text": "world"},
    ]

    # text
    r_text = call(response_format="text")
    assert r_text.status_code == 200
    assert r_text.text == "Hello world"

    # srt
    r_srt = call(response_format="srt")
    assert r_srt.status_code == 200
    assert "1\n00:00:00,000 --> 00:00:01,500\nHello" in r_srt.text
    assert "2\n00:01:00,000 --> 00:01:01,250\nworld" in r_srt.text

    # vtt
    r_vtt = call(response_format="vtt")
    assert r_vtt.status_code == 200
    assert r_vtt.text.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.500\nHello" in r_vtt.text

    # Validation errors
    assert call(response_format="xml").status_code == 400
    assert call(temperature="1.5").status_code == 400
    assert client.post("/v1/audio/transcriptions", files={"file": ("a", b"x")}).status_code == 401
