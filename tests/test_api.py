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
    assert client.get("/voice.js").status_code == 200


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
