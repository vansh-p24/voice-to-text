import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
from engines import (
    BLANK_ID,
    INDIC_LANGUAGES,
    compute_log_mel_features,
    ctc_greedy_decode,
    resolve_engine,
)

client = TestClient(app_module.app)
KEY = {"X-API-Key": "dev-key"}


def test_resolve_engine_matrix():
    assert resolve_engine("auto", task="transcribe", language="hi", indic_enabled=False) == "whisper"
    assert resolve_engine("auto", task="transcribe", language="hi", indic_enabled=True) == "indic"
    assert resolve_engine("auto", task="transcribe", language="gu", indic_enabled=True) == "indic"
    assert resolve_engine("auto", task="transcribe", language="en", indic_enabled=True) == "whisper"
    assert resolve_engine("auto", task="translate", language="hi", indic_enabled=True) == "whisper"
    assert (
        resolve_engine("auto", task="transcribe", language="", indic_enabled=True, detected_language="gu")
        == "indic"
    )
    assert (
        resolve_engine("auto", task="transcribe", language="", indic_enabled=True, detected_language="en")
        == "whisper"
    )
    assert resolve_engine("whisper", task="transcribe", language="hi", indic_enabled=True) == "whisper"
    assert resolve_engine("indic", task="transcribe", language="hi", indic_enabled=True) == "indic"

    with pytest.raises(PermissionError):
        resolve_engine("indic", task="transcribe", language="hi", indic_enabled=False)
    with pytest.raises(ValueError):
        resolve_engine("indic", task="translate", language="hi", indic_enabled=True)
    with pytest.raises(ValueError):
        resolve_engine("indic", task="transcribe", language="en", indic_enabled=True)
    with pytest.raises(ValueError):
        resolve_engine("bogus", task="transcribe", language="hi", indic_enabled=True)


def test_log_mel_features_shape_and_normalization():
    rng = np.random.default_rng(0)
    wav = rng.normal(0.0, 0.1, size=16000).astype(np.float32)
    window = np.hanning(512).astype(np.float32)
    mel_fb = np.abs(rng.normal(0.0, 0.1, size=(257, 80))).astype(np.float32) + 0.01

    feats, lengths = compute_log_mel_features(
        wav,
        hop_length=160,
        preemph=0.97,
        window=window,
        mel_fb=mel_fb,
        log_guard=2.0 ** -24,
        std_eps=1e-5,
    )
    assert feats.dtype == np.float32
    assert feats.shape[0] == 1
    assert feats.shape[1] == 80
    assert lengths.shape == (1,)
    assert lengths[0] == 101
    assert np.allclose(feats[0, :, : int(lengths[0])].mean(axis=1), 0.0, atol=1e-4)

    with pytest.raises(ValueError):
        compute_log_mel_features(
            np.array([], dtype=np.float32),
            hop_length=160,
            preemph=0.97,
            window=window,
            mel_fb=mel_fb,
            log_guard=2.0 ** -24,
            std_eps=1e-5,
        )


def test_ctc_greedy_decode_collapses_and_segments():
    # Tokens: 0='<unk>', 1='▁नम', 2='स्ते', 3='▁दोस्त', 256=blank
    vocab = ["<unk>", "▁नम", "स्ते", "▁दोस्त"] + [""] * (BLANK_ID - 3)
    mask = np.zeros(300, dtype=bool)
    mask[: len(vocab)] = True

    logits = np.full((1, 8, 300), -10.0, dtype=np.float32)
    # Path: [blank, 1, 1, 2, blank, 3, 3, blank]
    path = [BLANK_ID, 1, 1, 2, BLANK_ID, 3, 3, BLANK_ID]
    for t, tok in enumerate(path):
        logits[0, t, tok] = 10.0

    text, segments = ctc_greedy_decode(logits, vocab, mask, encoded_length=8, frame_duration_sec=0.08)
    assert text == "नमस्ते दोस्त"
    assert len(segments) == 1
    assert segments[0]["text"] == "नमस्ते दोस्त"
    assert segments[0]["start"] == pytest.approx(0.08)
    assert segments[0]["end"] == pytest.approx(0.56)

    # All blanks -> empty
    blank_logits = np.full((1, 4, 300), -10.0, dtype=np.float32)
    blank_logits[0, :, BLANK_ID] = 10.0
    assert ctc_greedy_decode(blank_logits, vocab, mask, encoded_length=4) == ("", [])


def test_indic_routing_endpoints(monkeypatch):
    # Disabled by default -> 503 when forced
    monkeypatch.setattr(app_module, "INDIC_ENABLED", False)
    assert (
        client.post(
            "/v1/transcribe",
            headers=KEY,
            files={"file": ("a.wav", b"audio")},
            data={"engine": "indic", "language": "hi"},
        ).status_code
        == 503
    )
    assert (
        client.post(
            "/v1/transcribe",
            headers=KEY,
            files={"file": ("a.wav", b"audio")},
            data={"engine": "invalid"},
        ).status_code
        == 400
    )

    # Enable indic and stub decoder + engines
    monkeypatch.setattr(app_module, "INDIC_ENABLED", True)
    monkeypatch.setattr("app.decode_audio_16k_mono", lambda data: np.zeros(16000, dtype=np.float32))

    class FakeIndic:
        loaded = True

        def transcribe(self, wav, language):
            return {
                "text": "નમસ્તે",
                "language": language,
                "duration": 1.0,
                "segments": [{"start": 0.0, "end": 1.0, "text": "નમસ્તે"}],
                "engine": "indic",
            }

    whisper_calls = {"detect": 0, "transcribe": 0}

    class FakeWhisper:
        def detect_language(self, audio, **kwargs):
            whisper_calls["detect"] += 1
            return ("gu", 0.95, [("gu", 0.95)])

        def transcribe(self, audio, **kwargs):
            whisper_calls["transcribe"] += 1

            class Seg:
                start, end, text = 0.0, 1.0, "hello"

            class Info:
                language, duration = kwargs.get("language") or "en", 1.0

            return iter([Seg()]), Info()

    monkeypatch.setattr(app_module, "indic_engine", FakeIndic())
    monkeypatch.setattr("app.get_model", lambda: FakeWhisper())

    # Validation errors on forced indic
    assert (
        client.post(
            "/v1/transcribe",
            headers=KEY,
            files={"file": ("a.wav", b"audio")},
            data={"engine": "indic", "language": "hi", "task": "translate"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/transcribe",
            headers=KEY,
            files={"file": ("a.wav", b"audio")},
            data={"engine": "indic", "language": "en"},
        ).status_code
        == 400
    )

    # Explicit hi -> IndicConformer directly (no Whisper call!)
    r_hi = client.post(
        "/v1/transcribe",
        headers=KEY,
        files={"file": ("a.wav", b"audio")},
        data={"language": "hi"},
    )
    assert r_hi.status_code == 200
    assert r_hi.json()["engine"] == "indic"
    assert r_hi.json()["language"] == "hi"
    assert whisper_calls["detect"] == 0
    assert whisper_calls["transcribe"] == 0

    # Auto-detect detects 'gu' -> routes to IndicConformer
    r_auto = client.post(
        "/v1/transcribe",
        headers=KEY,
        files={"file": ("a.wav", b"audio")},
    )
    assert r_auto.status_code == 200
    assert r_auto.json()["engine"] == "indic"
    assert r_auto.json()["language"] == "gu"
    assert r_auto.json()["text"] == "નમસ્તે"
    assert whisper_calls["detect"] == 1
    assert whisper_calls["transcribe"] == 0

    # OpenAI-compatible endpoint supports engine & verbose_json
    r_oai = client.post(
        "/v1/audio/transcriptions",
        headers={"Authorization": "Bearer dev-key"},
        files={"file": ("a.wav", b"audio")},
        data={"language": "gu", "response_format": "verbose_json"},
    )
    assert r_oai.status_code == 200
    assert r_oai.json()["text"] == "નમસ્તે"
    assert r_oai.json()["language"] == "gu"
    assert "hi" in INDIC_LANGUAGES and "gu" in INDIC_LANGUAGES

    # Explicit whisper bypasses IndicConformer
    r_wh = client.post(
        "/v1/transcribe",
        headers=KEY,
        files={"file": ("a.wav", b"audio")},
        data={"language": "hi", "engine": "whisper"},
    )
    assert r_wh.status_code == 200
    assert r_wh.json()["engine"] == "whisper"
    assert whisper_calls["transcribe"] == 1
