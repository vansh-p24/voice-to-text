"""Speech-to-text engine helpers and AI4Bharat IndicConformer INT8 ONNX runner.

Uses pure NumPy + stdlib zipfile + onnxruntime + faster_whisper.audio.decode_audio (PyAV)
with zero PyTorch/transformers dependencies and no trust_remote_code execution.
"""
from __future__ import annotations

import io
import json
import logging
import struct
import threading
import time
import zipfile
from dataclasses import dataclass

import numpy as np
# pyrefly: ignore[missing-import]
from faster_whisper.audio import decode_audio

logger = logging.getLogger("stt_api.engines")

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
BLANK_ID = 256
SUPPORTED_ENGINES = frozenset({"auto", "whisper", "indic"})

INDIC_LANGUAGES = frozenset(
    {
        "as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai",
        "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
    }
)


def decode_audio_16k_mono(data: bytes) -> np.ndarray:
    """Decode any container supported by PyAV into float32 mono 16 kHz PCM."""
    return decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE).astype(np.float32, copy=False)


def _load_preprocessor_constants(ts_path: str) -> tuple[int, float, np.ndarray, np.ndarray, float, float]:
    """Extract raw NeMo AudioToMelSpectrogramPreprocessor constants from preprocessor.ts zip.

    Reads only raw numeric buffers; never executes TorchScript bytecode.
    """
    with zipfile.ZipFile(ts_path, "r") as zf:
        hop_length = struct.unpack("<q", zf.read("preprocessor/constants/0"))[0]
        preemph = struct.unpack("<d", zf.read("preprocessor/constants/2"))[0]
        window_raw = np.frombuffer(zf.read("preprocessor/constants/3"), dtype=np.float32).copy()
        mel_fb = np.frombuffer(zf.read("preprocessor/constants/4"), dtype=np.float32).reshape(
            N_FFT // 2 + 1, -1
        ).copy()
        log_guard = struct.unpack("<d", zf.read("preprocessor/constants/5"))[0]
        std_eps = struct.unpack("<d", zf.read("preprocessor/constants/6"))[0]

    # Center 400-sample Hann window inside 512-sample FFT frame (matches torch.stft)
    if window_raw.shape[0] < N_FFT:
        pad_total = N_FFT - window_raw.shape[0]
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        window = np.pad(window_raw, (pad_left, pad_right), mode="constant").astype(np.float32)
    else:
        window = window_raw[:N_FFT].astype(np.float32)
    return hop_length, float(preemph), window, mel_fb, float(log_guard), float(std_eps)


def compute_log_mel_features(
    wav: np.ndarray,
    *,
    hop_length: int,
    preemph: float,
    window: np.ndarray,
    mel_fb: np.ndarray,
    log_guard: float,
    std_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Match NeMo's AudioToMelSpectrogramPreprocessor forward pass in NumPy.

    Returns (features[1, n_mels, T], lengths[1]).
    """
    signal = np.asarray(wav, dtype=np.float32).reshape(-1)
    if signal.size == 0:
        raise ValueError("Empty audio signal")

    n_samples = signal.shape[0]
    feat_len = (n_samples // hop_length) + 1

    # Pre-emphasis: x[t] - preemph * x[t-1] (with x[-1] = 0)
    prev = np.concatenate(([0.0], signal[:-1])).astype(np.float32)
    emphasized = signal - np.float32(preemph) * prev

    # Reflect-pad by N_FFT // 2 on both sides (matches torch.stft center=True)
    pad = N_FFT // 2
    if emphasized.shape[0] <= pad:
        padded = np.pad(emphasized, (pad, pad), mode="edge")
    else:
        padded = np.pad(emphasized, (pad, pad), mode="reflect")

    n_frames = 1 + (padded.shape[0] - N_FFT) // hop_length
    # Strided frame matrix: (n_frames, N_FFT)
    shape = (n_frames, N_FFT)
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)
    windowed = frames * window[np.newaxis, :]

    spec = np.fft.rfft(windowed, n=N_FFT, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # (T, 257)

    mel = power @ mel_fb  # (T, 80)
    mel = mel.T  # (80, T)
    log_mel = np.log(mel + np.float32(log_guard))

    # Per-feature normalization over valid frames [0, feat_len)
    valid_len = min(feat_len, log_mel.shape[1])
    valid = log_mel[:, :valid_len]
    means = valid.mean(axis=1, keepdims=True)
    centered = valid - means
    denom = max(valid_len - 1, 1)
    var = np.sum(centered * centered, axis=1, keepdims=True) / float(denom)
    var = np.maximum(var, np.float32(2.0 ** -24))
    stds = np.sqrt(var)
    normed = centered / (stds + np.float32(std_eps))

    out = np.zeros_like(log_mel, dtype=np.float32)
    out[:, :valid_len] = normed

    return out[np.newaxis, :, :], np.array([valid_len], dtype=np.int64)


def ctc_greedy_decode(
    logprobs: np.ndarray,
    vocab: list[str],
    language_mask: list[bool] | np.ndarray,
    *,
    encoded_length: int | None = None,
    blank_id: int = BLANK_ID,
    frame_duration_sec: float = 0.08,
) -> tuple[str, list[dict]]:
    """Decode masked CTC logits into text and coarse phrase segments."""
    masked = logprobs[0][:, language_mask]
    if encoded_length is not None and encoded_length > 0:
        masked = masked[: int(encoded_length)]
    if masked.shape[0] == 0:
        return "", []

    path = np.argmax(masked, axis=-1)

    # Collapse consecutive duplicates and collect token spans
    spans: list[tuple[str, float, float]] = []
    cur_tok: int | None = None
    start_f = 0
    for f, tok in enumerate(path.tolist()):
        if tok == blank_id:
            if cur_tok is not None:
                spans.append((vocab[cur_tok], start_f * frame_duration_sec, f * frame_duration_sec))
                cur_tok = None
        elif tok != cur_tok:
            if cur_tok is not None:
                spans.append((vocab[cur_tok], start_f * frame_duration_sec, f * frame_duration_sec))
            cur_tok = tok
            start_f = f
    if cur_tok is not None:
        spans.append((vocab[cur_tok], start_f * frame_duration_sec, len(path) * frame_duration_sec))

    if not spans:
        return "", []

    # Group tokens into words (SentencePiece '▁' marks word start)
    words: list[tuple[str, float, float]] = []
    word = ""
    word_start = 0.0
    word_end = 0.0
    for tok_str, t0, t1 in spans:
        if "▁" in tok_str:
            if word:
                words.append((word, word_start, word_end))
            word = tok_str.replace("▁", "")
            word_start = t0
        else:
            if not word:
                word_start = t0
            word += tok_str
        word_end = t1
    if word:
        words.append((word, word_start, word_end))

    text = " ".join(w for w, _, _ in words).strip()
    if not text:
        return "", []

    # Emit one phrase segment per ~15 words or pause >= 0.8s (nice for SRT/VTT/verbose_json)
    segments: list[dict] = []
    chunk_words: list[str] = []
    seg_start = words[0][1]
    seg_end = words[0][2]
    for w, t0, t1 in words:
        if chunk_words and ((t0 - seg_end) >= 0.8 or len(chunk_words) >= 15):
            segments.append(
                {
                    "start": round(seg_start, 2),
                    "end": round(seg_end, 2),
                    "text": " ".join(chunk_words),
                }
            )
            chunk_words = []
            seg_start = t0
        chunk_words.append(w)
        seg_end = t1
    if chunk_words:
        segments.append(
            {
                "start": round(seg_start, 2),
                "end": round(seg_end, 2),
                "text": " ".join(chunk_words),
            }
        )
    return text, segments


@dataclass
class _IndicArtifacts:
    encoder: object
    ctc_decoder: object
    vocab: dict[str, list[str]]
    language_masks: dict[str, np.ndarray]
    hop_length: int
    preemph: float
    window: np.ndarray
    mel_fb: np.ndarray
    log_guard: float
    std_eps: float


class IndicConformerEngine:
    """Thread-safe lazy loader and CPU inference runner for IndicConformer INT8 ONNX."""

    def __init__(
        self,
        repo_id: str = "yashwork-byte/indic-conformer-600m-int8-onnx",
        *,
        frame_duration_sec: float = 0.08,
    ) -> None:
        self.repo_id = repo_id
        self.frame_duration_sec = frame_duration_sec
        self._lock = threading.Lock()
        self._artifacts: _IndicArtifacts | None = None

    @property
    def loaded(self) -> bool:
        return self._artifacts is not None

    def load(self) -> _IndicArtifacts:
        if self._artifacts is None:
            with self._lock:
                if self._artifacts is None:
                    import onnxruntime as ort
                    from huggingface_hub import hf_hub_download

                    start = time.monotonic()
                    logger.info("Loading IndicConformer ONNX model from %s", self.repo_id)

                    encoder_path = hf_hub_download(self.repo_id, "assets/encoder.onnx")
                    ctc_path = hf_hub_download(self.repo_id, "assets/ctc_decoder.onnx")
                    ts_path = hf_hub_download(self.repo_id, "assets/preprocessor.ts")
                    vocab_path = hf_hub_download(self.repo_id, "assets/vocab.json")
                    masks_path = hf_hub_download(self.repo_id, "assets/language_masks.json")

                    hop_length, preemph, window, mel_fb, log_guard, std_eps = (
                        _load_preprocessor_constants(ts_path)
                    )
                    with open(vocab_path, encoding="utf-8") as f:
                        vocab = json.load(f)
                    with open(masks_path, encoding="utf-8") as f:
                        raw_masks = json.load(f)
                    language_masks = {k: np.asarray(v, dtype=bool) for k, v in raw_masks.items()}

                    sess_opts = ort.SessionOptions()
                    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    providers = ["CPUExecutionProvider"]

                    encoder = ort.InferenceSession(encoder_path, sess_options=sess_opts, providers=providers)
                    ctc_decoder = ort.InferenceSession(ctc_path, sess_options=sess_opts, providers=providers)

                    self._artifacts = _IndicArtifacts(
                        encoder=encoder,
                        ctc_decoder=ctc_decoder,
                        vocab=vocab,
                        language_masks=language_masks,
                        hop_length=hop_length,
                        preemph=preemph,
                        window=window,
                        mel_fb=mel_fb,
                        log_guard=log_guard,
                        std_eps=std_eps,
                    )
                    logger.info(
                        "Loaded IndicConformer ONNX (%s) in %.2fs",
                        self.repo_id,
                        time.monotonic() - start,
                    )
        return self._artifacts

    def transcribe(self, wav: np.ndarray, language: str) -> dict:
        lang = language.strip().lower()
        if lang not in INDIC_LANGUAGES:
            raise ValueError(f"Language '{language}' is not supported by IndicConformer")

        art = self.load()
        duration = float(len(wav) / SAMPLE_RATE)
        features, feat_len = compute_log_mel_features(
            wav,
            hop_length=art.hop_length,
            preemph=art.preemph,
            window=art.window,
            mel_fb=art.mel_fb,
            log_guard=art.log_guard,
            std_eps=art.std_eps,
        )

        encoder_out, encoded_lengths = art.encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": features, "length": feat_len},
        )
        logprobs = art.ctc_decoder.run(
            ["logprobs"],
            {"encoder_output": encoder_out},
        )[0]

        enc_len = int(encoded_lengths[0]) if encoded_lengths is not None and len(encoded_lengths) else None
        text, segments = ctc_greedy_decode(
            logprobs,
            art.vocab[lang],
            art.language_masks[lang],
            encoded_length=enc_len,
            frame_duration_sec=self.frame_duration_sec,
        )
        return {
            "text": text,
            "language": lang,
            "duration": round(duration, 2),
            "segments": segments,
            "engine": "indic",
        }


def resolve_engine(
    requested: str,
    *,
    task: str,
    language: str,
    indic_enabled: bool,
    detected_language: str | None = None,
) -> str:
    """Choose 'whisper' or 'indic' for a request."""
    req = requested.strip().lower()
    if req not in SUPPORTED_ENGINES:
        raise ValueError(f"engine must be one of: auto, whisper, indic")

    if req == "whisper":
        return "whisper"

    if req == "indic":
        if task == "translate":
            raise ValueError("IndicConformer only supports task=transcribe (use whisper for translate)")
        if not indic_enabled:
            raise PermissionError("IndicConformer engine is disabled (set INDIC_ENABLED=true)")
        lang = language or (detected_language or "")
        if lang and lang not in INDIC_LANGUAGES:
            raise ValueError(f"Language '{lang}' is not supported by IndicConformer")
        return "indic"

    # auto routing
    if not indic_enabled or task == "translate":
        return "whisper"
    if language:
        return "indic" if language in INDIC_LANGUAGES else "whisper"
    if detected_language and detected_language in INDIC_LANGUAGES:
        return "indic"
    return "whisper"
