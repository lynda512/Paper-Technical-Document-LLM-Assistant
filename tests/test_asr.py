import io
import wave

import numpy as np
import pytest

from src.asr import transcriber as asr
from src.asr.transcriber import WHISPER_SAMPLE_RATE, AudioDecodeError, WhisperTranscriber, load_wav


def make_wav(samples: np.ndarray, rate: int = 16_000, channels: int = 1, width: int = 2) -> bytes:
    """samples: float in [-1, 1], shape (n,) or (n, channels)."""
    if width == 1:
        pcm = ((samples * 127) + 128).astype(np.uint8)
    else:
        pcm = (samples * (2 ** (8 * width - 1) - 1)).astype({2: np.int16, 4: np.int32}[width])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def tone(seconds: float, rate: int, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return 0.5 * np.sin(2 * np.pi * freq * t)


# --- WAV decoding -------------------------------------------------------------

def test_load_wav_16k_mono_roundtrip():
    out = load_wav(make_wav(tone(1.0, 16_000)))
    assert out.dtype == np.float32 and out.shape == (16_000,)
    assert np.abs(out).max() == pytest.approx(0.5, abs=0.01)


def test_load_wav_resamples_and_downmixes_stereo():
    stereo = np.stack([tone(0.5, 44_100), tone(0.5, 44_100)], axis=1)
    out = load_wav(make_wav(stereo, rate=44_100, channels=2))
    assert out.shape == (WHISPER_SAMPLE_RATE // 2,)  # 0.5 s at 16 kHz
    assert np.abs(out).max() == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("width", [1, 4])
def test_load_wav_other_pcm_widths(width):
    out = load_wav(make_wav(tone(0.25, 16_000), width=width))
    assert np.abs(out).max() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("data", [b"", b"not audio", b"ID3\x04 mp3 header"])
def test_load_wav_rejects_non_wav(data):
    with pytest.raises(AudioDecodeError):
        load_wav(data)


def test_load_wav_rejects_empty_and_too_long_recordings():
    with pytest.raises(AudioDecodeError, match="empty"):
        load_wav(make_wav(np.zeros(0)))
    with pytest.raises(AudioDecodeError, match="limit"):
        load_wav(make_wav(tone(3.0, 16_000)), max_seconds=2)


# --- Transcriber (HF pipeline stubbed; no model download) ---------------------

class FakeASR:
    def __init__(self):
        self.calls = []

    def __call__(self, inputs, generate_kwargs):
        self.calls.append((inputs, generate_kwargs))
        return {"text": "  What is the CCRs scenario? "}


@pytest.fixture
def fake_pipeline(monkeypatch):
    fake = FakeASR()
    monkeypatch.setattr("transformers.pipeline", lambda task, model, device: fake)
    return fake


def test_transcriber_decodes_wav_and_pins_language(fake_pipeline):
    t = WhisperTranscriber("openai/whisper-base", language="en", device="cpu")
    text = t.transcribe(make_wav(tone(1.0, 22_050), rate=22_050))

    assert text == "What is the CCRs scenario?"
    inputs, kwargs = fake_pipeline.calls[0]
    assert inputs["sampling_rate"] == WHISPER_SAMPLE_RATE and inputs["raw"].shape == (16_000,)
    assert kwargs == {"language": "en", "task": "transcribe"}


def test_transcriber_skips_language_for_english_only_models(fake_pipeline):
    t = WhisperTranscriber("distil-whisper/distil-small.en", language="en", device="cpu")
    t.transcribe(np.zeros(16_000, dtype=np.float32))
    assert fake_pipeline.calls[0][1] == {}


def test_transcriber_enforces_max_length(fake_pipeline):
    t = WhisperTranscriber(device="cpu", max_seconds=1)
    with pytest.raises(AudioDecodeError):
        t.transcribe(make_wav(tone(2.0, 16_000)))
    assert fake_pipeline.calls == []
