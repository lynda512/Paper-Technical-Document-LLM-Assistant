"""
Speech-to-text for spoken questions, using Whisper via the Hugging Face
`transformers` ASR pipeline (PyTorch).

Audio arrives as WAV, which is what Streamlit's microphone widget records. It is
decoded with the standard library and resampled with scipy, so no ffmpeg install
is needed, either locally or in the Docker image.
"""
import io
import logging
import wave
from math import gcd
from typing import Optional, Union

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

WHISPER_SAMPLE_RATE = 16_000
_PCM_DTYPES = {1: np.uint8, 2: np.int16, 4: np.int32}  # sample width in bytes -> dtype


class AudioDecodeError(ValueError):
    """The audio could not be read (not a PCM WAV file, empty, or too long)."""


def load_wav(data: bytes, max_seconds: Optional[float] = None) -> np.ndarray:
    """
    Decode PCM WAV bytes into the format Whisper expects: mono float32 in [-1, 1]
    at 16 kHz. Stereo is averaged to mono; other sample rates are resampled.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioDecodeError(f"Expected a PCM WAV file: {exc}") from exc

    if width not in _PCM_DTYPES:
        raise AudioDecodeError(f"Unsupported WAV sample width: {8 * width} bit (use 8, 16 or 32-bit PCM).")
    if not frames:
        raise AudioDecodeError("The recording is empty.")
    duration = len(frames) / (width * channels * rate)
    if max_seconds is not None and duration > max_seconds:
        raise AudioDecodeError(f"Recording is {duration:.0f}s long; the limit is {max_seconds:.0f}s.")

    samples = np.frombuffer(frames, dtype=_PCM_DTYPES[width]).astype(np.float32)
    if width == 1:  # 8-bit WAV is unsigned, centred on 128
        samples = (samples - 128.0) / 128.0
    else:
        samples /= float(2 ** (8 * width - 1))
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if rate != WHISPER_SAMPLE_RATE:
        g = gcd(rate, WHISPER_SAMPLE_RATE)
        samples = resample_poly(samples, WHISPER_SAMPLE_RATE // g, rate // g)
    return samples.astype(np.float32)


class WhisperTranscriber:
    """
    Transcribes short spoken questions with a Whisper checkpoint from the HF Hub.

    `language` pins the spoken language (e.g. "en"), which avoids mis-detected
    languages on short clips. It is ignored for English-only checkpoints (*.en).
    """

    def __init__(
        self,
        model_name: str = "openai/whisper-base",
        language: Optional[str] = "en",
        device: Optional[str] = None,
        max_seconds: float = 60.0,
    ):
        import torch
        from transformers import pipeline

        self.model_name = model_name
        self.max_seconds = max_seconds
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading ASR model '{model_name}' on {self.device}")
        self._asr = pipeline("automatic-speech-recognition", model=model_name, device=self.device)

        self.generate_kwargs = {}
        if language and not model_name.endswith(".en"):
            self.generate_kwargs = {"language": language, "task": "transcribe"}

    def transcribe(self, audio: Union[bytes, np.ndarray]) -> str:
        """`audio`: WAV bytes, or a mono float32 array already at 16 kHz."""
        samples = load_wav(audio, self.max_seconds) if isinstance(audio, bytes) else audio
        result = self._asr(
            {"raw": samples, "sampling_rate": WHISPER_SAMPLE_RATE},
            generate_kwargs=self.generate_kwargs,
        )
        return result["text"].strip()
