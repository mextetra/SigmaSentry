"""
sigmasentry/core/redactor.py
-----------------------------
AcousticRedactor — Selectively redact/censor specific time intervals of spoken audio
to prevent downstream ASR transcription of sensitive segments.
"""

from __future__ import annotations

import logging
import numpy as np

logger = logging.getLogger(__name__)

class AcousticRedactor:
    """
    Selectively injects targeted, high-intensity noise over specific intervals (in seconds)
    to obscure sensitive spoken words from neural network ASR models.
    """

    def __init__(self, sample_rate: int = 16_000, noise_amplitude: float = 0.5) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        self.sample_rate = sample_rate
        self.noise_amplitude = noise_amplitude
        self._rng = np.random.default_rng(42)

    def redact_intervals(self, audio: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
        """
        Applies masking noise specifically to the given list of time intervals [(start_s, end_s), ...].
        """
        if not isinstance(audio, np.ndarray):
            raise TypeError("Audio must be a numpy array")
        if audio.dtype != np.float32:
            raise ValueError("Audio must have dtype float32")
        if len(audio) == 0:
            raise ValueError("Audio cannot be empty")
            
        audio = np.asarray(audio, dtype=np.float32).copy()
        duration = len(audio) / self.sample_rate

        for start, end in intervals:
            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                raise TypeError("Interval timestamps must be numeric")
            if start < 0 or end < 0:
                raise ValueError("Interval timestamps must be positive")
            if start >= end:
                raise ValueError("Interval start time must be less than end time")
                
            # Convert seconds to sample index boundaries
            start_idx = int(start * self.sample_rate)
            end_idx = int(end * self.sample_rate)

            # Bound indices to audio limits
            start_idx = max(0, min(start_idx, len(audio)))
            end_idx = max(0, min(end_idx, len(audio)))

            if start_idx == end_idx:
                continue

            length = end_idx - start_idx
            
            # Generate high-frequency scrambling tone + noise
            t = np.arange(length) / self.sample_rate
            scramble_signal = (
                0.7 * np.sin(2 * np.pi * 1000 * t) +  # 1kHz tone
                0.3 * self._rng.standard_normal(length)  # white noise
            ).astype(np.float32)

            # Apply envelope to prevent hard digital clicks
            envelope = np.ones(length, dtype=np.float32)
            fade_len = min(int(0.01 * self.sample_rate), length // 2)  # 10ms fade
            if fade_len > 0:
                envelope[:fade_len] = np.linspace(0.0, 1.0, fade_len)
                envelope[-fade_len:] = np.linspace(1.0, 0.0, fade_len)

            # Add perturbation to target window
            rms = max(np.sqrt(np.mean(audio[start_idx:end_idx] ** 2)), 0.1)  # Enforce minimum noise floor
            scale = self.noise_amplitude * rms
            audio[start_idx:end_idx] += scale * scramble_signal * envelope

        # Final clip bounds
        return np.clip(audio, -1.0, 1.0)