"""
sigmasentry/core/defender.py
----------------------------
AudioDefender — DSP hardening layer.

Implements three defense strategies that can be run independently or chained:
  1. bandpass_filter     — Strip frequencies outside the human speech band
  2. downsample_resample — Destroy high-frequency adversarial content via resampling
  3. phase_randomize     — Disrupt phase-coherent adversarial signals

The `full_pipeline()` method chains all three for maximum hardening.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfilt, resample_poly
from math import gcd

logger = logging.getLogger(__name__)


@dataclass
class DefenseResult:
    """Container returned by every defense method."""
    audio: np.ndarray           # cleaned audio (float32, mono)
    sample_rate: int
    defenses_applied: list[str]
    snr_improvement_db: float   # estimated improvement vs. input
    metadata: dict = field(default_factory=dict)


class AudioDefender:
    """
    DSP-based audio hardening layer.

    Parameters
    ----------
    sample_rate : int
        Expected sample rate of all input audio (default 16000 Hz).
    speech_low_hz : int
        Lower bound of human speech band (default 80 Hz).
    speech_high_hz : int
        Upper bound of human speech band (default 8000 Hz).
    downsample_target : int
        Intermediate sample rate for the downsample-resample attack (default 8000 Hz).
    phase_noise_level : float
        Strength of phase randomization in [0.0, 1.0] (default 0.3).
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        speech_low_hz: int = 80,
        speech_high_hz: int = 8_000,
        downsample_target: int = 8_000,
        phase_noise_level: float = 0.3,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if speech_low_hz <= 0 or speech_high_hz <= 0:
            raise ValueError("Speech frequencies must be > 0")
        if speech_low_hz >= speech_high_hz:
            raise ValueError("speech_low_hz must be less than speech_high_hz")
        if downsample_target <= 0:
            raise ValueError(f"downsample_target must be > 0, got {downsample_target}")
        if not 0.0 <= phase_noise_level <= 1.0:
            raise ValueError(f"phase_noise_level must be in [0, 1], got {phase_noise_level}")

        self.sample_rate = sample_rate
        self.speech_low_hz = speech_low_hz
        self.speech_high_hz = speech_high_hz
        self.downsample_target = downsample_target
        self.phase_noise_level = phase_noise_level
        self._rng = np.random.default_rng(0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def full_pipeline(self, audio: np.ndarray) -> DefenseResult:
        """
        Apply all three defenses in sequence:
        bandpass → downsample/resample → phase_randomize
        """
        audio = self._validate(audio)
        original = audio.copy()
        applied: list[str] = []

        r1 = self.bandpass_filter(audio)
        audio = r1.audio
        applied.extend(r1.defenses_applied)

        r2 = self.downsample_resample(audio)
        audio = r2.audio
        applied.extend(r2.defenses_applied)

        r3 = self.phase_randomize(audio)
        audio = r3.audio
        applied.extend(r3.defenses_applied)

        improvement = self._snr_improvement(original, audio)
        logger.debug("full_pipeline | defenses=%s | improvement=%.2f dB", applied, improvement)

        return DefenseResult(
            audio=audio,
            sample_rate=self.sample_rate,
            defenses_applied=applied,
            snr_improvement_db=improvement,
            metadata={"pipeline": "bandpass→downsample→phase_randomize"},
        )

    def bandpass_filter(self, audio: np.ndarray) -> DefenseResult:
        """
        Apply a 4th-order Butterworth bandpass filter clamped to the
        human speech frequency range. Strips ultrasonic and sub-bass
        adversarial content.
        """
        audio = self._validate(audio)
        nyquist = self.sample_rate / 2

        low = self.speech_low_hz / nyquist
        high = min(self.speech_high_hz / nyquist, 0.99)

        sos = butter(4, [low, high], btype="band", output="sos")
        filtered = sosfilt(sos, audio).astype(np.float32)

        improvement = self._snr_improvement(audio, filtered)
        logger.debug("bandpass_filter | low=%.0f Hz high=%.0f Hz | improvement=%.2f dB",
                     self.speech_low_hz, self.speech_high_hz, improvement)

        return DefenseResult(
            audio=filtered,
            sample_rate=self.sample_rate,
            defenses_applied=["bandpass_filter"],
            snr_improvement_db=improvement,
            metadata={
                "low_hz": self.speech_low_hz,
                "high_hz": self.speech_high_hz,
                "filter_order": 4,
            },
        )

    def downsample_resample(self, audio: np.ndarray) -> DefenseResult:
        """
        Downsample to a lower rate then resample back to the original rate.
        This round-trip destroys high-frequency adversarial content that
        survives above the Nyquist of the downsample target, while preserving
        the speech band.
        """
        audio = self._validate(audio)
        src = self.sample_rate
        tgt = self.downsample_target

        # Compute integer ratio for polyphase resampling
        common = gcd(src, tgt)
        down = src // common
        up = tgt // common

        # Downsample
        downsampled = resample_poly(audio, up, down).astype(np.float32)
        # Resample back
        restored = resample_poly(downsampled, down, up).astype(np.float32)
        # Match length
        restored = restored[:len(audio)]
        if len(restored) < len(audio):
            restored = np.pad(restored, (0, len(audio) - len(restored)))

        improvement = self._snr_improvement(audio, restored)
        logger.debug("downsample_resample | %d→%d→%d | improvement=%.2f dB",
                     src, tgt, src, improvement)

        return DefenseResult(
            audio=restored,
            sample_rate=self.sample_rate,
            defenses_applied=["downsample_resample"],
            snr_improvement_db=improvement,
            metadata={"intermediate_rate_hz": self.downsample_target},
        )

    def phase_randomize(self, audio: np.ndarray) -> DefenseResult:
        """
        Apply controlled phase randomization to the audio spectrum.
        Phase-coherent adversarial signals (e.g., FGSM perturbations) rely on
        specific phase relationships — randomizing phase destroys their structure
        while largely preserving the magnitude spectrum (perceived loudness/tone).
        """
        audio = self._validate(audio)
        fft = np.fft.rfft(audio)
        magnitude = np.abs(fft)
        original_phase = np.angle(fft)

        # Blend original phase with random noise
        noise_phase = self._rng.uniform(-np.pi, np.pi, magnitude.shape).astype(np.float32)
        blended_phase = (
            (1 - self.phase_noise_level) * original_phase
            + self.phase_noise_level * noise_phase
        )

        randomized_fft = magnitude * np.exp(1j * blended_phase)
        cleaned = np.fft.irfft(randomized_fft, n=len(audio)).astype(np.float32)

        improvement = self._snr_improvement(audio, cleaned)
        logger.debug("phase_randomize | noise_level=%.2f | improvement=%.2f dB",
                     self.phase_noise_level, improvement)

        return DefenseResult(
            audio=cleaned,
            sample_rate=self.sample_rate,
            defenses_applied=["phase_randomize"],
            snr_improvement_db=improvement,
            metadata={"phase_noise_level": self.phase_noise_level},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate(self, audio: np.ndarray) -> np.ndarray:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {self.sample_rate}")
        if audio is None or len(audio) == 0:
            raise ValueError("Audio array cannot be empty")
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        peak = np.max(np.abs(audio))
        if peak > 1.0:
            audio = audio / peak
        return audio

    @staticmethod
    def _snr_improvement(before: np.ndarray, after: np.ndarray) -> float:
        """
        Rough proxy: difference in spectral flatness (less flat = more speech-like).
        A positive value suggests the defense removed spectrally uniform noise.
        """
        def spectral_flatness(x: np.ndarray) -> float:
            mag = np.abs(np.fft.rfft(x)) + 1e-10
            return float(np.exp(np.mean(np.log(mag))) / np.mean(mag))

        before_flat = spectral_flatness(before)
        after_flat = spectral_flatness(after)
        # Lower flatness = more tonal/speech-like = better
        improvement = (before_flat - after_flat) * 100
        return round(improvement, 4)
