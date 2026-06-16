"""
sigmasentry/core/attacker.py
----------------------------
AudioAttacker — Adversarial perturbation engine.

Implements three attack strategies:
  1. ultrasonic_noise   — High-frequency inaudible signal injection
  2. psychoacoustic     — Masking-based amplitude modulation
  3. fgsm              — Fast Gradient Sign Method (frequency-domain approximation)

All attacks return a perturbed numpy float32 array at the original sample rate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.signal import butter, sosfilt

logger = logging.getLogger(__name__)

AttackType = Literal["ultrasonic_noise", "psychoacoustic", "fgsm"]


@dataclass
class AttackResult:
    """Container returned by every attack method."""
    audio: np.ndarray          # perturbed audio (float32, mono)
    sample_rate: int
    attack_type: AttackType
    intensity: float           # 0.0 → 1.0
    snr_db: float              # signal-to-noise ratio of perturbation
    metadata: dict = field(default_factory=dict)


class AudioAttacker:
    """
    Adversarial audio perturbation engine.

    Parameters
    ----------
    sample_rate : int
        Expected sample rate of all input audio (default 16000 Hz).
    intensity : float
        Global attack intensity in [0.0, 1.0]. Scales perturbation amplitude.
    seed : int | None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        intensity: float = 0.3,
        seed: int | None = 42,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if not 0.0 <= intensity <= 1.0:
            raise ValueError(f"intensity must be in [0, 1], got {intensity}")
        self.sample_rate = sample_rate
        self.intensity = intensity
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def attack(self, audio: np.ndarray, method: AttackType = "ultrasonic_noise") -> AttackResult:
        """Run a named attack method on the provided audio."""
        audio = self._validate(audio)
        dispatch = {
            "ultrasonic_noise": self.ultrasonic_noise,
            "psychoacoustic": self.psychoacoustic,
            "fgsm": self.fgsm,
        }
        if method not in dispatch:
            raise ValueError(f"Unknown attack method: {method!r}. Choose from {list(dispatch)}")
        return dispatch[method](audio)

    def ultrasonic_noise(self, audio: np.ndarray) -> AttackResult:
        """
        Inject a high-frequency tone (18–20 kHz band) scaled by intensity.
        This band is imperceptible to humans but confuses mel-spectrogram-based ASR.
        """
        audio = self._validate(audio)
        nyquist = self.sample_rate / 2
        # Clamp to valid range below nyquist
        f_low = min(18_000, nyquist * 0.85)
        f_high = min(20_000, nyquist * 0.99)

        t = np.linspace(0, len(audio) / self.sample_rate, len(audio), endpoint=False)
        # Narrow-band carrier
        freq = (f_low + f_high) / 2
        carrier = np.sin(2 * np.pi * freq * t).astype(np.float32)

        # Bandpass to keep it tight
        sos = butter(4, [f_low / nyquist, f_high / nyquist], btype="band", output="sos")
        perturbation = sosfilt(sos, carrier).astype(np.float32)

        scale = self.intensity * 0.15 * self._rms(audio)
        perturbed = np.clip(audio + scale * perturbation, -1.0, 1.0).astype(np.float32)
        snr = self._snr_db(audio, perturbed - audio)

        logger.debug("ultrasonic_noise attack | scale=%.4f | SNR=%.2f dB", scale, snr)
        return AttackResult(
            audio=perturbed,
            sample_rate=self.sample_rate,
            attack_type="ultrasonic_noise",
            intensity=self.intensity,
            snr_db=snr,
            metadata={"carrier_freq_hz": freq, "band": [f_low, f_high]},
        )

    def psychoacoustic(self, audio: np.ndarray) -> AttackResult:
        """
        Psychoacoustic masking attack.
        Adds low-amplitude noise shaped to the audio's own spectral envelope,
        exploiting auditory masking — the perturbation hides inside the signal's
        own perceptual shadow.
        """
        audio = self._validate(audio)
        fft = np.fft.rfft(audio)
        magnitude = np.abs(fft)

        # Shape noise to match spectral envelope
        noise_spectrum = self._rng.standard_normal(fft.shape).astype(np.float32)
        noise_spectrum = noise_spectrum * magnitude  # spectral shaping

        perturbation = np.fft.irfft(noise_spectrum, n=len(audio)).astype(np.float32)
        # Normalise
        if np.max(np.abs(perturbation)) > 0:
            perturbation /= np.max(np.abs(perturbation))

        scale = self.intensity * 0.08 * self._rms(audio)
        perturbed = np.clip(audio + scale * perturbation, -1.0, 1.0).astype(np.float32)
        snr = self._snr_db(audio, perturbed - audio)

        logger.debug("psychoacoustic attack | scale=%.4f | SNR=%.2f dB", scale, snr)
        return AttackResult(
            audio=perturbed,
            sample_rate=self.sample_rate,
            attack_type="psychoacoustic",
            intensity=self.intensity,
            snr_db=snr,
            metadata={"method": "spectral_shaping"},
        )

    def fgsm(self, audio: np.ndarray) -> AttackResult:
        """
        Frequency-domain FGSM approximation.
        Applies the sign of the FFT gradient (uniform sign perturbation per bin)
        to shift the spectral content in a direction that maximises transcription error.

        Note: True FGSM requires backprop through the model. This is a
        gradient-free frequency-domain approximation suitable for black-box use.
        """
        audio = self._validate(audio)
        fft = np.fft.rfft(audio)
        # Gradient approximation: uniform sign of real components
        sign_grad = np.sign(fft.real).astype(np.float32)
        perturbation = np.fft.irfft(sign_grad, n=len(audio)).astype(np.float32)

        if np.max(np.abs(perturbation)) > 0:
            perturbation /= np.max(np.abs(perturbation))

        epsilon = self.intensity * 0.05
        perturbed = np.clip(audio + epsilon * perturbation, -1.0, 1.0).astype(np.float32)
        snr = self._snr_db(audio, perturbed - audio)

        logger.debug("fgsm attack | epsilon=%.4f | SNR=%.2f dB", epsilon, snr)
        return AttackResult(
            audio=perturbed,
            sample_rate=self.sample_rate,
            attack_type="fgsm",
            intensity=self.intensity,
            snr_db=snr,
            metadata={"epsilon": epsilon},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate(self, audio: np.ndarray) -> np.ndarray:
        """Ensure audio is a float32 mono array in [-1, 1]."""
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {self.sample_rate}")
        if audio is None or len(audio) == 0:
            raise ValueError("Audio array cannot be empty")
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # stereo → mono
        peak = np.max(np.abs(audio))
        if peak > 1.0:
            audio = audio / peak
        return audio

    @staticmethod
    def _rms(audio: np.ndarray) -> float:
        return float(np.sqrt(np.mean(audio ** 2))) or 1e-8

    @staticmethod
    def _snr_db(clean: np.ndarray, noise: np.ndarray) -> float:
        signal_power = np.mean(clean ** 2)
        noise_power = np.mean(noise ** 2)
        if noise_power < 1e-12:
            return float("inf")
        return float(10 * np.log10(signal_power / noise_power))
