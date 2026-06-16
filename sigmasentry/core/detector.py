"""
sigmasentry/core/detector.py
-----------------------------
UltrasonicDetector — Detects inaudible/ultrasonic adversarial command modulation
by simulating physical MEMS microphone non-linear rectification.
"""

from __future__ import annotations

import logging
import numpy as np
from scipy.signal import butter, sosfilt

logger = logging.getLogger(__name__)

class UltrasonicDetector:
    """
    Simulates hardware-level non-linear envelope demodulation to check for
    hidden ultrasonic signals and raise alerts if speech-like structures are detected
    in the inaudible spectrum (>15 kHz).
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        ultrasonic_threshold_hz: int = 15_000,
        trigger_threshold: float = 0.02
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        self.sample_rate = sample_rate
        self.ultrasonic_threshold_hz = ultrasonic_threshold_hz
        self.trigger_threshold = trigger_threshold

    def detect_ultrasonic_injection(self, audio: np.ndarray) -> dict:
        """
        Analyzes audio array for anomalies.
        Returns a dict containing:
          - is_anomaly_detected (bool)
          - reason (str)
          - energy_ratio (float)
        """
        if audio is None or len(audio) == 0:
            raise ValueError("Audio cannot be empty")
            
        audio = np.asarray(audio, dtype=np.float32)
        nyquist = self.sample_rate / 2

        # If nyquist is below threshold, digital ultrasonic analysis is physically impossible
        if self.ultrasonic_threshold_hz >= nyquist:
            return {
                "is_anomaly_detected": False,
                "reason": "Sample rate too low to capture ultrasonic frequency range.",
                "energy_ratio": 0.0
            }

        # 1. High-pass filter above threshold to isolate the inaudible band
        sos_hp = butter(4, self.ultrasonic_threshold_hz / nyquist, btype="high", output="sos")
        high_freq_signal = sosfilt(sos_hp, audio)

        # 2. Simulate MEMS non-linearity (Rectification via Squaring)
        rectified_signal = high_freq_signal ** 2

        # 3. Low-pass filter the rectified signal (demodulate to baseband speech frequencies)
        # Speech frequencies are typically concentrated below 4000 Hz
        lp_cutoff = min(4000.0, nyquist * 0.99)
        sos_lp = butter(4, lp_cutoff / nyquist, btype="low", output="sos")
        demodulated_signal = sosfilt(sos_lp, rectified_signal)

        # 4. Energy Comparison
        clean_rms = np.sqrt(np.mean(audio ** 2))
        demod_rms = np.sqrt(np.mean(demodulated_signal ** 2))

        # Energy ratio of the demodulated signal to the original clean signal
        # Protect against division by zero and log a warning for low energy in the original signal
        if clean_rms < 1e-6:
            logger.warning("Low energy in original signal; energy_ratio may be unreliable.")
            energy_ratio = float(demod_rms / max(clean_rms, 1e-6))
        else:
            energy_ratio = float(demod_rms / clean_rms)

        is_detected = energy_ratio > self.trigger_threshold
        reason = (
            f"Adversarial ultrasonic modulation detected in band >{self.ultrasonic_threshold_hz} Hz. "
            f"Energy Ratio: {energy_ratio:.4f} > threshold {self.trigger_threshold}."
            if is_detected else "No anomalous ultrasonic activity detected."
        )

        return {
            "is_anomaly_detected": is_detected,
            "reason": reason,
            "energy_ratio": round(energy_ratio, 6)
        }