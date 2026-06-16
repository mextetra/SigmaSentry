"""
tests/test_core.py
------------------
SigmaSentry core test suite.
Tests attacker, defender, and evaluator without requiring Whisper.
"""

import numpy as np
import pytest

SR = 16_000
DURATION = 2.0
SAMPLES = int(SR * DURATION)


def make_test_audio(freq: float = 440.0) -> np.ndarray:
    """Generate a clean sine wave as test audio."""
    t = np.linspace(0, DURATION, SAMPLES, endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ─────────────────────────────────────────────
# AudioAttacker tests
# ─────────────────────────────────────────────

class TestAudioAttacker:
    def setup_method(self):
        from sigmasentry.core.attacker import AudioAttacker
        self.attacker = AudioAttacker(sample_rate=SR, intensity=0.3, seed=42)
        self.audio = make_test_audio()

    def test_ultrasonic_noise_shape(self):
        result = self.attacker.ultrasonic_noise(self.audio)
        assert result.audio.shape == self.audio.shape

    def test_ultrasonic_noise_dtype(self):
        result = self.attacker.ultrasonic_noise(self.audio)
        assert result.audio.dtype == np.float32

    def test_ultrasonic_noise_clipped(self):
        result = self.attacker.ultrasonic_noise(self.audio)
        assert np.max(np.abs(result.audio)) <= 1.0

    def test_ultrasonic_noise_is_different(self):
        result = self.attacker.ultrasonic_noise(self.audio)
        assert not np.allclose(result.audio, self.audio)

    def test_psychoacoustic_shape(self):
        result = self.attacker.psychoacoustic(self.audio)
        assert result.audio.shape == self.audio.shape

    def test_fgsm_shape(self):
        result = self.attacker.fgsm(self.audio)
        assert result.audio.shape == self.audio.shape

    def test_fgsm_clipped(self):
        result = self.attacker.fgsm(self.audio)
        assert np.max(np.abs(result.audio)) <= 1.0

    def test_attack_dispatch(self):
        for method in ["ultrasonic_noise", "psychoacoustic", "fgsm"]:
            result = self.attacker.attack(self.audio, method=method)
            assert result.attack_type == method

    def test_unknown_attack_raises(self):
        with pytest.raises(ValueError, match="Unknown attack method"):
            self.attacker.attack(self.audio, method="nonexistent")

    def test_snr_is_finite(self):
        result = self.attacker.ultrasonic_noise(self.audio)
        assert np.isfinite(result.snr_db)

    def test_intensity_zero_minimal_change(self):
        from sigmasentry.core.attacker import AudioAttacker
        attacker = AudioAttacker(sample_rate=SR, intensity=0.0)
        result = attacker.ultrasonic_noise(self.audio)
        # At zero intensity, perturbation should be negligible
        diff = np.max(np.abs(result.audio - self.audio))
        assert diff < 1e-4

    def test_stereo_input_handled(self):
        stereo = np.stack([self.audio, self.audio], axis=1)
        result = self.attacker.ultrasonic_noise(stereo)
        assert result.audio.ndim == 1


# ─────────────────────────────────────────────
# AudioDefender tests
# ─────────────────────────────────────────────

class TestAudioDefender:
    def setup_method(self):
        from sigmasentry.core.defender import AudioDefender
        self.defender = AudioDefender(sample_rate=SR)
        self.audio = make_test_audio()

    def test_bandpass_shape(self):
        result = self.defender.bandpass_filter(self.audio)
        assert result.audio.shape == self.audio.shape

    def test_bandpass_dtype(self):
        result = self.defender.bandpass_filter(self.audio)
        assert result.audio.dtype == np.float32

    def test_downsample_resample_shape(self):
        result = self.defender.downsample_resample(self.audio)
        assert result.audio.shape == self.audio.shape

    def test_phase_randomize_shape(self):
        result = self.defender.phase_randomize(self.audio)
        assert result.audio.shape == self.audio.shape

    def test_full_pipeline_shape(self):
        result = self.defender.full_pipeline(self.audio)
        assert result.audio.shape == self.audio.shape

    def test_full_pipeline_three_defenses(self):
        result = self.defender.full_pipeline(self.audio)
        assert len(result.defenses_applied) == 3

    def test_full_pipeline_defense_names(self):
        result = self.defender.full_pipeline(self.audio)
        assert "bandpass_filter" in result.defenses_applied
        assert "downsample_resample" in result.defenses_applied
        assert "phase_randomize" in result.defenses_applied

    def test_output_stays_bounded(self):
        from sigmasentry.core.attacker import AudioAttacker
        attacker = AudioAttacker(sample_rate=SR, intensity=0.8)
        attacked = attacker.ultrasonic_noise(self.audio).audio
        result = self.defender.full_pipeline(attacked)
        assert np.max(np.abs(result.audio)) <= 1.01  # slight tolerance for filter ringing

    def test_stereo_input_handled(self):
        stereo = np.stack([self.audio, self.audio], axis=1)
        result = self.defender.bandpass_filter(stereo)
        assert result.audio.ndim == 1


# ─────────────────────────────────────────────
# End-to-end pipeline test (no Whisper)
# ─────────────────────────────────────────────

class TestEndToEnd:
    def test_attack_then_defend_roundtrip(self):
        from sigmasentry.core.attacker import AudioAttacker
        from sigmasentry.core.defender import AudioDefender

        audio = make_test_audio()
        attacker = AudioAttacker(sample_rate=SR, intensity=0.4)
        defender = AudioDefender(sample_rate=SR)

        for method in ["ultrasonic_noise", "psychoacoustic", "fgsm"]:
            attacked = attacker.attack(audio, method=method)
            defended = defender.full_pipeline(attacked.audio)

            assert defended.audio.shape == audio.shape
            assert defended.audio.dtype == np.float32
            assert len(defended.defenses_applied) == 3
            assert np.isfinite(defended.audio).all()

    def test_high_intensity_attack_defended(self):
        from sigmasentry.core.attacker import AudioAttacker
        from sigmasentry.core.defender import AudioDefender

        audio = make_test_audio()
        attacker = AudioAttacker(sample_rate=SR, intensity=1.0)
        defender = AudioDefender(sample_rate=SR)

        attacked = attacker.attack(audio, method="ultrasonic_noise")
        defended = defender.full_pipeline(attacked.audio)

        # Output should still be a valid audio signal
        assert np.isfinite(defended.audio).all()
        assert defended.audio.shape == audio.shape
