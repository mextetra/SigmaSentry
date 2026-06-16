import pytest
import numpy as np
from sigmasentry.core.attacker import AudioAttacker, AttackResult

@pytest.fixture
def attacker():
    return AudioAttacker(sample_rate=16000, intensity=0.3, seed=42)

@pytest.fixture
def mono_audio():
    return np.random.rand(16000).astype(np.float32) * 2 - 1

@pytest.fixture
def stereo_audio():
    return np.random.rand(16000, 2).astype(np.float32) * 2 - 1

@pytest.mark.parametrize("intensity", [-0.1, 1.1])
def test_initialization_invalid_intensity(intensity):
    with pytest.raises(ValueError):
        AudioAttacker(sample_rate=16000, intensity=intensity)

@pytest.mark.parametrize("method", ["ultrasonic_noise", "psychoacoustic", "fgsm"])
def test_attack_methods(attacker, mono_audio, method):
    result = attacker.attack(mono_audio, method)
    assert isinstance(result, AttackResult)
    assert np.issubdtype(result.audio.dtype, np.float32)
    assert result.sample_rate == 16000
    assert result.attack_type == method
    assert 0 <= result.intensity <= 1
    assert result.snr_db > -np.inf

def test_attack_invalid_method(attacker, mono_audio):
    with pytest.raises(ValueError):
        attacker.attack(mono_audio, "unknown_method")

def test_validate_monomial_array(attacker):
    audio = np.array([0.5, -0.5]).astype(np.float32)
    expected = np.array([0.5, -0.5]).astype(np.float32)
    assert np.array_equal(attacker._validate(audio), expected)

def test_validate_stereo_to_mono(attacker):
    audio = np.array([[0.5, 0.6], [-0.5, -0.4]]).astype(np.float32)
    expected = np.array([0.55, -0.45]).astype(np.float32)
    assert np.allclose(attacker._validate(audio), expected)

def test_validate_clipping(attacker):
    audio = np.array([1.5, -1.5]).astype(np.float32)
    expected = np.array([1.0, -1.0]).astype(np.float32)
    assert np.array_equal(attacker._validate(audio), expected)

def test_ultrasonic_noise_empty_array(attacker):
    with pytest.raises(ValueError):
        attacker.ultrasonic_noise(np.array([]))

def test_psychoacoustic_empty_array(attacker):
    with pytest.raises(ValueError):
        attacker.psychoacoustic(np.array([]))

def test_fgsm_empty_array(attacker):
    with pytest.raises(ValueError):
        attacker.fgsm(np.array([]))

def test_attack_stereo_array(attacker, stereo_audio):
    result = attacker.attack(stereo_audio)
    assert np.issubdtype(result.audio.dtype, np.float32)
    assert len(result.audio) == len(stereo_audio)

def test_attack_low_intensity(attacker, mono_audio):
    attacker.intensity = 0.1
    result = attacker.attack(mono_audio)
    assert 0 <= result.intensity <= 1

def test_attack_high_intensity(attacker, mono_audio):
    attacker.intensity = 0.9
    result = attacker.attack(mono_audio)
    assert 0 <= result.intensity <= 1

def test_validate_non_float32_array(attacker):
    audio = np.array([0.5, -0.5])
    expected = np.array([0.5, -0.5]).astype(np.float32)
    assert np.array_equal(attacker._validate(audio), expected)

def test_attack_negative_sample_rate(attacker, mono_audio):
    attacker.sample_rate = -16000
    with pytest.raises(ValueError):
        attacker.attack(mono_audio)

def test_attack_zero_sample_rate(attacker, mono_audio):
    attacker.sample_rate = 0
    with pytest.raises(ValueError):
        attacker.attack(mono_audio)

