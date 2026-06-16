import pytest
import numpy as np
from sigmasentry.core.defender import AudioDefender, DefenseResult

# Test initialization and validation
def test_initialization():
    defender = AudioDefender()
    assert defender.sample_rate == 16000
    assert defender.speech_low_hz == 80
    assert defender.speech_high_hz == 8000
    assert defender.downsample_target == 8000
    assert defender.phase_noise_level == 0.3

def test_validation():
    defender = AudioDefender()
    audio = np.array([1.2, -0.5, 0.7])
    validated_audio = defender._validate(audio)
    assert np.allclose(validated_audio, np.array([1.0, -0.41666666, 0.5833333]))

def test_validation_empty_array():
    defender = AudioDefender()
    audio = np.array([])
    with pytest.raises(ValueError):
        defender._validate(audio)

def test_validation_stereo_array():
    defender = AudioDefender()
    audio = np.array([[1.2, -0.5], [0.7, 0.8]])
    validated_audio = defender._validate(audio)
    assert np.allclose(validated_audio, np.array([0.35, 0.75]))

def test_validation_numeric_cast():
    defender = AudioDefender()
    audio = np.array([1, 2, 3], dtype=np.int32)
    validated_audio = defender._validate(audio)
    assert np.issubdtype(validated_audio.dtype, np.float32)

# Test bandpass_filter
def test_bandpass_filter():
    defender = AudioDefender()
    audio = np.random.randn(4000)
    result = defender.bandpass_filter(audio)
    assert isinstance(result, DefenseResult)
    assert result.sample_rate == 16000
    assert "bandpass_filter" in result.defenses_applied

def test_bandpass_filter_empty_audio():
    defender = AudioDefender()
    audio = np.array([])
    with pytest.raises(ValueError):
        defender.bandpass_filter(audio)

# Test downsample_resample
def test_downsample_resample():
    defender = AudioDefender()
    audio = np.random.randn(4000)
    result = defender.downsample_resample(audio)
    assert isinstance(result, DefenseResult)
    assert result.sample_rate == 16000
    assert "downsample_resample" in result.defenses_applied

def test_downsample_resample_empty_audio():
    defender = AudioDefender()
    audio = np.array([])
    with pytest.raises(ValueError):
        defender.downsample_resample(audio)

# Test phase_randomize
def test_phase_randomize():
    defender = AudioDefender()
    audio = np.random.randn(4000)
    result = defender.phase_randomize(audio)
    assert isinstance(result, DefenseResult)
    assert result.sample_rate == 16000
    assert "phase_randomize" in result.defenses_applied

def test_phase_randomize_empty_audio():
    defender = AudioDefender()
    audio = np.array([])
    with pytest.raises(ValueError):
        defender.phase_randomize(audio)

# Test full_pipeline
def test_full_pipeline():
    defender = AudioDefender()
    audio = np.random.randn(4000)
    result = defender.full_pipeline(audio)
    assert isinstance(result, DefenseResult)
    assert result.sample_rate == 16000
    assert len(result.defenses_applied) == 3

def test_full_pipeline_empty_audio():
    defender = AudioDefender()
    audio = np.array([])
    with pytest.raises(ValueError):
        defender.full_pipeline(audio)

# Edge cases
def test_edge_case_invalid_sample_rate():
    with pytest.raises(ValueError):
        AudioDefender(sample_rate=0)

def test_edge_case_invalid_speech_low_hz():
    with pytest.raises(ValueError):
        AudioDefender(speech_low_hz=-10)

def test_edge_case_invalid_speech_high_hz():
    with pytest.raises(ValueError):
        AudioDefender(speech_high_hz=-1)

def test_edge_case_invalid_phase_noise_level():
    with pytest.raises(ValueError):
        AudioDefender(phase_noise_level=-0.5)

def test_edge_case_non_numeric_input():
    defender = AudioDefender()
    audio = "not an array"
    with pytest.raises(ValueError):
        defender._validate(audio)
