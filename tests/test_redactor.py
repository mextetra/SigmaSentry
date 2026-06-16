import pytest
import numpy as np
from sigmasentry.core.redactor import AcousticRedactor

def test_redactor_init():
    red = AcousticRedactor(sample_rate=16000, noise_amplitude=0.3)
    assert red.sample_rate == 16000
    assert red.noise_amplitude == pytest.approx(0.3)

def test_redactor_invalid_init():
    with pytest.raises(ValueError):
        AcousticRedactor(sample_rate=-16000)

def test_redact_empty_audio():
    red = AcousticRedactor()
    with pytest.raises(ValueError):
        red.redact_intervals(np.array([]), [(0.0, 1.0)])

def test_redact_invalid_intervals():
    red = AcousticRedactor()
    audio = np.ones(16000)
    with pytest.raises(ValueError):
        red.redact_intervals(audio, [(-0.5, 1.0)])
        
    with pytest.raises(ValueError):
        red.redact_intervals(audio, [(1.5, 1.0)])

def test_redact_successful_masking():
    # 2 seconds of silent audio
    audio = np.zeros(32000, dtype=np.float32)
    red = AcousticRedactor(sample_rate=16000, noise_amplitude=0.5)
    
    # Redact from 0.5s to 1.5s
    intervals = [(0.5, 1.5)]
    redacted = red.redact_intervals(audio, intervals)
    
    # Verify no changes outside the window
    assert np.all(redacted[:int(0.4 * 16000)] == 0)
    assert np.all(redacted[int(1.6 * 16000):] == 0)
    
    # Verify noise was injected inside the window (RMS is not zero)
    window_data = redacted[int(0.6 * 16000):int(1.4 * 16000)]
    assert np.sqrt(np.mean(window_data ** 2)) > 0.0
