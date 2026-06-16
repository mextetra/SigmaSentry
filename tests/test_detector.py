import pytest
import numpy as np
from sigmasentry.core.detector import UltrasonicDetector

def test_detector_init():
    det = UltrasonicDetector(sample_rate=16000, ultrasonic_threshold_hz=15000, trigger_threshold=0.05)
    assert det.sample_rate == 16000
    assert det.ultrasonic_threshold_hz == 15000
    assert det.trigger_threshold == pytest.approx(0.05)

def test_detector_invalid_sample_rate():
    with pytest.raises(ValueError):
        UltrasonicDetector(sample_rate=-1)

def test_detect_empty_audio():
    det = UltrasonicDetector()
    with pytest.raises(ValueError):
        det.detect_ultrasonic_injection(np.array([]))

def test_detect_low_sample_rate_nyquist():
    # If nyquist (4000 Hz) <= threshold (15000 Hz)
    det = UltrasonicDetector(sample_rate=8000, ultrasonic_threshold_hz=15000)
    res = det.detect_ultrasonic_injection(np.ones(1000))
    assert not res["is_anomaly_detected"]
    assert "too low" in res["reason"]

def test_detect_no_injection():
    # Pure 440Hz tone (no ultrasonic energy)
    t = np.linspace(0, 1, 16000, endpoint=False)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    
    det = UltrasonicDetector(sample_rate=16000, ultrasonic_threshold_hz=14000, trigger_threshold=0.01)
    res = det.detect_ultrasonic_injection(audio)
    
    assert not res["is_anomaly_detected"]
    assert res["energy_ratio"] < 0.01

def test_detect_ultrasonic_injection_present():
    # Mix a 440Hz baseband tone with a high amplitude ultrasonic carrier (15.5 kHz)
    # Using 44100 Hz sample rate so Nyquist is 22050 Hz (> 15 kHz)
    sr = 44100
    t = np.linspace(0, 1, sr, endpoint=False)
    clean = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    # Modulated signal: (1 + message) * cos(carrier)
    message = clean
    carrier = np.sin(2 * np.pi * 15500 * t).astype(np.float32)
    modulated = (1.0 + message) * carrier
    
    det = UltrasonicDetector(sample_rate=sr, ultrasonic_threshold_hz=15000, trigger_threshold=0.01)
    res = det.detect_ultrasonic_injection(modulated)
    
    # Non-linear rectification and lowpass filtering should extract high energy ratio
    assert res["is_anomaly_detected"]
    assert res["energy_ratio"] > 0.01
