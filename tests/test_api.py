"""
tests/test_api.py
-----------------
Tests for the SigmaSentry FastAPI Gateway.
"""

from fastapi.testclient import TestClient
from sigmasentry.api.app import create_app
import pytest
from pathlib import Path
import numpy as np
import soundfile as sf
import os

app = create_app()
client = TestClient(app)

@pytest.fixture(scope="module")
def sample_audio_path(tmp_path_factory):
    # Generate a tiny dummy audio file for testing
    path = tmp_path_factory.mktemp("data") / "test_api_audio.wav"
    sr = 16000
    duration = 0.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(path), audio, sr)
    return path

def test_status():
    response = client.get("/status")
    assert response.status_code == 200
    assert response.json() == {"status": "online", "service": "SigmaSentry Gateway"}

def test_analyze_endpoint_no_eval(sample_audio_path):
    with open(sample_audio_path, "rb") as f:
        files = {"file": ("test_api_audio.wav", f, "audio/wav")}
        data = {
            "attack_method": "ultrasonic_noise",
            "attack_intensity": 0.5,
            "run_eval": False
        }
        response = client.post("/analyze", files=files, data=data)
        
    assert response.status_code == 200
    resp_data = response.json()
    assert "report_id" in resp_data
    assert resp_data["attack_type"] == "ultrasonic_noise"
    assert resp_data["verdict"] == "UNKNOWN" # because eval was skipped
    assert resp_data["attack_intensity"] == 0.5

def test_analyze_endpoint_invalid_file_type():
    files = {"file": ("test.txt", b"not audio", "text/plain")}
    response = client.post("/analyze", files=files)
    assert response.status_code == 400
    assert "Only WAV/FLAC/OGG" in response.json()["detail"]

def test_list_recordings():
    response = client.get("/api/recordings")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

def test_get_recording_invalid():
    response = client.get("/api/recordings/non_existent_recording.wav")
    assert response.status_code == 404

