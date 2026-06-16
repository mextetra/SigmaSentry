import pytest
from unittest.mock import patch, MagicMock
from sigmasentry.core.advisor import query_qwen_advisory

def test_query_qwen_advisory_success():
    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_response = MagicMock()
        mock_response.read.return_value = b'{"response": "Test advisory response from Qwen."}'
        mock_urlopen.return_value.__enter__.return_value = mock_response
        
        advice = query_qwen_advisory(
            attack_type="ultrasonic_noise",
            attack_intensity=0.3,
            attack_snr_db=15.0,
            defenses_applied=["bandpass_filter"],
            verdict="SECURE"
        )
        assert advice == "Test advisory response from Qwen."

def test_query_qwen_advisory_fallback():
    # If connection fails, it should return default static fallback advice without crashing
    with patch("urllib.request.urlopen", side_effect=Exception("Connection refused")):
        advice = query_qwen_advisory(
            attack_type="ultrasonic_noise",
            attack_intensity=0.3,
            attack_snr_db=15.0,
            defenses_applied=["bandpass_filter"],
            verdict="SECURE"
        )
        assert "mitigated" in advice
