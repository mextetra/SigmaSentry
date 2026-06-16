"""
sigmasentry/core/sanitizer.py
-----------------------------
AudioCommandSanitizer — Validates transcribed text for SQL/Shell command injection patterns
before they are processed by backend execution engines.
"""

from __future__ import annotations

import re

class AudioCommandSanitizer:
    """
    Validates transcribed text to detect SQL injection or shell script execution commands.
    """

    SQL_PATTERNS = [
        r"\bdrop\s+table\b",
        r"\bselect\s+.*\s+from\b",
        r"\bunion\s+select\b",
        r"\binsert\s+into\b",
        r"\bdelete\s+from\b",
        r"'\s*or\s*'1'\s*=\s*'1",
        r"'\s*or\s*1\s*=\s*1",
    ]

    SHELL_PATTERNS = [
        r";\s*rm\s+-rf",
        r"&\s*rm\s+-rf",
        r"\|\s*rm\s+-rf",
        r"\|\s*bash\b",
        r";\s*sh\b",
        r"\bcurl\s+http",
        r"\bwget\s+http",
    ]

    SQL_COMMENT_PATTERNS = [
        r"--.*?$",
        r"/\*.*?\*/"
    ]

    def __init__(self) -> None:
        self.sql_regex = [re.compile(p, re.IGNORECASE) for p in self.SQL_PATTERNS]
        self.shell_regex = [re.compile(p, re.IGNORECASE) for p in self.SHELL_PATTERNS]
        self.sql_comment_regex = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in self.SQL_COMMENT_PATTERNS]

    def escape_command_input(self, text: str) -> str:
        # Basic escaping to prevent command execution
        return text.replace(";", "").replace("&", "").replace("|", "").replace("$", "")

    def analyze_transcription(self, text: str) -> dict:
        """
        Analyzes transcribed text.
        Returns a dict:
          - is_threat_detected (bool)
          - threat_type (str | None)
          - sanitized_text (str)
        """
        if not text:
            return {"is_threat_detected": False, "threat_type": None, "sanitized_text": ""}

        normalized_text = text.strip()

        # Remove SQL comments
        for regex in self.sql_comment_regex:
            normalized_text = regex.sub("", normalized_text)

        # 1. Check SQL injection
        for regex in self.sql_regex:
            if regex.search(normalized_text):
                return {
                    "is_threat_detected": True,
                    "threat_type": "SQL_INJECTION",
                    "sanitized_text": "[REDACTED SQL CONTENT]"
                }

        # 2. Check Shell Injection
        for regex in self.shell_regex:
            if regex.search(normalized_text):
                return {
                    "is_threat_detected": True,
                    "threat_type": "SHELL_INJECTION",
                    "sanitized_text": "[REDACTED SHELL CONTENT]"
                }

        # Escape command inputs
        escaped_text = self.escape_command_input(normalized_text)

        return {
            "is_threat_detected": False,
            "threat_type": None,
            "sanitized_text": escaped_text
        }