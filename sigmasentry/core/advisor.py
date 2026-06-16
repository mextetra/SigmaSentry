"""
sigmasentry/core/advisor.py
--------------------------
Generates brief AI security advisory recommendations using your local Qwen model.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Optional

logger = logging.getLogger(__name__)

def query_qwen_advisory(
    attack_type: str,
    attack_intensity: float,
    attack_snr_db: float,
    defenses_applied: list[str],
    verdict: str,
    model_name: str = "qwen2.5-coder:14b"
) -> str:
    """
    Queries the local Qwen model to get a brief (2-3 sentences) security recommendation
    based on the threat analysis and final verdict.
    """
    prompt = f"""You are an AI Audio Security consultant.
Analyse this threat assessment:
- Attack Type: {attack_type}
- Attack Intensity: {attack_intensity:.0%}
- Attack Signal-to-Noise Ratio (SNR): {attack_snr_db:.1f} dB
- Defenses Applied: {', '.join(defenses_applied)}
- Verdict: {verdict}

Provide a very brief recommendation (2 to 3 sentences maximum) detailing how to harden the speech recognition system against this threat. 
Do not include any greeting, preamble, or formatting. Output only the plain text.
"""

    data = {
        "model": model_name,
        "prompt": prompt,
        "stream": False
    }

    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )
        with urllib.request.urlopen(req, timeout=5.0) as response:
            result = json.loads(response.read().decode('utf-8'))
            recommendation = result.get("response", "").strip()
            return recommendation
    except Exception as e:
        logger.warning("Failed to contact local Qwen model for recommendation: %s", e)
        # Fallback static advice
        if verdict == "SECURE":
            return "The current defense configuration successfully mitigated the attack. Continue monitoring signal levels and maintain standard bandpass filters."
        else:
            return f"Warning: The speech recognition system remains compromised or degraded. Consider increasing the intensity of the DSP defenses (e.g. higher phase noise or more aggressive downsampling) to neutralize the {attack_type} attack."
