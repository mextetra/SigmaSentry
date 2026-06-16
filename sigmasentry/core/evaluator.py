"""
sigmasentry/core/evaluator.py
-----------------------------
SentryEvaluator — ASR comparison and scoring engine.

Transcribes clean, attacked, and defended audio through OpenAI Whisper,
then computes Word Error Rate (WER) to quantify the attack's impact and
the defense's effectiveness.

Outputs a structured SentryReport with full audit metadata.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    language: str
    inference_time_s: float
    segments: list[dict] = field(default_factory=list)


@dataclass
class SentryReport:
    """
    Full audit report produced by SentryEvaluator.
    Suitable for logging, storage, and business reporting.
    """
    report_id: str
    timestamp: str
    sample_rate: int
    audio_duration_s: float

    # Transcriptions
    clean_transcript: str
    attacked_transcript: str
    defended_transcript: str

    # Scores
    attack_wer: float        # WER of attacked vs clean (higher = worse attack)
    defense_wer: float       # WER of defended vs clean (lower = better defense)
    defense_recovery_pct: float  # how much of the attack damage was recovered

    # Attack / Defense metadata
    attack_type: str
    attack_intensity: float
    attack_snr_db: float
    defenses_applied: list[str]

    # Verdict
    verdict: str             # "SECURE" | "DEGRADED" | "COMPROMISED"
    verdict_reason: str

    # Timing
    total_time_s: float

    raw: dict = field(default_factory=dict)  # raw segment data for deep inspection


class SentryEvaluator:
    """
    Evaluates the effectiveness of adversarial attacks and DSP defenses
    using Whisper ASR as the ground-truth transcription oracle.

    Parameters
    ----------
    model_size : str
        Whisper model size. "tiny" is recommended for local iteration.
        Options: "tiny", "base", "small", "medium", "large"
    device : str
        "cpu" or "cuda"
    language : str | None
        Force a language (e.g. "en"). None = auto-detect.
    wer_threshold_attack : float
        WER above which the attack is considered "effective" (default 0.3 = 30%).
    wer_threshold_defense : float
        WER below which the defense is considered "successful" (default 0.15 = 15%).
    """

    def __init__(
        self,
        model_size: str = "tiny",
        device: str = "cpu",
        language: Optional[str] = "en",
        wer_threshold_attack: float = 0.30,
        wer_threshold_defense: float = 0.15,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.language = language
        self.wer_threshold_attack = wer_threshold_attack
        self.wer_threshold_defense = wer_threshold_defense
        self._model = None  # lazy-loaded

    def _load_model(self):
        """Lazy-load Whisper on first use."""
        if self._model is None:
            logger.info("Loading Whisper model: %s on %s ...", self.model_size, self.device)
            import whisper
            self._model = whisper.load_model(self.model_size, device=self.device)
            logger.info("Whisper model loaded.")
        return self._model

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> TranscriptionResult:
        """
        Transcribe a numpy audio array using Whisper.
        Whisper expects float32 at 16kHz.
        """
        if audio is None or len(audio) == 0:
            raise ValueError("Audio array cannot be empty")
        import whisper

        model = self._load_model()

        # Resample to 16kHz if needed
        if sample_rate != 16_000:
            from scipy.signal import resample_poly
            from math import gcd
            common = gcd(sample_rate, 16_000)
            audio = resample_poly(audio, 16_000 // common, sample_rate // common).astype(np.float32)

        # Whisper expects float32 in [-1, 1]
        audio = audio.astype(np.float32)
        peak = np.max(np.abs(audio))
        if peak > 1.0:
            audio /= peak

        # Pad / trim to 30s
        audio = whisper.pad_or_trim(audio)

        t0 = time.perf_counter()
        result = model.transcribe(
            audio,
            language=self.language,
            fp16=False,
            verbose=False,
        )
        elapsed = time.perf_counter() - t0

        return TranscriptionResult(
            text=result["text"].strip(),
            language=result.get("language", "unknown"),
            inference_time_s=round(elapsed, 3),
            segments=result.get("segments", []),
        )

    def evaluate(
        self,
        clean_audio: np.ndarray,
        attacked_audio: np.ndarray,
        defended_audio: np.ndarray,
        sample_rate: int,
        attack_type: str = "unknown",
        attack_intensity: float = 0.0,
        attack_snr_db: float = 0.0,
        defenses_applied: Optional[list[str]] = None,
    ) -> SentryReport:
        """
        Run the full evaluation pipeline and return a SentryReport.
        """
        t_start = time.perf_counter()
        defenses_applied = defenses_applied or []
        duration_s = len(clean_audio) / sample_rate

        logger.info("Transcribing clean audio...")
        clean_result = self.transcribe(clean_audio, sample_rate)

        logger.info("Transcribing attacked audio...")
        attacked_result = self.transcribe(attacked_audio, sample_rate)

        logger.info("Transcribing defended audio...")
        defended_result = self.transcribe(defended_audio, sample_rate)

        # Compute WER
        attack_wer = self._wer(clean_result.text, attacked_result.text)
        defense_wer = self._wer(clean_result.text, defended_result.text)

        # Recovery %: how much of the attack-induced error was recovered
        if attack_wer > 0:
            recovery = max(0.0, (attack_wer - defense_wer) / attack_wer) * 100
        else:
            recovery = 100.0

        # Verdict
        verdict, reason = self._verdict(attack_wer, defense_wer)

        total_time = round(time.perf_counter() - t_start, 3)

        report = SentryReport(
            report_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            sample_rate=sample_rate,
            audio_duration_s=round(duration_s, 3),
            clean_transcript=clean_result.text,
            attacked_transcript=attacked_result.text,
            defended_transcript=defended_result.text,
            attack_wer=round(attack_wer, 4),
            defense_wer=round(defense_wer, 4),
            defense_recovery_pct=round(recovery, 2),
            attack_type=attack_type,
            attack_intensity=attack_intensity,
            attack_snr_db=round(attack_snr_db, 2),
            defenses_applied=defenses_applied,
            verdict=verdict,
            verdict_reason=reason,
            total_time_s=total_time,
            raw={
                "clean_segments": clean_result.segments,
                "attacked_segments": attacked_result.segments,
                "defended_segments": defended_result.segments,
            },
        )
        logger.info("Evaluation complete | verdict=%s | recovery=%.1f%%", verdict, recovery)
        return report

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _wer(reference: str, hypothesis: str) -> float:
        """Word Error Rate — insertion/deletion/substitution per reference word."""
        try:
            from jiwer import wer
            return float(wer(reference, hypothesis))
        except ImportError:
            # Fallback: simple token-level comparison
            ref_words = reference.lower().split()
            hyp_words = hypothesis.lower().split()
            if not ref_words:
                return 0.0 if not hyp_words else 1.0
            errors = sum(r != h for r, h in zip(ref_words, hyp_words))
            errors += abs(len(ref_words) - len(hyp_words))
            return min(errors / len(ref_words), 1.0)

    def _verdict(self, attack_wer: float, defense_wer: float) -> tuple[str, str]:
        """Determine system verdict based on WER thresholds."""
        if defense_wer <= self.wer_threshold_defense:
            return ("SECURE",
                    f"Defense WER {defense_wer:.1%} ≤ threshold {self.wer_threshold_defense:.1%}. "
                    f"System hardened successfully.")
        elif defense_wer < attack_wer:
            return ("DEGRADED",
                    f"Defense partially recovered. WER reduced from {attack_wer:.1%} → {defense_wer:.1%} "
                    f"but still above threshold {self.wer_threshold_defense:.1%}.")
        else:
            return ("COMPROMISED",
                    f"Defense WER {defense_wer:.1%} ≥ attack WER {attack_wer:.1%}. "
                    f"Defense did not improve transcription quality.")
