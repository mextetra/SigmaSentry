"""
sigmasentry/api/models.py
-------------------------
Pydantic models for the FastAPI gateway.
"""

from typing import List, Optional
from pydantic import BaseModel, Field

class AttackConfig(BaseModel):
    method: str = Field(default="ultrasonic_noise", description="Attack method: ultrasonic_noise, psychoacoustic, fgsm")
    intensity: float = Field(default=0.3, ge=0.0, le=1.0, description="Attack intensity (0.0 to 1.0)")

class DefenseConfig(BaseModel):
    apply_bandpass: bool = True
    apply_downsample: bool = True
    apply_phase_randomize: bool = True

class AnalyzeRequest(BaseModel):
    # Note: Audio will be uploaded as a file, so this is just for config if needed as form data
    attack_config: AttackConfig = Field(default_factory=AttackConfig)
    defense_config: DefenseConfig = Field(default_factory=DefenseConfig)
    run_eval: bool = Field(default=True, description="Whether to run Whisper evaluation")

class SegmentData(BaseModel):
    start: float
    end: float
    text: str

class TranscriptData(BaseModel):
    text: str
    segments: List[SegmentData] = Field(default_factory=list)

class AnalyzeResponse(BaseModel):
    report_id: str
    timestamp: str
    audio_duration_s: float
    
    clean_transcript: str
    attacked_transcript: str
    defended_transcript: str
    
    attack_wer: float
    defense_wer: float
    defense_recovery_pct: float
    
    attack_type: str
    attack_intensity: float
    attack_snr_db: float
    defenses_applied: List[str]
    
    verdict: str
    verdict_reason: str
    total_time_s: float
    advisor_recommendation: Optional[str] = None
    spectrogram_img: Optional[str] = None
    clean_audio_url: Optional[str] = None
    attacked_audio_url: Optional[str] = None
    defended_audio_url: Optional[str] = None
    ultrasonic_detection: Optional[dict] = None
    sanitizer_result: Optional[dict] = None
    redacted_audio_url: Optional[str] = None
    redacted_transcript: Optional[str] = None



