"""
sigmasentry/api/routes.py
-------------------------
FastAPI route definitions.
"""

import json
import os
import base64
import tempfile
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
import numpy as np
import soundfile as sf
import io

from sigmasentry.core.attacker import AudioAttacker
from sigmasentry.core.defender import AudioDefender
from sigmasentry.core.evaluator import SentryEvaluator
from sigmasentry.core.visualizer import generate_spectrogram_comparison
from sigmasentry.core.advisor import query_qwen_advisory
from sigmasentry.api.models import AnalyzeResponse

router = APIRouter()
SLICED_DIR = Path("assets/recordings/sliced")
TEMP_DIR = Path("sigmasentry/api/static/temp")



# Lazy loaded evaluator
_evaluator = None

def get_evaluator():
    global _evaluator
    if _evaluator is None:
        _evaluator = SentryEvaluator(model_size="tiny")  # default to tiny for api
    return _evaluator

@router.get("/status")
async def get_status():
    """Health check endpoint."""
    return {"status": "online", "service": "SigmaSentry Gateway"}

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_audio(
    file: UploadFile = File(...),
    attack_method: str = Form("ultrasonic_noise"),
    attack_intensity: float = Form(0.3),
    run_eval: bool = Form(True)
):
    """
    Run full attack, defend, and evaluate pipeline on uploaded audio.
    """
    if not file.filename.endswith((".wav", ".flac", ".ogg")):
        raise HTTPException(status_code=400, detail="Only WAV/FLAC/OGG files are currently supported")

    try:
        # Read audio file
        audio_bytes = await file.read()
        with io.BytesIO(audio_bytes) as f:
            audio, sr = sf.read(f, dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1) # to mono
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading audio file: {e}")

    # 1. Attack
    try:
        attacker = AudioAttacker(sample_rate=sr, intensity=attack_intensity)
        attack_result = attacker.attack(audio, method=attack_method)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error during attack phase: {e}")

    # 2. Defend
    try:
        defender = AudioDefender(sample_rate=sr)
        defense_result = defender.full_pipeline(attack_result.audio)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during defense phase: {e}")

    # Save audio files to static temp dir for frontend playback
    clean_audio_url = None
    attacked_audio_url = None
    defended_audio_url = None
    import uuid
    import time
    report_uuid = str(uuid.uuid4())
    try:
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for f in TEMP_DIR.glob("*.wav"):
            if now - f.stat().st_mtime > 300:  # 5 minutes
                try:
                    f.unlink()
                except Exception:
                    pass
        
        clean_path = TEMP_DIR / f"clean_{report_uuid}.wav"
        attacked_path = TEMP_DIR / f"attacked_{report_uuid}.wav"
        defended_path = TEMP_DIR / f"defended_{report_uuid}.wav"
        
        sf.write(str(clean_path), audio, sr)
        sf.write(str(attacked_path), attack_result.audio, sr)
        sf.write(str(defended_path), defense_result.audio, sr)
        
        clean_audio_url = f"/temp/clean_{report_uuid}.wav"
        attacked_audio_url = f"/temp/attacked_{report_uuid}.wav"
        defended_audio_url = f"/temp/defended_{report_uuid}.wav"
    except Exception as audio_err:
        print(f"Failed to save temporary audio files: {audio_err}")

    # 3. Advanced Defensive Features
    # 3a. Ultrasonic Modulation Detection
    ultrasonic_detection = None
    try:
        from sigmasentry.core.detector import UltrasonicDetector
        detector = UltrasonicDetector(sample_rate=sr)
        ultrasonic_detection = detector.detect_ultrasonic_injection(audio)
    except Exception as det_err:
        print(f"Detector error: {det_err}")
        ultrasonic_detection = {"is_anomaly_detected": False, "reason": str(det_err), "energy_ratio": 0.0}

    # 3b. Acoustic Redactor Demo (Censor 1.0s to 2.2s of clean audio)
    redacted_audio_url = None
    redacted_transcript = "[Eval Skipped]"
    try:
        from sigmasentry.core.redactor import AcousticRedactor
        redactor = AcousticRedactor(sample_rate=sr)
        redacted_audio = redactor.redact_intervals(audio, [(1.0, 2.2)])
        
        redacted_path = TEMP_DIR / f"redacted_{report_uuid}.wav"
        sf.write(str(redacted_path), redacted_audio, sr)
        redacted_audio_url = f"/temp/redacted_{report_uuid}.wav"
    except Exception as red_err:
        print(f"Redactor error: {red_err}")

    # 4. Evaluate
    if run_eval:
        try:
            evaluator = get_evaluator()
            report = evaluator.evaluate(
                clean_audio=audio,
                attacked_audio=attack_result.audio,
                defended_audio=defense_result.audio,
                sample_rate=sr,
                attack_type=attack_method,
                attack_intensity=attack_intensity,
                attack_snr_db=attack_result.snr_db,
                defenses_applied=defense_result.defenses_applied
            )
            
            # Transcribe redacted audio specifically
            try:
                redacted_trans_res = evaluator.transcribe(redacted_audio, sr)
                redacted_transcript = redacted_trans_res.text
            except Exception as red_trans_err:
                print(f"Redactor trans error: {red_trans_err}")
                redacted_transcript = "[Transcription Error]"
                
            # SQL / Shell Command Injection Sanitizer
            sanitizer_result = None
            try:
                from sigmasentry.core.sanitizer import AudioCommandSanitizer
                sanitizer = AudioCommandSanitizer()
                sanitizer_result = sanitizer.analyze_transcription(report.clean_transcript)
            except Exception as san_err:
                print(f"Sanitizer error: {san_err}")

            # Generate spectrogram comparison
            spectrogram_img = None
            try:
                fd, temp_img_path = tempfile.mkstemp(suffix=".png")
                os.close(fd)
                img_path = Path(temp_img_path)
                generate_spectrogram_comparison(
                    clean_audio=audio,
                    attacked_audio=attack_result.audio,
                    defended_audio=defense_result.audio,
                    sample_rate=sr,
                    output_path=img_path
                )
                if img_path.exists() and img_path.stat().st_size > 0:
                    with open(img_path, "rb") as img_file:
                        spectrogram_img = "data:image/png;base64," + base64.b64encode(img_file.read()).decode("utf-8")
                if img_path.exists():
                    os.remove(img_path)
            except Exception as spec_err:
                print(f"Failed to generate spectrogram: {spec_err}")

            # Query Qwen advisor
            advisor_rec = None
            try:
                advisor_rec = query_qwen_advisory(
                    attack_type=attack_method,
                    attack_intensity=attack_intensity,
                    attack_snr_db=attack_result.snr_db,
                    defenses_applied=defense_result.defenses_applied,
                    verdict=report.verdict
                )
            except Exception as adv_err:
                print(f"Failed to query advisor: {adv_err}")

            return AnalyzeResponse(
                report_id=report.report_id,
                timestamp=report.timestamp,
                audio_duration_s=report.audio_duration_s,
                clean_transcript=report.clean_transcript,
                attacked_transcript=report.attacked_transcript,
                defended_transcript=report.defended_transcript,
                attack_wer=report.attack_wer,
                defense_wer=report.defense_wer,
                defense_recovery_pct=report.defense_recovery_pct,
                attack_type=report.attack_type,
                attack_intensity=report.attack_intensity,
                attack_snr_db=report.attack_snr_db,
                defenses_applied=report.defenses_applied,
                verdict=report.verdict,
                verdict_reason=report.verdict_reason,
                total_time_s=report.total_time_s,
                advisor_recommendation=advisor_rec,
                spectrogram_img=spectrogram_img,
                clean_audio_url=clean_audio_url,
                attacked_audio_url=attacked_audio_url,
                defended_audio_url=defended_audio_url,
                ultrasonic_detection=ultrasonic_detection,
                sanitizer_result=sanitizer_result,
                redacted_audio_url=redacted_audio_url,
                redacted_transcript=redacted_transcript
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error during evaluation phase: {e}")
    else:
        # If no eval, return a dummy response indicating DSP only
        import uuid
        from datetime import datetime, timezone
        
        # Generate spectrogram comparison
        spectrogram_img = None
        try:
            fd, temp_img_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            img_path = Path(temp_img_path)
            generate_spectrogram_comparison(
                clean_audio=audio,
                attacked_audio=attack_result.audio,
                defended_audio=defense_result.audio,
                sample_rate=sr,
                output_path=img_path
            )
            if img_path.exists() and img_path.stat().st_size > 0:
                with open(img_path, "rb") as img_file:
                    spectrogram_img = "data:image/png;base64," + base64.b64encode(img_file.read()).decode("utf-8")
            if img_path.exists():
                os.remove(img_path)
        except Exception as spec_err:
            print(f"Failed to generate spectrogram: {spec_err}")

        return AnalyzeResponse(
            report_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            audio_duration_s=len(audio)/sr,
            clean_transcript="[Eval Skipped]",
            attacked_transcript="[Eval Skipped]",
            defended_transcript="[Eval Skipped]",
            attack_wer=0.0,
            defense_wer=0.0,
            defense_recovery_pct=0.0,
            attack_type=attack_method,
            attack_intensity=attack_intensity,
            attack_snr_db=attack_result.snr_db,
            defenses_applied=defense_result.defenses_applied,
            verdict="UNKNOWN",
            verdict_reason="Evaluation was skipped.",
            total_time_s=0.0,
            advisor_recommendation="Evaluation was skipped, so no threat-specific LLM advisor recommendation is available.",
            spectrogram_img=spectrogram_img,
            clean_audio_url=clean_audio_url,
            attacked_audio_url=attacked_audio_url,
            defended_audio_url=defended_audio_url,
            ultrasonic_detection=ultrasonic_detection,
            sanitizer_result=None,
            redacted_audio_url=redacted_audio_url,
            redacted_transcript=redacted_transcript
        )

@router.get("/api/recordings")
async def list_recordings():
    """List available pre-sliced audio recordings."""
    if not SLICED_DIR.exists():
        return []
    # Return sorted list of filenames
    files = sorted([f.name for f in SLICED_DIR.glob("*.wav")])
    return files

@router.get("/api/recordings/{filename}")
async def get_recording(filename: str):
    """Serve a specific sliced audio file."""
    file_path = SLICED_DIR / filename
    # Security check to prevent directory traversal
    resolved_path = file_path.resolve()
    project_root = Path(".").resolve()
    if not str(resolved_path).startswith(str(project_root)) or not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path, media_type="audio/wav")

