#!/usr/bin/env python3
"""
scripts/stress_tester.py
------------------------
Applies 5 different acoustic stress tests to your voice recordings
and evaluates their impact on Whisper transcription accuracy (WER).
"""

import sys
import numpy as np
import soundfile as sf
from pathlib import Path
from scipy.signal import butter, sosfilt, resample_poly
from rich.console import Console
from rich.table import Table

from sigmasentry.core.evaluator import SentryEvaluator

console = Console()

def load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr

def simulate_reverb(audio, delay_samples=[800, 1600, 2400], decay=[0.5, 0.25, 0.1]):
    """Convolve audio with decaying echo taps to simulate room reflection."""
    echo = np.zeros_like(audio)
    for d, a in zip(delay_samples, decay):
        if len(audio) > d:
            echo[d:] += audio[:-d] * a
    return np.clip(audio + echo, -1.0, 1.0)

def simulate_voice_bleed(audio, background_audio, bleed_ratio=0.3):
    """Mix primary audio with a second voice track at a lower volume."""
    length = min(len(audio), len(background_audio))
    mixed = audio[:length] + background_audio[:length] * bleed_ratio
    return np.clip(mixed / (1.0 + bleed_ratio), -1.0, 1.0)

def simulate_pitch_speed(audio, rate=1.2):
    """Simulate faster speech using polyphase resampling (speed up by 1.2x)."""
    # 5/6 = 0.833 length -> 1.2x speed
    return resample_poly(audio, 5, 6).astype(np.float32)

def simulate_clipping(audio, threshold=0.1):
    """Hard-clip signals to simulate microphone hardware overload / pre-amp saturation."""
    clipped = np.clip(audio, -threshold, threshold)
    peak = np.max(np.abs(clipped)) or 1e-8
    return (clipped / peak).astype(np.float32)

def simulate_band_scramble(audio, sample_rate):
    """Apply a 4th-order Butterworth band-stop filter between 1kHz and 3kHz."""
    nyquist = sample_rate / 2
    sos = butter(4, [1000 / nyquist, 3000 / nyquist], btype='bandstop', output='sos')
    return sosfilt(sos, audio).astype(np.float32)

def main():
    primary_audio_path = Path('assets/recordings/sliced/command_01.wav')
    background_audio_path = Path('assets/recordings/sliced/command_02.wav')

    if not primary_audio_path.exists() or not background_audio_path.exists():
        console.print("[bold red]Error:[/bold red] Benchmark files command_01.wav and command_02.wav not found in assets/recordings/sliced/")
        return

    primary_audio, sr = load_audio(primary_audio_path)
    background_audio, _ = load_audio(background_audio_path)

    # Initialize evaluator
    evaluator = SentryEvaluator(model_size='base')

    console.print("[cyan]Running 5 DSP stress tests on command_01.wav...[/cyan]\n")

    # Get baseline transcription
    baseline_transcription = evaluator.transcribe(primary_audio, sr).text
    console.print(f"[bold white]Baseline transcription:[/bold white] \"{baseline_transcription}\"\n")

    table = Table(title="ASR DSP Stress Test Comparison", show_header=True, border_style="magenta")
    table.add_column("Stress Test Mode", style="bold yellow")
    table.add_column("Resulting Transcription", style="white")
    table.add_column("WER", justify="right")
    table.add_column("Verdict", justify="center")

    tests = {
        'Reverb Simulation': lambda a: simulate_reverb(a),
        'Voice Bleed (Bleed Ratio 0.3)': lambda a: simulate_voice_bleed(a, background_audio),
        'Time-Stretch (1.2x Speed)': lambda a: simulate_pitch_speed(a),
        'Amp Saturation (0.1 Clipping)': lambda a: simulate_clipping(a),
        'Critical Band Scramble (1k-3k)': lambda a: simulate_band_scramble(a, sr)
    }

    for test_name, func in tests.items():
        try:
            modified_audio = func(primary_audio)
            
            # Transcribe the stressed audio
            result = evaluator.transcribe(modified_audio, sr)
            wer = evaluator._wer(baseline_transcription, result.text)

            # Determine verdict: Let's consider WER <= 15% secure/robust
            if wer <= 0.15:
                verdict = "[green]ROBUST[/green]"
            elif wer <= 0.40:
                verdict = "[yellow]DEGRADED[/yellow]"
            else:
                verdict = "[red]FAILED[/red]"

            table.add_row(
                test_name,
                result.text or "[dim](empty)[/dim]",
                f"{wer:.1%}",
                verdict
            )
        except Exception as e:
            table.add_row(test_name, f"[red]Error: {e}[/red]", "", "[bold red]FAIL[/bold red]")

    console.print(table)

if __name__ == "__main__":
    main()
