#!/usr/bin/env python3
"""
scripts/batch_benchmark.py
--------------------------
Runs batch evaluation over all sliced WAV recordings in assets/recordings/sliced/
using the Whisper model, reporting WER and verdicts.
"""

import os
from pathlib import Path
import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table

from sigmasentry.core.attacker import AudioAttacker
from sigmasentry.core.defender import AudioDefender
from sigmasentry.core.evaluator import SentryEvaluator

console = Console()

def load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr

def main():
    table = Table(title="SigmaSentry Voice Commands Batch Benchmark", show_header=True, border_style="cyan")
    table.add_column("File Name", style="bold white")
    table.add_column("Clean Transcription", style="dim white")
    table.add_column("Attacked Transcription", style="red")
    table.add_column("Defended Transcription", style="green")
    table.add_column("Attack WER", justify="right")
    table.add_column("Defense WER", justify="right")
    table.add_column("Verdict", justify="center")

    directory = Path('assets/recordings/sliced')
    if not directory.exists() or not any(directory.glob("*.wav")):
        console.print("[bold red]Error:[/bold red] No sliced audio files found in assets/recordings/sliced/")
        return

    # Sort files naturally
    wav_files = sorted(list(directory.glob("*.wav")), key=lambda x: x.name)

    # Initialize evaluator once to cache the model loading
    evaluator = SentryEvaluator(model_size='base')

    for file_path in wav_files:
        try:
            audio_data, sr = load_audio(file_path)
            
            attacker = AudioAttacker(sample_rate=sr, intensity=0.3)
            attack_result = attacker.attack(audio_data, method='ultrasonic_noise')

            # Tweak: Use 0.15 phase noise level as approved by user
            defender = AudioDefender(sample_rate=sr, phase_noise_level=0.15)
            defense_result = defender.full_pipeline(attack_result.audio)

            report = evaluator.evaluate(
                clean_audio=audio_data, 
                attacked_audio=attack_result.audio, 
                defended_audio=defense_result.audio,
                sample_rate=sr,
                attack_type='ultrasonic_noise',
                attack_intensity=0.3,
                attack_snr_db=attack_result.snr_db,
                defenses_applied=defense_result.defenses_applied
            )

            # Determine color style for row/verdict
            color_style = "green" if report.verdict == "SECURE" else ("yellow" if report.verdict == "DEGRADED" else "red")

            table.add_row(
                file_path.name,
                report.clean_transcript or "[dim](empty)[/dim]",
                report.attacked_transcript or "[dim](empty)[/dim]",
                report.defended_transcript or "[dim](empty)[/dim]",
                f"{report.attack_wer:.1%}",
                f"{report.defense_wer:.1%}",
                f"[{color_style}]{report.verdict}[/{color_style}]"
            )
        except Exception as e:
            table.add_row(
                file_path.name,
                "[red]Error[/red]",
                "",
                "",
                "",
                "",
                f"[bold red]FAIL[/bold red]"
            )
            console.print(f"[bold red]Error processing {file_path.name}:[/bold red] {e}")

    console.print(table)

if __name__ == "__main__":
    main()
