#!/usr/bin/env python3
"""
scripts/benchmark_whisper.py
----------------------------
Benchmarks different local Whisper model sizes (tiny, base)
on transcription speed, accuracy, and loading times.
"""

import time
import sys
import numpy as np
import soundfile as sf
from pathlib import Path
from rich.console import Console
from rich.table import Table

console = Console()

def run_benchmark():
    audio_path = Path("tests/sample_audio.wav")
    if not audio_path.exists():
        console.print(f"[bold red]Error:[/bold red] {audio_path} not found. Run 'python generate_test_audio.py' first.")
        sys.exit(1)
        
    audio, sr = sf.read(str(audio_path))
    duration = len(audio) / sr
    console.print(f"[cyan]Benchmarking Whisper models on audio clip ({duration:.2f}s, {sr}Hz)...[/cyan]\n")

    # Import whisper lazily
    import whisper
    
    models_to_test = ["tiny", "base"]
    results = []

    for model_size in models_to_test:
        console.print(f"[yellow]Loading model '{model_size}'...[/yellow]")
        
        # Measure loading time
        t_load_start = time.perf_counter()
        model = whisper.load_model(model_size, device="cpu")
        load_time = time.perf_counter() - t_load_start
        
        console.print(f"[yellow]Transcribing with '{model_size}'...[/yellow]")
        
        # Warmup
        model.transcribe(whisper.pad_or_trim(audio.astype(np.float32)), fp16=False, language="en")
        
        # Measure inference time
        t_inf_start = time.perf_counter()
        result = model.transcribe(whisper.pad_or_trim(audio.astype(np.float32)), fp16=False, language="en")
        inference_time = time.perf_counter() - t_inf_start
        
        results.append({
            "model": model_size,
            "load_time_s": load_time,
            "inference_time_s": inference_time,
            "transcription": result["text"].strip(),
            "real_time_factor": inference_time / duration
        })
        console.print(f"[green]✓ Completed '{model_size}'[/green]\n")

    # Present results
    table = Table(title="Whisper Performance Benchmark", border_style="cyan")
    table.add_column("Model Size", style="bold yellow")
    table.add_column("Load Time (s)", justify="right")
    table.add_column("Inference Time (s)", justify="right")
    table.add_column("RTF (Real-Time Factor)", justify="right")
    table.add_column("Sample Transcription", style="dim white")
    
    for r in results:
        table.add_row(
            r["model"],
            f"{r['load_time_s']:.2f}s",
            f"{r['inference_time_s']:.2f}s",
            f"{r['real_time_factor']:.3f}x",
            r["transcription"][:50] + "..." if len(r["transcription"]) > 50 else r["transcription"]
        )
        
    console.print(table)
    console.print("\n[dim]* RTF < 1.0 means faster than real-time (lower is better)[/dim]")

if __name__ == "__main__":
    run_benchmark()
