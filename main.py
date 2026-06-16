"""
main.py — SigmaSentry CLI Entrypoint
=====================================
Usage:
    python main.py run --input audio.wav
    python main.py run --input audio.wav --attack ultrasonic_noise --intensity 0.4
    python main.py demo
    python main.py server
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from rich import print as rprint
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich import box

app = typer.Typer(
    name="sigmasentry",
    help="[bold cyan]SigmaSentry[/bold cyan] — Audio AI Red-Teaming & Hardening Framework",
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console()

LOGO = r"""
  ███████╗██╗ ██████╗ ███╗   ███╗ █████╗
  ██╔════╝██║██╔════╝ ████╗ ████║██╔══██╗
  ███████╗██║██║  ███╗██╔████╔██║███████║
  ╚════██║██║██║   ██║██║╚██╔╝██║██╔══██║
  ███████║██║╚██████╔╝██║ ╚═╝ ██║██║  ██║
  ╚══════╝╚═╝ ╚═════╝ ╚═╝     ╚═╝╚═╝  ╚═╝
  ███████╗███████╗███╗   ██╗████████╗██████╗ ██╗   ██╗
  ██╔════╝██╔════╝████╗  ██║╚══██╔══╝██╔══██╗╚██╗ ██╔╝
  ███████╗█████╗  ██╔██╗ ██║   ██║   ██████╔╝ ╚████╔╝
  ╚════██║██╔══╝  ██║╚██╗██║   ██║   ██╔══██╗  ╚██╔╝
  ███████║███████╗██║ ╚████║   ██║   ██║  ██║   ██║
  ╚══════╝╚══════╝╚═╝  ╚═══╝   ╚═╝   ╚═╝  ╚═╝   ╚═╝
"""


def _banner():
    console.print(Panel(
        Text(LOGO, style="bold cyan", justify="center"),
        subtitle="[dim]Audio AI Red-Teaming & Hardening Framework[/dim]",
        border_style="cyan",
        padding=(0, 2),
    ))


def _setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True, markup=True)],
    )


def _load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Load audio file as float32 mono array."""
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def _save_audio(audio: np.ndarray, sr: int, path: Path):
    import soundfile as sf
    sf.write(str(path), audio, sr)


@app.command()
def run(
    input: Path = typer.Option(..., "--input", "-i", help="Path to input WAV file"),
    attack: str = typer.Option("ultrasonic_noise", "--attack", "-a",
                               help="Attack type: ultrasonic_noise | psychoacoustic | fgsm"),
    intensity: float = typer.Option(0.3, "--intensity", help="Attack intensity [0.0–1.0]"),
    output_dir: Path = typer.Option(Path("."), "--output-dir", "-o", help="Directory for output files"),
    model: str = typer.Option("tiny", "--model", "-m", help="Whisper model size"),
    no_eval: bool = typer.Option(False, "--no-eval", help="Skip Whisper evaluation (faster)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    save_audio: bool = typer.Option(False, "--save-audio", help="Save attacked/defended WAV files"),
):
    """
    [bold]Run a full attack → defend → evaluate cycle on an audio file.[/bold]
    """
    _setup_logging(verbose)
    _banner()

    if not input.exists():
        console.print(f"[bold red]✗[/bold red] File not found: {input}")
        raise typer.Exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    from sigmasentry.core.attacker import AudioAttacker
    from sigmasentry.core.defender import AudioDefender

    with Progress(
        SpinnerColumn(style="cyan"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=30, style="cyan", complete_style="bright_cyan"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:

        # ── Load Audio ──────────────────────────────────────────────────
        t = progress.add_task("[cyan]Loading audio...", total=None)
        audio, sr = _load_audio(input)
        duration = len(audio) / sr
        progress.update(t, description=f"[green]✓ Audio loaded[/green] ({duration:.2f}s @ {sr}Hz)")
        progress.stop_task(t)

        # ── Attack ──────────────────────────────────────────────────────
        t2 = progress.add_task(f"[cyan]Attacking ({attack})...", total=None)
        attacker = AudioAttacker(sample_rate=sr, intensity=intensity)
        attack_result = attacker.attack(audio, method=attack)
        progress.update(t2, description=f"[red]⚡ Attack applied[/red] | SNR: {attack_result.snr_db:.1f} dB")
        progress.stop_task(t2)

        # ── Defend ──────────────────────────────────────────────────────
        t3 = progress.add_task("[cyan]Defending (full pipeline)...", total=None)
        defender = AudioDefender(sample_rate=sr)
        defense_result = defender.full_pipeline(attack_result.audio)
        progress.update(t3, description=f"[green]🛡 Defense applied[/green] | Defenses: {', '.join(defense_result.defenses_applied)}")
        progress.stop_task(t3)

        if save_audio:
            _save_audio(attack_result.audio, sr, output_dir / "attacked.wav")
            _save_audio(defense_result.audio, sr, output_dir / "defended.wav")
            progress.print("[dim]Saved attacked.wav and defended.wav[/dim]")

        # ── Evaluate ────────────────────────────────────────────────────
        report = None
        if not no_eval:
            t4 = progress.add_task(f"[cyan]Evaluating with Whisper ({model})...", total=None)
            from sigmasentry.core.evaluator import SentryEvaluator
            evaluator = SentryEvaluator(model_size=model)
            report = evaluator.evaluate(
                clean_audio=audio,
                attacked_audio=attack_result.audio,
                defended_audio=defense_result.audio,
                sample_rate=sr,
                attack_type=attack,
                attack_intensity=intensity,
                attack_snr_db=attack_result.snr_db,
                defenses_applied=defense_result.defenses_applied,
            )
            progress.update(t4, description=f"[green]✓ Evaluation complete[/green]")
            progress.stop_task(t4)

    # ── Print Results ────────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold cyan]SENTRY REPORT[/bold cyan]", style="cyan"))
    console.print()

    if report:
        _print_report(report)

        # Save JSON report
        report_path = output_dir / f"report_{report.report_id[:8]}.json"
        report_dict = {
            k: v for k, v in report.__dict__.items() if k != "raw"
        }
        report_path.write_text(json.dumps(report_dict, indent=2))
        
        # Save Spectrogram comparison illustration
        spec_path = output_dir / f"spectrogram_{report.report_id[:8]}.png"
        from sigmasentry.core.visualizer import generate_spectrogram_comparison
        generate_spectrogram_comparison(
            clean_audio=audio,
            attacked_audio=attack_result.audio,
            defended_audio=defense_result.audio,
            sample_rate=sr,
            output_path=spec_path
        )
        
        console.print(f"\n[dim]Report saved → {report_path}[/dim]")
        console.print(f"[dim]Spectrogram saved → {spec_path}[/dim]")
    else:
        _print_dsp_only(attack_result, defense_result, audio, sr)


@app.command()
def demo():
    """
    [bold]Run SigmaSentry on a built-in synthetic audio sample.[/bold]
    Generates a test tone, attacks it, and defends it.
    """
    _setup_logging(False)
    _banner()

    console.print("[cyan]Generating synthetic test audio (spoken-frequency sine sweep)...[/cyan]")
    sr = 16_000
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Frequency sweep 200Hz → 3000Hz (speech range)
    freq = np.linspace(200, 3000, len(t))
    audio = (0.5 * np.sin(2 * np.pi * freq * t / sr * np.arange(len(t)))).astype(np.float32)

    # Save temp file and run
    tmp = Path("/tmp/sigmasentry_demo.wav")
    import soundfile as sf
    sf.write(str(tmp), audio, sr)

    console.print(f"[dim]Demo audio → {tmp}[/dim]\n")
    typer.echo("")

    # Invoke run programmatically
    from typer.testing import CliRunner
    runner = CliRunner()
    result = runner.invoke(app, ["run", "--input", str(tmp), "--no-eval"])
    console.print(result.output)


@app.command()
def server(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
):
    """
    [bold]Start the SigmaSentry FastAPI gateway.[/bold]
    """
    _banner()
    console.print(f"[cyan]Starting API server at http://{host}:{port}[/cyan]")
    import uvicorn
    from sigmasentry.api.app import create_app
    uvicorn.run(create_app(), host=host, port=port)


# ── Rich report printer ───────────────────────────────────────────────────────

def _print_report(report):
    # Verdict panel
    verdict_colors = {"SECURE": "green", "DEGRADED": "yellow", "COMPROMISED": "red"}
    verdict_icons = {"SECURE": "✅", "DEGRADED": "⚠️", "COMPROMISED": "🚨"}
    color = verdict_colors.get(report.verdict, "white")
    icon = verdict_icons.get(report.verdict, "?")

    console.print(Panel(
        f"[bold {color}]{icon}  {report.verdict}[/bold {color}]\n"
        f"[dim]{report.verdict_reason}[/dim]",
        border_style=color,
        padding=(1, 4),
    ))
    console.print()

    # Transcription table
    t = Table(title="Transcriptions", box=box.ROUNDED, border_style="cyan", show_lines=True)
    t.add_column("State", style="bold", width=12)
    t.add_column("Transcript", style="white")
    t.add_row("[white]Clean[/white]", report.clean_transcript or "[dim](empty)[/dim]")
    t.add_row("[red]Attacked[/red]", report.attacked_transcript or "[dim](empty)[/dim]")
    t.add_row("[green]Defended[/green]", report.defended_transcript or "[dim](empty)[/dim]")
    console.print(t)
    console.print()

    # Metrics table
    m = Table(title="Metrics", box=box.ROUNDED, border_style="cyan")
    m.add_column("Metric", style="bold cyan")
    m.add_column("Value", style="white")
    m.add_row("Attack Type", report.attack_type)
    m.add_row("Attack Intensity", f"{report.attack_intensity:.0%}")
    m.add_row("Attack SNR", f"{report.attack_snr_db:.1f} dB")
    m.add_row("Attack WER", f"[red]{report.attack_wer:.1%}[/red]")
    m.add_row("Defense WER", f"[green]{report.defense_wer:.1%}[/green]")
    m.add_row("Defense Recovery", f"[bold cyan]{report.defense_recovery_pct:.1f}%[/bold cyan]")
    m.add_row("Defenses Applied", " → ".join(report.defenses_applied))
    m.add_row("Audio Duration", f"{report.audio_duration_s:.2f}s")
    m.add_row("Total Time", f"{report.total_time_s:.2f}s")
    m.add_row("Report ID", f"[dim]{report.report_id}[/dim]")
    console.print(m)


def _print_dsp_only(attack_result, defense_result, audio, sr):
    """Print DSP-only results when --no-eval is set."""
    t = Table(title="DSP Results (no ASR)", box=box.ROUNDED, border_style="cyan")
    t.add_column("Stage", style="bold cyan")
    t.add_column("Detail", style="white")
    t.add_row("Input", f"{len(audio)/sr:.2f}s @ {sr}Hz")
    t.add_row("Attack", f"{attack_result.attack_type} | SNR: {attack_result.snr_db:.1f} dB")
    t.add_row("Defenses", " → ".join(defense_result.defenses_applied))
    t.add_row("SNR Improvement", f"{defense_result.snr_improvement_db:.4f}")
    console.print(t)


if __name__ == "__main__":
    app()
