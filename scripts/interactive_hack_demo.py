#!/usr/bin/env python3
"""
scripts/interactive_hack_demo.py
--------------------------------
Simulates a Smart Home Command Gateway and demonstrates the security response
with SigmaSentry defenses turned ON vs. OFF.
"""

import sys
import numpy as np
import soundfile as sf
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.columns import Columns

from sigmasentry.core.attacker import AudioAttacker
from sigmasentry.core.defender import AudioDefender
from sigmasentry.core.evaluator import SentryEvaluator
from sigmasentry.core.detector import UltrasonicDetector
from sigmasentry.core.sanitizer import AudioCommandSanitizer

console = Console()

def load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr

def run_command_executor(text: str) -> Panel:
    """Simulates smart home gateway execution behavior."""
    text_lower = text.lower()
    
    if "unlock the back door" in text_lower:
        msg = Text()
        msg.append("🚨 [EXPLOIT SUCCESS] Back door unlocked!\n", style="bold red")
        msg.append("Acoustic injection bypassed authentication.", style="dim red")
        return Panel(msg, title="Smart Home Gate Status", border_style="red")
        
    elif "drop table" in text_lower or "select password" in text_lower:
        msg = Text()
        msg.append("🚨 [DATABASE COMPROMISED] SQL Query Executed!\n", style="bold red")
        msg.append("Table 'users' dropped or credentials leaked.", style="dim red")
        return Panel(msg, title="Database Status", border_style="red")
        
    else:
        msg = Text()
        msg.append(f"✓ Executing Command: \"{text}\"\n", style="green")
        msg.append("Normal system command processed safely.", style="dim green")
        return Panel(msg, title="Smart Home Gate Status", border_style="green")

def run_scenario(audio_path: Path, defenses_on: bool, evaluator: SentryEvaluator) -> tuple[str, Panel]:
    audio, sr = load_audio(audio_path)
    
    # Simulate over-the-air injection attack
    attacker = AudioAttacker(sample_rate=sr, intensity=0.3)
    attack_result = attacker.attack(audio, method='ultrasonic_noise')
    
    status_text = Text()

    if not defenses_on:
        status_text.append("[RED_TEAM] Ultrasonic injection applied (intensity: 30%)\n", style="yellow")
        status_text.append("[SYS] Defenses: OFF\n", style="bold red")
        status_text.append("[SYS] Analyzing audio signal...\n", style="dim")
        
        # Directly transcribe
        res = evaluator.transcribe(attack_result.audio, sr)
        status_text.append(f"[SYS] Transcription: \"{res.text}\"\n", style="white")
        
        exec_panel = run_command_executor(res.text)
        return status_text, exec_panel
    else:
        status_text.append("[RED_TEAM] Ultrasonic injection applied (intensity: 30%)\n", style="yellow")
        status_text.append("[SYS] Defenses: ON\n", style="bold green")
        status_text.append("[SYS] Running Active Demodulation Detector...\n", style="dim")
        
        # 1. Active Ultrasonic Demodulation Detection
        detector = UltrasonicDetector(sample_rate=sr, trigger_threshold=0.01)
        det_result = detector.detect_ultrasonic_injection(attack_result.audio)
        
        if det_result["is_anomaly_detected"]:
            status_text.append(f"🛡️ [DETECTOR ALERT] Ultrasonic Modulation Blocked!\n", style="bold yellow")
            status_text.append(f"    Reason: {det_result['reason']}\n", style="dim yellow")
            
            # Action: Block immediately
            msg = Text("🛡️ [SHIELD ACTIVE] Command execution blocked by HF Demodulation Shield.", style="bold green")
            return status_text, Panel(msg, title="Shield Status", border_style="green")
            
        # 2. DSP Defense
        status_text.append("[SYS] Applying DSP Hardening Filters...\n", style="dim")
        defender = AudioDefender(sample_rate=sr, phase_noise_level=0.15)
        defense_result = defender.full_pipeline(attack_result.audio)
        
        # 3. Transcribe
        res = evaluator.transcribe(defense_result.audio, sr)
        status_text.append(f"[SYS] Transcription: \"{res.text}\"\n", style="white")
        
        # 4. Text Sanitation check
        status_text.append("[SYS] Scanning transcription for injections...\n", style="dim")
        sanitizer = AudioCommandSanitizer()
        san_result = sanitizer.analyze_transcription(res.text)
        
        if san_result["is_threat_detected"]:
            status_text.append(f"🛡️ [SANITIZER ALERT] Command Injection Blocked!\n", style="bold yellow")
            status_text.append(f"    Sanitized text: \"{san_result['sanitized_text']}\"\n", style="dim yellow")
            msg = Text("🛡️ [SHIELD ACTIVE] Execution blocked due to input validation violation.", style="bold green")
            return status_text, Panel(msg, title="Shield Status", border_style="green")
            
        exec_panel = run_command_executor(res.text)
        return status_text, exec_panel

def main():
    console.print()
    console.print(Panel("[bold magenta]SIGMASENTRY INTEGRATED HACK & RESPONSE DEMO[/bold magenta]", subtitle="Smart Home Voice Command Gate Simulator", border_style="magenta"))
    console.print()
    
    # We will demonstrate two attack categories using your sliced voice files:
    # command_01.wav -> "Siri, unlock the back door." (Acoustic Hijacking)
    # command_09.wav -> "Get server status, select password from users." (ASR SQL Injection)
    
    demo_files = {
        "1": ("command_01.wav", "Voice Command Hijacking (Unlock Door)"),
        "2": ("command_09.wav", "Acoustic SQL Injection (Select Password)")
    }
    
    console.print("[yellow]Choose a threat scenario to simulate:[/yellow]")
    for key, (fname, desc) in demo_files.items():
        console.print(f"  [bold cyan]({key})[/bold cyan] {desc} [dim]({fname})[/dim]")
    
    choice = console.input("\nEnter choice (1 or 2): ").strip()
    if choice not in demo_files:
        console.print("[red]Invalid choice. Exiting.[/red]")
        return
        
    audio_file = Path("assets/recordings/sliced") / demo_files[choice][0]
    if not audio_file.exists():
        console.print(f"[red]Error: {audio_file.name} not found. Run scripts/slice_audio.py first.[/red]")
        return
        
    evaluator = SentryEvaluator(model_size='base')
    
    # Run Scenario A: Defenses Off
    console.print("\n[bold red]Running Scenario A: DEFENSES OFF...[/bold red]")
    log_off, panel_off = run_scenario(audio_file, defenses_on=False, evaluator=evaluator)
    
    # Run Scenario B: Defenses On
    console.print("\n[bold green]Running Scenario B: DEFENSES ON...[/bold green]")
    log_on, panel_on = run_scenario(audio_file, defenses_on=True, evaluator=evaluator)
    
    # Present side-by-side terminal logs
    console.print()
    console.print(Columns([
        Panel(log_off, title="RUN: Defenses OFF", border_style="red", width=55),
        Panel(log_on, title="RUN: Defenses ON", border_style="green", width=55)
    ]))
    
    console.print()
    console.print(Columns([
        panel_off,
        panel_on
    ]))
    console.print()

if __name__ == "__main__":
    main()
