#!/usr/bin/env python3
"""
scripts/slice_audio.py
----------------------
Splits a long recording of voice commands into individual WAV files
by detecting silent gaps.
"""

import sys
from pathlib import Path
import numpy as np
import soundfile as sf

def slice_audio(input_file: Path, output_dir: Path, min_silence_len_s: float = 1.0, threshold_db: float = -40.0):
    # Load audio
    audio, sr = sf.read(str(input_file))
    if audio.ndim > 1:
        audio = audio.mean(axis=1) # Convert to mono

    # Convert threshold from dB to linear amplitude
    threshold = 10 ** (threshold_db / 20)
    
    # Calculate energy in short windows
    window_len = int(0.05 * sr) # 50ms window
    abs_audio = np.abs(audio)
    
    is_speech = abs_audio > threshold
    
    # Simple state machine to find speech segments
    min_silence_samples = int(min_silence_len_s * sr)
    segments = []
    
    in_speech = False
    start_idx = 0
    silence_counter = 0
    
    for i, active in enumerate(is_speech):
        if active:
            if not in_speech:
                in_speech = True
                start_idx = max(0, i - int(0.2 * sr)) # Keep 200ms padding
            silence_counter = 0
        else:
            if in_speech:
                silence_counter += 1
                if silence_counter >= min_silence_samples:
                    in_speech = False
                    end_idx = min(len(audio), i - silence_counter + int(0.2 * sr))
                    segments.append((start_idx, end_idx))
                    silence_counter = 0

    # Handle trailing segment
    if in_speech:
        segments.append((start_idx, len(audio)))

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(segments)} potential segments in {input_file.name}")
    
    saved_count = 0
    for idx, (start, end) in enumerate(segments):
        chunk = audio[start:end]
        # Ignore extremely short noise bursts or clicks (less than 0.8 seconds)
        if len(chunk) < 0.8 * sr:
            continue
            
        saved_count += 1
        out_path = output_dir / f"command_{saved_count:02d}.wav"
        sf.write(str(out_path), chunk, sr)
        print(f"  Saved -> {out_path} ({len(chunk)/sr:.2f}s)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python slice_audio.py <path_to_long_recording.wav> [output_directory]")
        sys.exit(1)
        
    infile = Path(sys.argv[1])
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("assets/recordings/sliced")
    
    slice_audio(infile, outdir)
