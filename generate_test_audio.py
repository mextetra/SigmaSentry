"""
generate_test_audio.py
-----------------------
Generates a synthetic test WAV file for SigmaSentry local testing.
Produces a 5-second clip with speech-frequency content (not silence).
Saved to: tests/sample_audio.wav
"""

import numpy as np
import soundfile as sf
from pathlib import Path

SR = 16_000
DURATION = 5.0
N = int(SR * DURATION)
t = np.linspace(0, DURATION, N, endpoint=False)

# Simulate a voiced utterance using a harmonic series (like a vowel)
# Fundamental F0 ~150 Hz with harmonics up to 4kHz (human speech range)
f0 = 150.0
audio = np.zeros(N, dtype=np.float32)

# Voiced harmonics (simulate "aah" vowel formants)
formants = [
    (f0, 1.00),     # fundamental
    (f0 * 2, 0.70),
    (f0 * 3, 0.50),
    (f0 * 4, 0.35),
    (f0 * 5, 0.25),
    (800, 0.60),    # F1 formant ~800Hz
    (1200, 0.45),   # F2 formant ~1200Hz
    (2500, 0.20),   # F3 formant ~2500Hz
]

for freq, amp in formants:
    audio += amp * np.sin(2 * np.pi * freq * t)

# Apply a slow amplitude envelope (natural speech rhythm)
envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.8 * t)  # ~0.8Hz modulation
audio *= envelope.astype(np.float32)

# Normalise to -6 dBFS (not clipping)
peak = np.max(np.abs(audio))
audio = (audio / peak * 0.5).astype(np.float32)

# Save
out = Path("tests/sample_audio.wav")
sf.write(str(out), audio, SR)
print(f"✓ Test audio saved → {out}  ({DURATION}s @ {SR}Hz)")
print(f"  Peak: {np.max(np.abs(audio)):.4f}  RMS: {np.sqrt(np.mean(audio**2)):.4f}")
