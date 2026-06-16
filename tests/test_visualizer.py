import pytest
import numpy as np
from pathlib import Path
from sigmasentry.core.visualizer import generate_spectrogram_comparison

def test_generate_spectrogram_comparison(tmp_path):
    clean = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
    attacked = clean + 0.1 * np.sin(2 * np.pi * 18000 * np.linspace(0, 1, 16000))
    defended = clean.copy()
    
    out_file = tmp_path / "spectrogram.png"
    
    res_path = generate_spectrogram_comparison(
        clean_audio=clean,
        attacked_audio=attacked,
        defended_audio=defended,
        sample_rate=16000,
        output_path=out_file
    )
    
    assert res_path == out_file
    assert out_file.exists()
    assert out_file.stat().st_size > 0
