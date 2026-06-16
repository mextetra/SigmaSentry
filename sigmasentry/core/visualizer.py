"""
sigmasentry/core/visualizer.py
-----------------------------
Generates visual comparison reports (spectrograms) for audio analysis.
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)

def generate_spectrogram_comparison(
    clean_audio: np.ndarray,
    attacked_audio: np.ndarray,
    defended_audio: np.ndarray,
    sample_rate: int,
    output_path: Path
) -> Path:
    """
    Generate a 3-row stacked spectrogram comparison (Clean vs Attacked vs Defended)
    and save it as a high-quality PNG.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed. Skipping spectrogram generation.")
        return output_path

    logger.info("Generating spectrogram comparison plot at: %s", output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)
    fig.patch.set_facecolor("#121212")  # Modern dark background

    titles = ["Clean Audio", "Attacked Audio (Perturbed)", "Defended Audio (Hardened)"]
    audios = [clean_audio, attacked_audio, defended_audio]
    colors = ["#00FFCC", "#FF3366", "#33CC33"]  # Cyan, Red-Pink, Green

    for idx, (ax, audio, title, color) in enumerate(zip(axes, audios, titles, colors)):
        ax.set_facecolor("#1e1e1e")
        
        # Plot spectrogram
        # NFFT = 512, overlap = 256 for balanced time-frequency resolution
        ax.specgram(
            audio,
            NFFT=512,
            Fs=sample_rate,
            noverlap=256,
            cmap="inferno",  # High contrast scientific colormap
        )
        
        # Styling
        ax.set_title(title, color=color, fontsize=12, fontweight="bold", loc="left", pad=10)
        ax.tick_params(colors="#aaaaaa", labelsize=9)
        ax.grid(True, color="#333333", linestyle="--", alpha=0.5)
        
        # Label Y axis on middle subplot
        if idx == 1:
            ax.set_ylabel("Frequency (Hz)", color="#aaaaaa", fontsize=10, labelpad=10)

    # Label X axis on bottom subplot
    axes[-1].set_xlabel("Time (seconds)", color="#aaaaaa", fontsize=10, labelpad=10)

    # Final layout polishing
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    
    logger.info("Spectrogram comparison successfully saved.")
    return output_path
