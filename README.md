# SigmaSentry

**SigmaSentry** — *The Signal Guardian.* An experimental Audio AI Red-Teaming and Hardening Framework. It is designed to demonstrate how adversarial perturbations can exploit speech recognition pipelines, and how Digital Signal Processing (DSP) techniques can filter and secure inputs before they reach downstream models.

## Project Architecture

```text
SpectraShield/
├── Dockerfile
├── requirements.txt
├── README.md
├── main.py                    # API Entrypoint
├── tests/                     # Verification test suite
└── spectra_shield/
    ├── core/                  # DSP Signal Analysis (Attacker, Defender, Visualizer)
    └── api/                   # FastAPI Gateway (Middleware, NIST Logs, Routes)
```

## Conceptual Threat Model

1. **The Attack:** Adversarial audio samples insert subtle, high-frequency signals into clean recordings. These signals are designed to trick automatic speech recognition (ASR) engines while remaining imperceptible to human ears.
2. **The Defense:** A security gateway preprocesses incoming audio using a combination of bandpass filters, downsampling, and phase randomization to strip out the adversarial signature before passing the audio to the AI model.
