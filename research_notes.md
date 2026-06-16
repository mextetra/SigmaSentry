# Research Notes: Ultrasonic Adversarial Command Injections (DolphinAttack & SurfingAttack)

This document outlines the core concepts, mathematical models, and hardware vulnerabilities associated with high-frequency/ultrasonic adversarial audio injections targeting Automatic Speech Recognition (ASR) systems.

---

## 1. Core Vulnerability: Microphone Hardware Non-Linearity

Modern speech recognition systems (e.g., Siri, Alexa, Google Assistant) are designed to process audible speech. However, the hardware capturing this sound—specifically the MEMS (Micro-Electro-Mechanical Systems) microphone diaphragm and pre-amplifier circuit—possesses a physical limitation: **non-linearity**.

When exposed to high-frequency (ultrasonic) acoustic signals, the microphone output is not a perfect linear representation of the input. Instead, the signal is squared inside the hardware pre-amplifier:

$$s_{out}(t) = A \cdot s_{in}(t) + B \cdot s_{in}(t)^2 + C \cdot s_{in}(t)^3 + \dots$$

The quadratic term ($s_{in}(t)^2$) acts as a physical demodulator. If an attacker modulates an audible command onto an ultrasonic carrier wave, the hardware itself strips the carrier wave and reconstructs the audible command directly into the system's analog-to-digital converter (ADC), completely bypassing human hearing.

---

## 2. Mathematical Representation of the Attack

### Over-the-Air AM Modulation (Physical Injection)
To transmit an inaudible command through the air or a solid medium, the voice command signal $m(t)$ (normalized between $[-1, 1]$) is modulated onto an ultrasonic carrier frequency $f_c$ (typically $25\text{ kHz}$ to $40\text{ kHz}$):

$$s(t) = A_c \cdot \big(1 + m(t)\big) \cdot \cos(2\pi f_c t)$$

Where:
*   $s(t)$ is the resulting modulated signal played by the transducer.
*   $A_c$ is the amplitude of the carrier wave.
*   $m(t)$ is the baseband voice command signal.
*   $f_c$ is the carrier frequency.

When squared by the microphone's non-linear pre-amplifier:

$$s(t)^2 = \frac{A_c^2 \big(1 + m(t)\big)^2}{2} + \frac{A_c^2 \big(1 + m(t)\big)^2 \cos(4\pi f_c t)}{2}$$

The high-frequency term ($\cos(4\pi f_c t)$) is filtered out by the microphone's physical low-pass constraints, leaving the low-frequency component:

$$s_{demod}(t) \propto A_c^2 \big(1 + 2m(t) + m(t)^2\big)$$

The term $2m(t)$ is the recovered, clear voice command.

### Digital-Domain Simulation (Direct Injection)
For digital-domain robustness testing where over-the-air transmission is not used, high-frequency noise is injected directly into a digital audio file:

$$s'(t) = s(t) + \epsilon \cdot \sin(2\pi f_h t)$$

Where:
*   $s(t)$ is the original audio signal.
*   $\epsilon$ is the perturbation strength.
*   $f_h$ is the high-frequency components (e.g., $18\text{ kHz}$ to $20\text{ kHz}$, near the Nyquist frequency of a $16\text{ kHz}$ system).

---

## 3. Notable Case Studies

1.  **DolphinAttack (2017)**: Demonstrated that AM-modulated commands played over the air could activate and control mobile phones, smart speakers, and vehicle navigation systems silently.
2.  **SurfingAttack (2020)**: Demonstrated that ultrasonic guided waves could be transmitted through solid materials (like tables) to target phones lying flat on the surface, increasing range and bypassing air attenuation.
3.  **LightCommands (2019)**: Demonstrated that laser light focused onto microphone ports could introduce heat fluctuations that mimic acoustic pressure waves (photoacoustic effect), allowing voice commands to be injected from up to $110\text{ meters}$ away.

---

## 4. Evaluation and Defenses

*   **WER (Word Error Rate)**: Used to measure transcription degradation when the attack is active.
*   **Bandpass Filter**: Stripping frequencies above the human voice limit ($>8\text{ kHz}$) from the digital signal path.
*   **Downsampling/Resampling**: Downsampling audio to a lower rate (e.g., $8\text{ kHz}$) destroys high-frequency adversarial components above the Nyquist limit before they reach the model.
