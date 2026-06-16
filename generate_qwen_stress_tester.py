import urllib.request
import json
from pathlib import Path

def generate_stress_tester_code():
    prompt = """Write a Python script named `scripts/stress_tester.py` that does the following:
1. Implements 5 DSP stress-test modulators for testing Automatic Speech Recognition (ASR):
   - `simulate_reverb(audio, delay_samples=[800, 1600, 2400], decay=[0.5, 0.25, 0.1])`: Convolve audio with a simple multi-tap decay echo filter to simulate room reverb.
   - `simulate_voice_bleed(audio, background_audio, bleed_ratio=0.25)`: Mix primary audio with a second background voice track at lower volume.
   - `simulate_pitch_speed(audio, rate=1.2)`: Resample the signal using `scipy.signal.resample_poly` to simulate talking faster.
   - `simulate_clipping(audio, threshold=0.2)`: Hard-clip values to [-threshold, threshold] and then re-normalize to simulate microphone amplifier clipping/overload.
   - `simulate_band_scramble(audio, sample_rate)`: Apply a 4th-order Butterworth band-stop filter (`scipy.signal.butter`) between 1000Hz and 3000Hz to scramble the critical speech band.
2. The main script execution should:
   - Load `assets/recordings/sliced/command_01.wav` as the primary clean voice.
   - Load `assets/recordings/sliced/command_02.wav` as the background voice for the voice bleed test.
   - For each of the 5 stress tests, generate the modified signal, run it through the Whisper `base` evaluator (`SentryEvaluator` from `sigmasentry.core.evaluator`), and record the transcription, WER, and verdict.
3. Output the comparative results in a clean, formatted terminal table using `rich.table.Table` showing:
   - Stress Test Mode
   - Resulting Transcription
   - WER
   - Verdict (styled color matching verdict status)

Provide ONLY the valid Python code for this script. Do not include markdown code block formatting (such as ```python) or explanations.
"""

    data = {
        "model": "qwen2.5-coder:14b",
        "prompt": prompt,
        "stream": False
    }

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(data).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )

    print("Querying Qwen to generate scripts/stress_tester.py...")
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            code = result.get("response", "").strip()
            
            # Strip markdown if present
            if code.startswith("```python"):
                code = code[9:]
            if code.startswith("```"):
                code = code[3:]
            if code.endswith("```"):
                code = code[:-3]
                
            out_file = Path("scripts/stress_tester.py")
            out_file.parent.mkdir(exist_ok=True)
            out_file.write_text(code.strip() + "\n")
            print("Successfully saved generated code to scripts/stress_tester.py")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    generate_stress_tester_code()
