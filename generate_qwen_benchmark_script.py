import urllib.request
import json
from pathlib import Path

def generate_benchmark_code():
    prompt = """Write a Python script named `scripts/batch_benchmark.py` that does the following:
1. Scans the directory `assets/recordings/sliced` for WAV files.
2. For each file, loads the audio and runs the full pipeline:
   - Instantiate `AudioAttacker(sample_rate=16000, intensity=0.3)`. Apply the 'ultrasonic_noise' attack.
   - Instantiate `AudioDefender(sample_rate=16000, phase_noise_level=0.15)`. Apply the `full_pipeline` defense.
   - Instantiate `SentryEvaluator(model_size='base')` and run the `evaluate` method.
3. Keep track of all SentryReport outcomes.
4. Print a summary of the batch run using a `rich.table.Table` showing:
   - File Name (e.g. command_01.wav)
   - Clean Transcription
   - Attacked Transcription
   - Defended Transcription
   - Attack WER
   - Defense WER
   - Verdict (styled green for SECURE, yellow for DEGRADED, red for COMPROMISED)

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

    print("Querying Qwen to generate scripts/batch_benchmark.py...")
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
                
            out_file = Path("scripts/batch_benchmark.py")
            out_file.parent.mkdir(exist_ok=True)
            out_file.write_text(code.strip() + "\n")
            print("Successfully saved generated code to scripts/batch_benchmark.py")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    generate_benchmark_code()
