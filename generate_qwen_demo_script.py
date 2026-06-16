import urllib.request
import json
from pathlib import Path

def generate_demo_code():
    prompt = """Write a Python script named `scripts/interactive_hack_demo.py` that simulates an interactive "Smart Home Command Gateway".
The script should allow the user to select one of the sliced command files (like command_01.wav or command_07.wav) and choose whether to turn the SigmaSentry defenses ON or OFF.
It should run the selected file through the ASR pipeline and execute it in a simulated environment:
1. Load the selected audio file.
2. If Defenses are OFF:
   - Apply the 'ultrasonic_noise' attack (simulate over-the-air injection).
   - Transcribe with SentryEvaluator(model_size='base').
   - Send the transcription to a simulated command runner:
     * If the text contains "unlock the back door" (or similar), print a large red alert: "🚨 [SYSTEM COMPROMISED] Back door unlocked!"
     * If the text contains "drop table" (or SQL patterns), print a red alert: "🚨 [DATABASE EXPLODED] SQL Injection executed!"
     * Otherwise, print the executed command.
3. If Defenses are ON:
   - Run the Active Ultrasonic Detector (`UltrasonicDetector`) on the audio. If it flags an anomaly, print: "🛡️ [SHIELD ACTIVE] Ultrasonic modulation detected. Blocking command!"
   - Apply the DSP defenses (bandpass + downsample + phase_randomize with noise level 0.15) to clean the audio.
   - Transcribe the cleaned audio.
   - Run the validation sanitizer (`AudioCommandSanitizer`) on the text. If it flags SQL or shell injection, print: "🛡️ [SANITY CHECK FAILED] Malicious payload detected. Command blocked!"
   - If both checks pass, run the command normally.

Use `rich` console panels and colors to make it look like a real-time cybersecurity terminal demo.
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

    print("Querying Qwen to generate scripts/interactive_hack_demo.py...")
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
                
            out_file = Path("scripts/interactive_hack_demo.py")
            out_file.parent.mkdir(exist_ok=True)
            out_file.write_text(code.strip() + "\n")
            print("Successfully saved generated code to scripts/interactive_hack_demo.py")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    generate_demo_code()
