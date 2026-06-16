#!/usr/bin/env python3
"""
qwen_test_generator.py
----------------------
A reusable script to generate pytest unit tests for a target python file
using a local Qwen model served via Ollama. 

It implements strict formatting guidelines to prevent the model from
hallucinating brittle exact floating-point outcomes.
"""

import sys
import json
import argparse
import urllib.request
from pathlib import Path

def generate_test(file_path: Path, output_path: Path, model_name: str):
    if not file_path.exists():
        print(f"Error: Target file {file_path} does not exist.")
        sys.exit(1)

    code = file_path.read_text()
    
    prompt = f"""You are an expert Python testing engineer. 
Write a comprehensive suite of pytest test cases for the following code.

Guidelines:
1. When generating assertions for audio signal calculations, do not hallucinate exact floating-point outcomes. 
   Instead, generate assertions using pytest.approx() with an explicit absolute or relative tolerance (e.g., rel=1e-3).
2. Ensure you test initialization, main execution pathways, and edge cases (empty inputs, out-of-bounds parameters).
3. Do NOT include markdown blocks like ```python or ``` at the start or end of your response. 
4. Output ONLY valid, parseable python code. No explanations.

Code to test:
```python
{code}
```
"""

    data = {
        "model": model_name,
        "prompt": prompt,
        "stream": False
    }

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(data).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )

    print(f"Sending request to Ollama ({model_name}) for {file_path.name}...")
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            test_code = result.get("response", "").strip()
            
            # Clean up markdown if model didn't listen
            if test_code.startswith("```python"):
                test_code = test_code[9:]
            elif test_code.startswith("```"):
                test_code = test_code[3:]
            if test_code.endswith("```"):
                test_code = test_code[:-3]
                
            test_code = test_code.strip()
            
            output_path.parent.mkdir(exist_ok=True, parents=True)
            output_path.write_text(test_code + "\n")
            print(f"Success! Test cases generated and saved to {output_path}")
    except Exception as e:
        print(f"Error communicating with Ollama: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Generate pytest cases using local Qwen model.")
    parser.add_argument("file", type=str, help="Path to Python file to test")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output test file path")
    parser.add_argument("--model", type=str, default="qwen2.5-coder:14b", help="Ollama model name")
    
    args = parser.parse_args()
    
    file_path = Path(args.file)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = file_path.parent.parent / "tests" / f"test_{file_path.name}"
        
    generate_test(file_path, output_path, args.model)

if __name__ == "__main__":
    main()
