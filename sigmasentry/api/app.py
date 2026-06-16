"""
sigmasentry/api/app.py
----------------------
FastAPI application factory.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sigmasentry.api.routes import router
from sigmasentry.api.middleware import AuditLoggingMiddleware

def generate_synthetic_assets():
    import numpy as np
    import soundfile as sf
    from pathlib import Path
    
    sliced_dir = Path("assets/recordings/sliced")
    sliced_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate synthetic demo commands if empty
    if not list(sliced_dir.glob("*.wav")):
        sr = 16000
        duration = 2.5
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        
        # 1. Sweep command (simulating frequency dynamic change)
        f_sweep = np.linspace(300, 3000, len(t))
        sweep = 0.4 * np.sin(2 * np.pi * f_sweep * t)
        sf.write(str(sliced_dir / "synthetic_sweep_command.wav"), sweep.astype(np.float32), sr)
        
        # 2. Multi-tone command (simulating spoken voice formant frequencies)
        multi = 0.3 * np.sin(2 * np.pi * 350 * t) + 0.25 * np.sin(2 * np.pi * 700 * t) + 0.15 * np.sin(2 * np.pi * 1050 * t)
        sf.write(str(sliced_dir / "synthetic_formant_command.wav"), multi.astype(np.float32), sr)

def create_app() -> FastAPI:
    # Generate test assets if needed
    generate_synthetic_assets()

    app = FastAPI(

        title="SigmaSentry API",
        description="Audio AI Red-Teaming and Hardening Framework Gateway",
        version="0.1.0"
    )

    # Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(AuditLoggingMiddleware)

    # Routes
    app.include_router(router)

    # Mount static files for Web GUI
    from fastapi.staticfiles import StaticFiles
    import os
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    os.makedirs(static_dir, exist_ok=True)
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

    return app

