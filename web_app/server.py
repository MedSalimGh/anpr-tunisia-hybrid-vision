"""Serveur FastAPI local pour l'Architecture 2 (Interface Web sans application mobile)."""

from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Optional
import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from arch2_pipeline.config import DEFAULT_PLATE_MODEL, DEFAULT_VEHICLE_MODEL, PipelineConfig
from arch2_pipeline.pipeline_runner import analyze_image, run_video_pipeline

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
OUTPUT_DIR = APP_DIR.parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ANPR Tunisien — Architecture 2", version="1.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

_MODELS: Dict[str, Any] = {"vehicle": None, "plate": None, "device": "cpu"}


def _get_models():
    if _MODELS["vehicle"] is None or _MODELS["plate"] is None:
        import torch
        from ultralytics import YOLO

        device: Any = 0 if torch.cuda.is_available() else "cpu"
        _MODELS["device"] = device
        _MODELS["vehicle"] = YOLO(DEFAULT_VEHICLE_MODEL)
        _MODELS["plate"] = YOLO(DEFAULT_PLATE_MODEL if Path(DEFAULT_PLATE_MODEL).exists() else DEFAULT_VEHICLE_MODEL)
    return _MODELS["vehicle"], _MODELS["plate"], _MODELS["device"]


@app.get("/", response_class=HTMLResponse)
def home():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Interface Web introuvable.")
    return index_file.read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "plate_model_exists": Path(DEFAULT_PLATE_MODEL).exists(),
    }


@app.post("/api/v1/anpr/analyze-image")
async def analyze_image_endpoint(file: UploadFile = File(...)):
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Fichier image invalide ou illisible.")

    veh_model, plate_model, device = _get_models()
    result = analyze_image(
        image_bgr=image,
        vehicle_model=veh_model,
        plate_model=plate_model,
        cfg=PipelineConfig(),
        device=device,
        include_stage_images=True,
    )
    return result


@app.post("/api/v1/anpr/analyze-video")
async def analyze_video_endpoint(
    file: UploadFile = File(...),
    max_frames: int = 300,
):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    out_path = OUTPUT_DIR / f"arch2_{tmp_path.stem}.mp4"
    try:
        veh_model, plate_model, device = _get_models()
        summary = run_video_pipeline(
            input_video=str(tmp_path),
            vehicle_model=veh_model,
            plate_model=plate_model,
            output_video=str(out_path),
            max_frames=max_frames,
            device=device,
        )
        summary["video_url"] = f"/outputs/{out_path.name}"
        return summary
    finally:
        tmp_path.unlink(missing_ok=True)
