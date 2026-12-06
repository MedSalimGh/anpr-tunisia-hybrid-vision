"""Exécute le pipeline Architecture 2 sur la 2e minute complète (1:00-2:00) de la vidéo."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from ultralytics import YOLO

from arch2_pipeline.config import DEFAULT_PLATE_MODEL, DEFAULT_VEHICLE_MODEL, PROJECT_ROOT, PipelineConfig
from arch2_pipeline.pipeline_runner import run_video_pipeline
from arch2_pipeline.stage5_ocr_validator import get_paddle_recognizer


def main():
    video_path = PROJECT_ROOT / "data" / "videos" / "Le plus grand car meet de Tunisie – Mafia Street Meet 2025 Voitures rares & sensations fortes🇹🇳🔥.mp4"
    if not video_path.exists():
        video_path = PROJECT_ROOT / "Le plus grand car meet de Tunisie – Mafia Street Meet 2025 Voitures rares & sensations fortes🇹🇳🔥.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Vidéo introuvable : {video_path}")

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "arch2_minute2_1m00_2m00.mp4"

    device = 0 if torch.cuda.is_available() else "cpu"
    veh_model = YOLO(DEFAULT_VEHICLE_MODEL)
    plate_model = YOLO(DEFAULT_PLATE_MODEL)
    get_paddle_recognizer()

    # Segment 1:00 à 2:00 (start_sec=60.0, duration_sec=60.0)
    # frame_stride=2 sur une source 60 FPS -> 1 800 trames à 30 FPS (durée exacte 60,0 s)
    summary = run_video_pipeline(
        input_video=str(video_path),
        vehicle_model=veh_model,
        plate_model=plate_model,
        output_video=str(out_video),
        cfg=PipelineConfig(),
        start_sec=60.0,
        duration_sec=60.0,
        frame_stride=2,
        device=device,
    )

    summary["device_used"] = str(device)
    summary_path = out_dir / "arch2_minute2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
