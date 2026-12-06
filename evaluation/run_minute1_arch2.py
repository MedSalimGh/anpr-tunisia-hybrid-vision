"""Exécute l'Architecture 2 SOTA améliorée sur la 1re minute complète (0:00-1:00, 1 800 trames)."""

from dataclasses import replace
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from ultralytics import YOLO

from arch2_pipeline.config import DEFAULT_PLATE_MODEL, DEFAULT_VEHICLE_MODEL, PROJECT_ROOT, PipelineConfig
from arch2_pipeline.pipeline_runner import run_video_pipeline
from arch2_pipeline.stage5_ocr_validator import get_ocr_stack


def main():
    video_path = PROJECT_ROOT / "data" / "videos" / "Le plus grand car meet de Tunisie – Mafia Street Meet 2025 Voitures rares & sensations fortes🇹🇳🔥.mp4"
    if not video_path.exists():
        video_path = PROJECT_ROOT / "Le plus grand car meet de Tunisie – Mafia Street Meet 2025 Voitures rares & sensations fortes🇹🇳🔥.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Vidéo introuvable : {video_path}")

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "arch2_minute1_0m00_1m00.mp4"

    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(6)

    veh_model = YOLO(DEFAULT_VEHICLE_MODEL)
    plate_model = YOLO(DEFAULT_PLATE_MODEL)
    get_ocr_stack()

    # Profil Vidéo SOTA équilibré CPU : conserve Zero-DCE++/Retinex ombres, ByteTrack/Kalman,
    # Homographie 4 points, Top-Hat/Polarité, Wiener SR, MFSR, PP-OCRv5_server + arabe v5/v3 et MVCP
    video_cfg = replace(
        PipelineConfig(),
        enable_sahi_vehicles=False,
        vehicle_imgsz=640,
        always_full_frame_plate_pass=False,
        enable_bumper_subroi=False,
        enhance_only_dark_scenes=True,
        dark_scene_luma_threshold=98.0,
        shadow_ratio_threshold=0.22,
        ocr_interval=6,
        max_ocr_per_track=6,
    )

    summary = run_video_pipeline(
        input_video=str(video_path),
        vehicle_model=veh_model,
        plate_model=plate_model,
        output_video=str(out_video),
        cfg=video_cfg,
        start_sec=0.0,
        duration_sec=60.0,
        frame_stride=2,
        device=device,
    )

    summary["device_used"] = str(device)
    summary_path = out_dir / "arch2_minute1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
