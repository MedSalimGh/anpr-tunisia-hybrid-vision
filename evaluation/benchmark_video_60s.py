"""Script d'exécution et de mesure de l'Architecture 2 sur la vidéo de 60s (1 800 trames)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from ultralytics import YOLO

from arch2_pipeline.config import DEFAULT_PLATE_MODEL, DEFAULT_VEHICLE_MODEL, PROJECT_ROOT, PipelineConfig
from arch2_pipeline.pipeline_runner import run_video_pipeline


def main():
    video_path = PROJECT_ROOT / "data" / "videos" / "Le plus grand car meet de Tunisie – Mafia Street Meet 2025 Voitures rares & sensations fortes🇹🇳🔥.mp4"
    if not video_path.exists():
        video_path = PROJECT_ROOT / "Le plus grand car meet de Tunisie – Mafia Street Meet 2025 Voitures rares & sensations fortes🇹🇳🔥.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Vidéo introuvable : {video_path}")

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "arch2_annotated_60s.mp4"

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Chargement des modèles sur device={device}...")
    veh_model = YOLO(DEFAULT_VEHICLE_MODEL)
    plate_model = YOLO(DEFAULT_PLATE_MODEL if Path(DEFAULT_PLATE_MODEL).exists() else DEFAULT_VEHICLE_MODEL)

    print("Lancement du pipeline Architecture 2 sur le segment 0:00-1:00 (1 800 trames)...")
    summary = run_video_pipeline(
        input_video=str(video_path),
        vehicle_model=veh_model,
        plate_model=plate_model,
        output_video=str(out_video),
        cfg=PipelineConfig(),
        max_frames=1800,
        device=device,
    )

    summary["device_used"] = str(device)
    summary["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    summary_path = out_dir / "arch2_60s_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
