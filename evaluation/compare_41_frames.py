"""Comparaison directe Architecture 1 vs Architecture 2 sur les 41 trames clés extraites."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import torch
from ultralytics import YOLO

from arch2_pipeline.config import DEFAULT_PLATE_MODEL, DEFAULT_VEHICLE_MODEL, PROJECT_ROOT, PipelineConfig
from arch2_pipeline.pipeline_runner import analyze_image
from arch2_pipeline.stage5_ocr_validator import get_paddle_recognizer


def main():
    arch1_dir = PROJECT_ROOT / "arch1_roboflow" / "web_report"
    arch1_json = arch1_dir / "anpr_results.json"
    if not arch1_json.exists():
        raise FileNotFoundError(f"Introuvable : {arch1_json}")

    arch1_data = json.loads(arch1_json.read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    veh_model = YOLO(DEFAULT_VEHICLE_MODEL)
    plate_model = YOLO(DEFAULT_PLATE_MODEL)
    get_paddle_recognizer()

    cfg = PipelineConfig()
    arch2_records = []

    for item in arch1_data:
        frame_path = arch1_dir / item["frame_path"]
        img = cv2.imread(str(frame_path))
        if img is None:
            continue

        res = analyze_image(
            image_bgr=img,
            vehicle_model=veh_model,
            plate_model=plate_model,
            cfg=cfg,
            device=device,
            include_stage_images=False,
        )
        arch2_records.append({
            "timestamp_str": item["timestamp_str"],
            "arch1_vehicles": item["vehicle_count"],
            "arch1_plates": item["plate_count"],
            "arch2_vehicles": res["vehicle_count"],
            "arch2_plates": res["plate_count"],
            "arch2_dups_suppressed": res["duplicates_suppressed_pre_ocr"],
            "arch2_ocr_texts": [p["raw_ocr"] for p in res["plates"] if p["raw_ocr"]],
            "arch2_valid_plates": [p["cleaned_plate"] for p in res["plates"] if p["is_valid"]],
            "timings_ms": res["timings_ms"],
        })

    # Agrégats (en excluant le cold-start de la trame 0 pour les moyennes de latence)
    warm_timings = [r["timings_ms"]["total_ms"] for r in arch2_records[1:]] if len(arch2_records) > 1 else []
    summary = {
        "frames_evaluated": len(arch2_records),
        "arch1_total_vehicles": sum(r["arch1_vehicles"] for r in arch2_records),
        "arch1_total_plates": sum(r["arch1_plates"] for r in arch2_records),
        "arch2_total_vehicles": sum(r["arch2_vehicles"] for r in arch2_records),
        "arch2_total_plates": sum(r["arch2_plates"] for r in arch2_records),
        "arch2_duplicates_suppressed_pre_ocr": sum(r["arch2_dups_suppressed"] for r in arch2_records),
        "arch2_valid_syntax_matches": sum(len(r["arch2_valid_plates"]) for r in arch2_records),
        "arch2_avg_warm_latency_ms": round(sum(warm_timings) / len(warm_timings), 2) if warm_timings else 0.0,
        "arch2_avg_warm_fps": round(1000.0 / (sum(warm_timings) / len(warm_timings)), 2) if warm_timings else 0.0,
        "details": arch2_records,
    }

    out_path = out_dir / "comparison_41_frames.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2, ensure_ascii=False))
    for r in arch2_records:
        if r["arch2_ocr_texts"] or r["arch2_valid_plates"]:
            print(f"[{r['timestamp_str']}] Veh:{r['arch2_vehicles']} Plq:{r['arch2_plates']} (suppr:{r['arch2_dups_suppressed']}) | OCR:{r['arch2_ocr_texts']} | Valid:{r['arch2_valid_plates']}")


if __name__ == "__main__":
    main()
