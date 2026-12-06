"""Configuration et constantes du pipeline Architecture 2 (SOTA CV Tunisien)."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VEHICLE_MODEL = (
    str(PROJECT_ROOT / "models" / "yolo11n.pt")
    if (PROJECT_ROOT / "models" / "yolo11n.pt").exists()
    else "yolo11n.pt"
)
DEFAULT_PLATE_MODEL = str(PROJECT_ROOT / "models" / "last-weights-licence-plate-detection.pt")

# Classes COCO ciblées (identiques au filtre de l'Architecture 1)
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class PipelineConfig:
    """Hyperparamètres du pipeline ANPR Architecture 2 enrichi (2024–2025)."""

    # Détection Étapes 2 & 3 (seuils bas pour ByteTrack 2 passes + SAHI)
    vehicle_conf: float = 0.25
    vehicle_imgsz: int = 960
    plate_conf: float = 0.25
    plate_low_conf: float = 0.15
    vehicle_pad_ratio: float = 0.12
    plate_pad_ratio: float = 0.10
    pre_ocr_nms_iou: float = 0.50
    pre_ocr_nms_iomin: float = 0.70

    # SAHI (Slicing Aided Hyper Inference) & sous-ROI pare-chocs
    enable_sahi_vehicles: bool = True
    sahi_grid_rows: int = 2
    sahi_grid_cols: int = 2
    sahi_overlap_ratio: float = 0.20
    enable_bumper_subroi: bool = True
    always_full_frame_plate_pass: bool = True

    # Étape 1 : Amélioration de scène (Zero-DCE++ courbe, Retinex, Anti-reflets)
    enhance_only_dark_scenes: bool = False
    dark_scene_luma_threshold: float = 105.0
    shadow_luma_cutoff: float = 75.0
    shadow_ratio_threshold: float = 0.18
    enable_zero_dce_curve: bool = True
    enable_msrcr: bool = True
    enable_glare_suppression: bool = True

    # Étape 4 : Rectification 4 points, Polarité/Top-Hat, Défloutage & Super-Résolution
    min_plate_width: int = 36
    min_plate_height: int = 11
    target_plate_height: int = 64
    min_plate_aspect_width: int = 0
    preprocess_mode: str = "enhanced"
    enable_homography: bool = True
    enable_auto_polarity_tophat: bool = True
    enable_deblur_sr: bool = True
    enable_multiframe_sr: bool = True
    multiframe_sr_top_k: int = 4

    # Suivi ByteTrack/Kalman, sélection par netteté & vote MVCP
    track_iou_threshold: float = 0.25
    max_track_age: int = 30
    ocr_interval: int = 5
    max_ocr_per_track: int = 8
    sharpness_improvement_ratio: float = 1.15
    enable_mvcp_voting: bool = True
