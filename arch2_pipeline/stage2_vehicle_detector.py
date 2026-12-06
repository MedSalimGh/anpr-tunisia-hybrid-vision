"""Étape 2 : Détection des véhicules avec inférence globale + tuilage SAHI multi-échelles."""

from typing import Any, Dict, List, Tuple
import numpy as np

from .config import VEHICLE_CLASSES
from .stage3_plate_detector import non_max_suppression_boxes


def generate_sahi_tiles(
    width: int,
    height: int,
    rows: int = 2,
    cols: int = 2,
    overlap_ratio: float = 0.20,
) -> List[Tuple[int, int, int, int]]:
    """Génère une grille de tuiles chevauchantes de type SAHI couvrant toute l'image."""
    if rows <= 1 and cols <= 1:
        return [(0, 0, width, height)]
    tile_w = int(np.ceil(width / max(1, cols)))
    tile_h = int(np.ceil(height / max(1, rows)))
    ov_w = int(tile_w * overlap_ratio)
    ov_h = int(tile_h * overlap_ratio)

    tiles: List[Tuple[int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            x1 = max(0, c * tile_w - ov_w)
            y1 = max(0, r * tile_h - ov_h)
            x2 = min(width, (c + 1) * tile_w + ov_w)
            y2 = min(height, (r + 1) * tile_h + ov_h)
            if x2 > x1 + 16 and y2 > y1 + 16:
                tiles.append((x1, y1, x2, y2))
    return tiles


def _run_vehicle_predict(
    crop_bgr: np.ndarray,
    vehicle_model: Any,
    conf_thresh: float,
    device: Any,
    offset_xy: Tuple[int, int] = (0, 0),
    imgsz: int = 960,
) -> List[Dict[str, Any]]:
    ox, oy = offset_xy
    try:
        res = vehicle_model.predict(
            source=crop_bgr,
            conf=conf_thresh,
            classes=list(VEHICLE_CLASSES.keys()),
            imgsz=imgsz,
            device=device,
            verbose=False,
        )[0]
    except TypeError:
        # Compatibilité avec les modèles simulés (tests unitaires)
        res = vehicle_model.predict(
            source=crop_bgr,
            conf=conf_thresh,
            classes=list(VEHICLE_CLASSES.keys()),
            device=device,
            verbose=False,
        )[0]

    if res.boxes is None or len(res.boxes) == 0:
        return []

    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)

    return [
        {
            "bbox": [int(x1) + ox, int(y1) + oy, int(x2) + ox, int(y2) + oy],
            "conf": float(conf),
            "class_name": VEHICLE_CLASSES.get(int(cls_id), "vehicle"),
        }
        for (x1, y1, x2, y2), conf, cls_id in zip(boxes, confs, clss)
    ]


def detect_vehicles(
    image_bgr: np.ndarray,
    vehicle_model: Any,
    conf_thresh: float = 0.25,
    device: Any = 0,
    enable_sahi: bool = False,
    sahi_rows: int = 2,
    sahi_cols: int = 2,
    sahi_overlap: float = 0.20,
    imgsz: int = 960,
) -> List[Dict[str, Any]]:
    """Localise les véhicules (passe globale haute résolution + tuilage SAHI optionnel et fusion NMS)."""
    if image_bgr is None or image_bgr.size == 0:
        return []

    candidates = _run_vehicle_predict(
        image_bgr, vehicle_model, conf_thresh=conf_thresh, device=device, imgsz=imgsz
    )

    h, w = image_bgr.shape[:2]
    if enable_sahi and w >= 640 and h >= 360:
        for tx1, ty1, tx2, ty2 in generate_sahi_tiles(
            w, h, rows=sahi_rows, cols=sahi_cols, overlap_ratio=sahi_overlap
        ):
            tile = image_bgr[ty1:ty2, tx1:tx2]
            if tile.size == 0:
                continue
            candidates.extend(
                _run_vehicle_predict(
                    tile,
                    vehicle_model,
                    conf_thresh=conf_thresh,
                    device=device,
                    offset_xy=(tx1, ty1),
                    imgsz=min(640, imgsz),
                )
            )

    return non_max_suppression_boxes(candidates, iou_thresh=0.55, iomin_thresh=0.80)
