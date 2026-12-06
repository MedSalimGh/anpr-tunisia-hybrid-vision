"""Étape 3 : Détection des plaques (ROIs véhicules + sous-ROI pare-chocs + tuiles pleine trame + NMS pré-OCR)."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def safe_crop(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Optional[np.ndarray]:
    """Découpe sécurisée bornée aux dimensions réelles de l'image."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    cx1 = max(0, min(int(x1), w - 1))
    cy1 = max(0, min(int(y1), h - 1))
    cx2 = max(0, min(int(x2), w))
    cy2 = max(0, min(int(y2), h))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = image[cy1:cy2, cx1:cx2]
    return crop if crop.size > 0 else None


def crop_with_padding(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    pad_ratio: float = 0.08,
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int]]:
    """Découpe une région avec marge proportionnelle et retourne ses coordonnées réelles."""
    if image is None or image.size == 0:
        return None, (0, 0, 0, 0)
    h, w = image.shape[:2]
    bw, bh = (x2 - x1), (y2 - y1)
    pad_x, pad_y = int(bw * pad_ratio), int(bh * pad_ratio)
    nx1 = max(0, int(x1 - pad_x))
    ny1 = max(0, int(y1 - pad_y))
    nx2 = min(w, int(x2 + pad_x))
    ny2 = min(h, int(y2 + pad_y))
    return safe_crop(image, nx1, ny1, nx2, ny2), (nx1, ny1, nx2, ny2)


def calculate_iou(box_a: List[int], box_b: List[int]) -> float:
    """Calcule l'Intersection over Union (IoU) entre deux boîtes [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def calculate_iomin(box_a: List[int], box_b: List[int]) -> float:
    """Calcule le taux de recouvrement sur la plus petite boîte (détection de sous-boîtes imbriquées)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    min_area = min(area_a, area_b)
    return float(inter / min_area) if min_area > 0 else 0.0


def non_max_suppression_boxes(
    detections: List[Dict[str, Any]],
    iou_thresh: float = 0.50,
    iomin_thresh: float = 0.70,
) -> List[Dict[str, Any]]:
    """Supprime les boîtes chevauchantes et sous-boîtes imbriquées avant l'OCR."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d["conf"], reverse=True)
    kept: List[Dict[str, Any]] = []
    while ordered:
        best = ordered.pop(0)
        kept.append(best)
        ordered = [
            d for d in ordered
            if calculate_iou(best["bbox"], d["bbox"]) < iou_thresh
            and calculate_iomin(best["bbox"], d["bbox"]) < iomin_thresh
        ]
    return kept


def _predict_plates_on_crop(
    crop_bgr: np.ndarray,
    plate_model: Any,
    conf: float,
    device: Any,
    ox: int,
    oy: int,
    vehicle_idx: int,
) -> List[Dict[str, Any]]:
    res = plate_model.predict(
        source=crop_bgr,
        conf=conf,
        device=device,
        verbose=False,
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    out: List[Dict[str, Any]] = []
    for box, score in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        px1, py1, px2, py2 = map(int, box)
        out.append({
            "bbox": [px1 + ox, py1 + oy, px2 + ox, py2 + oy],
            "conf": float(score),
            "vehicle_idx": vehicle_idx,
        })
    return out


def detect_plates_with_dedup(
    image_bgr: np.ndarray,
    vehicles: List[Dict[str, Any]],
    plate_model: Any,
    plate_conf: float = 0.25,
    pad_ratio: float = 0.12,
    nms_iou_thresh: float = 0.50,
    nms_iomin_thresh: float = 0.70,
    full_frame_fallback: bool = True,
    always_full_frame: bool = False,
    enable_bumper_subroi: bool = True,
    device: Any = 0,
) -> Tuple[List[Dict[str, Any]], int]:
    """Détecte les plaques par véhicule (+ zoom pare-chocs et passe globale) et supprime les doublons."""
    raw_candidates: List[Dict[str, Any]] = []

    if vehicles:
        for v_idx, veh in enumerate(vehicles):
            vx1, vy1, vx2, vy2 = veh["bbox"]
            veh_crop, (ox1, oy1, _, _) = crop_with_padding(
                image_bgr, vx1, vy1, vx2, vy2, pad_ratio=pad_ratio
            )
            if veh_crop is None:
                continue

            found = _predict_plates_on_crop(
                veh_crop, plate_model, plate_conf, device, ox1, oy1, v_idx
            )
            if not found and enable_bumper_subroi:
                # Repli ciblé sur les 65% inférieurs du véhicule (zone pare-chocs)
                bh = vy2 - vy1
                sub_y1 = vy1 + int(0.35 * bh)
                sub_crop, (sx1, sy1, _, _) = crop_with_padding(
                    image_bgr, vx1, sub_y1, vx2, vy2, pad_ratio=0.06
                )
                if sub_crop is not None:
                    found = _predict_plates_on_crop(
                        sub_crop, plate_model, max(0.15, plate_conf * 0.75), device, sx1, sy1, v_idx
                    )
            raw_candidates.extend(found)

    if (not vehicles and full_frame_fallback) or always_full_frame:
        raw_candidates.extend(
            _predict_plates_on_crop(image_bgr, plate_model, plate_conf, device, 0, 0, -1)
        )

    deduped = non_max_suppression_boxes(
        raw_candidates, iou_thresh=nms_iou_thresh, iomin_thresh=nms_iomin_thresh
    )
    return deduped, len(raw_candidates)
