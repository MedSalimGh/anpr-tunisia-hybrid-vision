"""Orchestrateur Architecture 2 (Zero-DCE++, SAHI, ByteTrack/Kalman, Homographie, MFSR, MVCP)."""

from collections import defaultdict
import base64
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import arabic_reshaper
from bidi.algorithm import get_display
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import PipelineConfig
from .stage1_enhancer import enhance_scene_image
from .stage2_vehicle_detector import detect_vehicles
from .stage3_plate_detector import calculate_iou, crop_with_padding, detect_plates_with_dedup
from .stage4_rectifier import (
    binarize_plate_adaptive,
    compute_sharpness_score,
    fuse_multiframe_plates,
    preprocess_plate,
)
from .stage5_ocr_validator import (
    aggregate_track_mvcp,
    recognize_paddleocr,
    validate_tunisian_plate,
)

_FONT_CACHE: Dict[int, Any] = {}


class KalmanBoxTracker:
    """Filtre de Kalman à vitesse constante pour suivi ByteTrack [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox: List[int]) -> None:
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w, h = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            self.H[i, i] = 1.0
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0]).astype(np.float32)
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25]).astype(np.float32)
        self.R = np.diag([4.0, 4.0, 6.0, 6.0]).astype(np.float32)

    def predict(self) -> List[int]:
        """Prédit la boîte à la trame suivante."""
        self.x = self.F @ self.x
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.to_bbox()

    def update(self, bbox: List[int]) -> None:
        """Met à jour l'état Kalman avec une détection associée."""
        x1, y1, x2, y2 = bbox
        z = np.array(
            [(x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))],
            dtype=np.float32,
        )
        y = z - (self.H @ self.x)
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.P = (np.eye(8, dtype=np.float32) - k @ self.H) @ self.P

    def to_bbox(self) -> List[int]:
        cx, cy, w, h = self.x[:4]
        return [int(cx - w / 2.0), int(cy - h / 2.0), int(cx + w / 2.0), int(cy + h / 2.0)]


def _get_unicode_font(size: int = 18):
    if size not in _FONT_CACHE:
        for path in (
            r"C:\Windows\Fonts\tahoma.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
        ):
            if os.path.exists(path):
                _FONT_CACHE[size] = ImageFont.truetype(path, size)
                break
        else:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def _to_visual_text(text: str) -> str:
    """Façonne chaque séquence arabe isolément afin de préserver l'ordre gauche-droite des chiffres."""
    return re.sub(
        r"[\u0600-\u06FF]+(?:\s+[\u0600-\u06FF]+)*",
        lambda m: get_display(arabic_reshaper.reshape(m.group(0))),
        text,
    )


def _draw_unicode_labels(canvas_bgr: np.ndarray, labels: List[Dict[str, Any]]) -> np.ndarray:
    """Dessine les étiquettes Unicode/Arabes (sans '????') via Pillow + arabic_reshaper + python-bidi."""
    if not labels:
        return canvas_bgr
    pil_img = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _get_unicode_font(18)

    for item in labels:
        x1, y1 = item["pos"]
        text = item["text"]
        is_valid = item.get("is_valid", False)
        visual_text = _to_visual_text(text)
        bbox = draw.textbbox((0, 0), visual_text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 5
        rx1 = max(0, x1)
        ry2 = max(th + 2 * pad, y1 - 4)
        ry1 = ry2 - th - 2 * pad
        rx2 = min(pil_img.width, rx1 + tw + 2 * pad)
        bg_col = (16, 120, 72) if is_valid else (25, 32, 48)
        border_col = (52, 211, 153) if is_valid else (255, 179, 0)
        txt_col = (255, 255, 255)
        draw.rectangle([rx1, ry1, rx2, ry2], fill=bg_col, outline=border_col, width=2)
        draw.text((rx1 + pad - bbox[0], ry1 + pad - bbox[1]), visual_text, font=font, fill=txt_col)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _is_plausible_plate_text(text: str) -> bool:
    """Filtre les micro-artefacts et filigranes sociaux (@naell.spots) pour un rendu vidéo propre."""
    if not text or "@" in text or ".spots" in text.lower():
        return False
    alnum_count = len(re.findall(r"[0-9A-Za-z\u0600-\u06FF]", text))
    return alnum_count >= 3


def _encode_jpg_b64(image: Optional[np.ndarray]) -> str:
    if image is None or image.size == 0:
        return ""
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def get_best_track_text(track: Dict[str, Any], use_mvcp: bool = True) -> Tuple[str, float]:
    """Retourne le texte OCR consolidé via MVCP (position par position) ou vote pondéré."""
    reads = track.get("reads")
    if use_mvcp and reads:
        return aggregate_track_mvcp(reads)
    if not track["text_votes"]:
        return "", 0.0
    best_text = max(track["text_votes"], key=track["text_votes"].get)
    total_votes = sum(track["text_votes"].values())
    stability = track["text_votes"][best_text] / total_votes if total_votes > 0 else 0.0
    return best_text, float(stability)


def _prepare_detect_input(frame_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_luma = float(np.mean(gray))
    shadow_ratio = float(np.mean(gray < cfg.shadow_luma_cutoff))
    need_enhance = (
        not cfg.enhance_only_dark_scenes
        or gray_luma < cfg.dark_scene_luma_threshold
        or shadow_ratio >= cfg.shadow_ratio_threshold
    )
    if not need_enhance:
        return frame_bgr
    return enhance_scene_image(
        frame_bgr,
        gamma_threshold=cfg.dark_scene_luma_threshold,
        enable_zero_dce_curve=cfg.enable_zero_dce_curve,
        enable_msrcr=cfg.enable_msrcr,
        enable_glare_suppression=cfg.enable_glare_suppression,
        shadow_luma_cutoff=cfg.shadow_luma_cutoff,
        shadow_ratio_threshold=cfg.shadow_ratio_threshold,
    )


def analyze_image(
    image_bgr: np.ndarray,
    vehicle_model: Any,
    plate_model: Any,
    ocr_fn: Callable[[np.ndarray], Tuple[str, float]] = recognize_paddleocr,
    cfg: Optional[PipelineConfig] = None,
    device: Any = 0,
    include_stage_images: bool = True,
) -> Dict[str, Any]:
    """Exécute les 5 étapes améliorées sur une image unique avec mesures de latence."""
    cfg = cfg or PipelineConfig()
    timings_ms: Dict[str, float] = {}

    t0 = time.perf_counter()
    enhanced = _prepare_detect_input(image_bgr, cfg)
    detect_input = enhanced
    timings_ms["stage1_enhance"] = round((time.perf_counter() - t0) * 1000, 2)

    t1 = time.perf_counter()
    vehicles = detect_vehicles(
        detect_input,
        vehicle_model,
        conf_thresh=cfg.vehicle_conf,
        device=device,
        enable_sahi=cfg.enable_sahi_vehicles,
        sahi_rows=cfg.sahi_grid_rows,
        sahi_cols=cfg.sahi_grid_cols,
        sahi_overlap=cfg.sahi_overlap_ratio,
        imgsz=cfg.vehicle_imgsz,
    )
    timings_ms["stage2_vehicles"] = round((time.perf_counter() - t1) * 1000, 2)

    t2 = time.perf_counter()
    plates_dedup, raw_plate_count = detect_plates_with_dedup(
        detect_input,
        vehicles,
        plate_model,
        plate_conf=cfg.plate_conf,
        pad_ratio=cfg.vehicle_pad_ratio,
        nms_iou_thresh=cfg.pre_ocr_nms_iou,
        nms_iomin_thresh=cfg.pre_ocr_nms_iomin,
        full_frame_fallback=True,
        always_full_frame=cfg.always_full_frame_plate_pass,
        enable_bumper_subroi=cfg.enable_bumper_subroi,
        device=device,
    )
    plates = [
        p for p in plates_dedup
        if (p["bbox"][2] - p["bbox"][0]) >= cfg.min_plate_width
        and (p["bbox"][3] - p["bbox"][1]) >= cfg.min_plate_height
    ]
    timings_ms["stage3_plates_nms"] = round((time.perf_counter() - t2) * 1000, 2)

    canvas = image_bgr.copy()
    for v in vehicles:
        vx1, vy1, vx2, vy2 = v["bbox"]
        cv2.rectangle(canvas, (vx1, vy1), (vx2, vy2), (218, 198, 38), 2)

    plate_results: List[Dict[str, Any]] = []
    labels_to_draw: List[Dict[str, Any]] = []
    t3_total, t4_total = 0.0, 0.0

    for idx, p in enumerate(plates, start=1):
        px1, py1, px2, py2 = p["bbox"]
        t_rect = time.perf_counter()
        raw_crop, _ = crop_with_padding(image_bgr, px1, py1, px2, py2, pad_ratio=cfg.plate_pad_ratio)
        pre_plate = preprocess_plate(
            raw_crop,
            mode=cfg.preprocess_mode,
            target_height=cfg.target_plate_height,
            min_width=cfg.min_plate_aspect_width,
            enable_homography=cfg.enable_homography,
            enable_deblur_sr=cfg.enable_deblur_sr,
        )
        bin_plate = binarize_plate_adaptive(pre_plate)
        sharpness = compute_sharpness_score(raw_crop) if raw_crop is not None else 0.0
        t3_total += (time.perf_counter() - t_rect) * 1000

        t_ocr = time.perf_counter()
        raw_txt, ocr_conf = ocr_fn(pre_plate)
        val = validate_tunisian_plate(raw_txt)
        t4_total += (time.perf_counter() - t_ocr) * 1000

        box_col = (52, 211, 153) if val["is_valid"] else (0, 179, 255)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), box_col, 2)
        disp = val["cleaned_plate"] if val["is_valid"] else raw_txt
        if disp and _is_plausible_plate_text(disp):
            tag = f"P{idx} [{val['plate_format']}]: {disp}" if val["is_valid"] else f"P{idx}: {disp}"
            labels_to_draw.append({"pos": (px1, py1), "text": tag, "is_valid": val["is_valid"]})

        plate_results.append({
            "bbox": p["bbox"],
            "det_conf": round(p["conf"], 4),
            "sharpness": round(sharpness, 2),
            "raw_ocr": raw_txt,
            "ocr_conf": round(ocr_conf, 4),
            **val,
            "crop_b64": _encode_jpg_b64(raw_crop) if include_stage_images else "",
            "preprocessed_b64": _encode_jpg_b64(pre_plate) if include_stage_images else "",
            "binarized_b64": _encode_jpg_b64(bin_plate) if include_stage_images else "",
        })

    if labels_to_draw:
        canvas = _draw_unicode_labels(canvas, labels_to_draw)

    timings_ms["stage4_rectify_binarize"] = round(t3_total, 2)
    timings_ms["stage5_ocr_validate"] = round(t4_total, 2)
    timings_ms["total_ms"] = round(sum(timings_ms.values()), 2)

    return {
        "vehicle_count": len(vehicles),
        "plate_count": len(plates),
        "duplicates_suppressed_pre_ocr": max(0, raw_plate_count - len(plates)),
        "vehicles": vehicles,
        "plates": plate_results,
        "timings_ms": timings_ms,
        "stage1_enhanced_b64": _encode_jpg_b64(enhanced) if include_stage_images else "",
        "output_image_b64": _encode_jpg_b64(canvas) if include_stage_images else "",
    }


def _match_detections_to_tracks(
    dets: List[Dict[str, Any]],
    tracks: Dict[int, Dict[str, Any]],
    already_matched: set,
    iou_thresh: float,
) -> Tuple[List[Tuple[int, Dict[str, Any]]], List[Dict[str, Any]]]:
    """Associe gloutonnement des détections aux pistes non appariées selon le meilleur IoU Kalman/bbox."""
    matches: List[Tuple[int, Dict[str, Any]]] = []
    unmatched_dets: List[Dict[str, Any]] = []
    for det in dets:
        bbox = det["bbox"]
        best_tid, best_iou = None, 0.0
        for tid, tr in tracks.items():
            if tid in already_matched:
                continue
            ref_box = tr["kalman"].to_bbox() if "kalman" in tr else tr["bbox"]
            iou = max(calculate_iou(bbox, ref_box), calculate_iou(bbox, tr["bbox"]))
            if iou > best_iou:
                best_iou, best_tid = iou, tid
        if best_tid is not None and best_iou >= iou_thresh:
            already_matched.add(best_tid)
            matches.append((best_tid, det))
        else:
            unmatched_dets.append(det)
    return matches, unmatched_dets


def run_video_pipeline(
    input_video: str,
    vehicle_model: Any,
    plate_model: Any,
    output_video: str,
    ocr_fn: Callable[[np.ndarray], Tuple[str, float]] = recognize_paddleocr,
    cfg: Optional[PipelineConfig] = None,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    frame_stride: int = 1,
    max_frames: Optional[int] = None,
    device: Any = 0,
) -> Dict[str, Any]:
    """Traite une vidéo avec ByteTrack/Kalman, sélection par netteté, MFSR multi-trames et vote MVCP."""
    cfg = cfg or PipelineConfig()
    frame_stride = max(1, int(frame_stride))
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir la vidéo : {input_video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_fps = src_fps / frame_stride
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = max(0, int(start_sec * src_fps))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    end_frame = (
        min(total_src_frames, start_frame + int(duration_sec * src_fps))
        if duration_sec is not None
        else total_src_frames
    )

    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError(f"Impossible de créer la vidéo de sortie : {output_video}")

    tracks: Dict[int, Dict[str, Any]] = {}
    archived_tracks: List[Dict[str, Any]] = []
    next_id = 1
    src_idx = start_frame
    processed_idx = 0
    duplicates_suppressed = 0
    ocr_calls = 0
    mfsr_calls = 0
    empty_frames = 0
    total_vehicles = 0
    total_plates = 0
    t_start = time.perf_counter()

    def _archive_expired(active_tracks: Dict[int, Dict[str, Any]], cur_step: int) -> Dict[int, Dict[str, Any]]:
        kept = {}
        for tid, tr in active_tracks.items():
            if (cur_step - tr["last_seen"]) <= cfg.max_track_age:
                kept[tid] = tr
            else:
                best_txt, stability = get_best_track_text(tr, use_mvcp=cfg.enable_mvcp_voting)
                archived_tracks.append({
                    "track_id": tid,
                    "best_text": best_txt,
                    "stability": round(stability, 3),
                    "frames_seen": tr["frames_seen"],
                    "best_sharpness": round(tr["best_sharpness"], 2),
                })
        return kept

    try:
        while cap.isOpened() and src_idx < end_frame:
            if max_frames is not None and processed_idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            src_idx += 1
            if ((src_idx - 1 - start_frame) % frame_stride) != 0:
                continue
            processed_idx += 1

            for tr in tracks.values():
                tr["kalman"].predict()

            detect_input = _prepare_detect_input(frame, cfg)
            canvas = frame.copy()
            vehicles = detect_vehicles(
                detect_input,
                vehicle_model,
                conf_thresh=cfg.vehicle_conf,
                device=device,
                enable_sahi=cfg.enable_sahi_vehicles,
                sahi_rows=cfg.sahi_grid_rows,
                sahi_cols=cfg.sahi_grid_cols,
                sahi_overlap=cfg.sahi_overlap_ratio,
                imgsz=cfg.vehicle_imgsz,
            )
            total_vehicles += len(vehicles)

            if not vehicles:
                empty_frames += 1

            for v in vehicles:
                vx1, vy1, vx2, vy2 = v["bbox"]
                cv2.rectangle(canvas, (vx1, vy1), (vx2, vy2), (218, 198, 38), 2)

            plates, raw_count = detect_plates_with_dedup(
                detect_input,
                vehicles,
                plate_model,
                plate_conf=cfg.plate_low_conf,
                pad_ratio=cfg.vehicle_pad_ratio,
                nms_iou_thresh=cfg.pre_ocr_nms_iou,
                nms_iomin_thresh=cfg.pre_ocr_nms_iomin,
                full_frame_fallback=True,
                always_full_frame=cfg.always_full_frame_plate_pass,
                enable_bumper_subroi=cfg.enable_bumper_subroi,
                device=device,
            )
            duplicates_suppressed += max(0, raw_count - len(plates))

            valid_plates = [
                p for p in plates
                if (p["bbox"][2] - p["bbox"][0]) >= cfg.min_plate_width
                and (p["bbox"][3] - p["bbox"][1]) >= cfg.min_plate_height
            ]
            total_plates += len(valid_plates)

            # Association ByteTrack 2 passes : haute confiance puis récupération basse confiance
            high_dets = [p for p in valid_plates if p["conf"] >= cfg.plate_conf]
            low_dets = [p for p in valid_plates if p["conf"] < cfg.plate_conf]
            matched_ids = set()

            high_matches, unmatched_high = _match_detections_to_tracks(
                high_dets, tracks, matched_ids, cfg.track_iou_threshold
            )
            low_matches, _ = _match_detections_to_tracks(
                low_dets, tracks, matched_ids, max(0.18, cfg.track_iou_threshold - 0.05)
            )

            frame_assignments: List[Tuple[int, Dict[str, Any]]] = []
            for tid, det in high_matches + low_matches:
                tracks[tid]["kalman"].update(det["bbox"])
                tracks[tid]["bbox"] = det["bbox"]
                tracks[tid]["last_seen"] = processed_idx
                tracks[tid]["frames_seen"] += 1
                frame_assignments.append((tid, det))

            for det in unmatched_high:
                tid = next_id
                next_id += 1
                tracks[tid] = {
                    "bbox": det["bbox"],
                    "kalman": KalmanBoxTracker(det["bbox"]),
                    "last_seen": processed_idx,
                    "frames_seen": 1,
                    "text_votes": defaultdict(float),
                    "reads": [],
                    "is_valid": False,
                    "plate_format": "unknown",
                    "best_sharpness": 0.0,
                    "top_crops": [],
                    "ocr_count": 0,
                    "mfsr_done": False,
                }
                frame_assignments.append((tid, det))

            labels_to_draw: List[Dict[str, Any]] = []
            for tid, det in frame_assignments:
                tr = tracks[tid]
                bbox = det["bbox"]
                crop, _ = crop_with_padding(frame, *bbox, pad_ratio=cfg.plate_pad_ratio)
                sharp = compute_sharpness_score(crop) if crop is not None else 0.0

                if crop is not None and sharp > 0:
                    tr["top_crops"].append((sharp, crop))
                    tr["top_crops"].sort(key=lambda item: item[0], reverse=True)
                    tr["top_crops"] = tr["top_crops"][: cfg.multiframe_sr_top_k]

                sharper_arrival = sharp > (tr["best_sharpness"] * cfg.sharpness_improvement_ratio)
                periodic_due = (tr["frames_seen"] % cfg.ocr_interval == 0) and (tr["ocr_count"] < cfg.max_ocr_per_track)

                if crop is not None and (tr["frames_seen"] == 1 or (sharper_arrival and tr["ocr_count"] < cfg.max_ocr_per_track) or periodic_due):
                    tr["best_sharpness"] = max(tr["best_sharpness"], sharp)
                    pre = preprocess_plate(
                        crop,
                        mode=cfg.preprocess_mode,
                        target_height=cfg.target_plate_height,
                        min_width=cfg.min_plate_aspect_width,
                        enable_homography=cfg.enable_homography,
                        enable_deblur_sr=cfg.enable_deblur_sr,
                    )
                    raw_txt, ocr_conf = ocr_fn(pre)
                    ocr_calls += 1
                    tr["ocr_count"] += 1
                    val = validate_tunisian_plate(raw_txt)
                    candidate = val["cleaned_plate"] if val["is_valid"] else re.sub(r"\s+", " ", raw_txt.strip())
                    if _is_plausible_plate_text(candidate):
                        sharp_factor = min(2.0, max(0.6, sharp / 120.0)) if sharp > 0 else 1.0
                        weight = max(ocr_conf, 0.1) * sharp_factor * (3.0 if val["is_valid"] else 1.0)
                        tr["text_votes"][candidate] += weight
                        tr["reads"].append((candidate, weight))
                        if val["is_valid"]:
                            tr["is_valid"] = True
                            tr["plate_format"] = val["plate_format"]

                # Super-résolution Multi-Trames (MFSR) dès que top-K crops nets sont collectés
                if (
                    cfg.enable_multiframe_sr
                    and not tr["mfsr_done"]
                    and len(tr["top_crops"]) >= min(3, cfg.multiframe_sr_top_k)
                    and (not tr["is_valid"] or len(tr["text_votes"]) > 1)
                ):
                    fused = fuse_multiframe_plates(
                        [c for _, c in tr["top_crops"]],
                        target_height=max(80, cfg.target_plate_height),
                    )
                    if fused is not None:
                        pre_sr = preprocess_plate(
                            fused,
                            mode=cfg.preprocess_mode,
                            target_height=cfg.target_plate_height,
                            min_width=cfg.min_plate_aspect_width,
                            enable_homography=False,
                            enable_deblur_sr=cfg.enable_deblur_sr,
                        )
                        sr_txt, sr_conf = ocr_fn(pre_sr)
                        ocr_calls += 1
                        mfsr_calls += 1
                        tr["mfsr_done"] = True
                        val_sr = validate_tunisian_plate(sr_txt)
                        cand_sr = val_sr["cleaned_plate"] if val_sr["is_valid"] else re.sub(r"\s+", " ", sr_txt.strip())
                        if _is_plausible_plate_text(cand_sr):
                            w_sr = max(sr_conf, 0.15) * 1.8 * (3.0 if val_sr["is_valid"] else 1.0)
                            tr["text_votes"][cand_sr] += w_sr
                            tr["reads"].append((cand_sr, w_sr))
                            if val_sr["is_valid"]:
                                tr["is_valid"] = True
                                tr["plate_format"] = val_sr["plate_format"]

                best_txt, _ = get_best_track_text(tr, use_mvcp=cfg.enable_mvcp_voting)
                x1, y1, x2, y2 = bbox
                box_color = (52, 211, 153) if tr["is_valid"] else (0, 179, 255)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
                if best_txt and (tr["is_valid"] or tr["frames_seen"] >= 2):
                    tag = f"ID{tid} [{tr['plate_format']}]: {best_txt}" if tr["is_valid"] else f"ID{tid}: {best_txt}"
                    labels_to_draw.append({"pos": (x1, y1), "text": tag, "is_valid": tr["is_valid"]})

            if labels_to_draw:
                canvas = _draw_unicode_labels(canvas, labels_to_draw)

            tracks = _archive_expired(tracks, processed_idx)
            writer.write(canvas)
    finally:
        cap.release()
        writer.release()

    for tid, tr in tracks.items():
        best_txt, stability = get_best_track_text(tr, use_mvcp=cfg.enable_mvcp_voting)
        archived_tracks.append({
            "track_id": tid,
            "best_text": best_txt,
            "stability": round(stability, 3),
            "frames_seen": tr["frames_seen"],
            "best_sharpness": round(tr["best_sharpness"], 2),
        })

    elapsed = time.perf_counter() - t_start
    return {
        "output_video": str(output_video),
        "start_sec": start_sec,
        "duration_sec": duration_sec,
        "frame_stride": frame_stride,
        "output_fps": round(out_fps, 2),
        "frames_processed": processed_idx,
        "empty_vehicle_frames": empty_frames,
        "total_vehicles_detected": total_vehicles,
        "total_plates_detected": total_plates,
        "duplicates_suppressed_pre_ocr": duplicates_suppressed,
        "ocr_calls": ocr_calls,
        "mfsr_calls": mfsr_calls,
        "unique_plate_tracks": next_id - 1,
        "plate_tracks": sorted(archived_tracks, key=lambda x: x["track_id"]),
        "elapsed_sec": round(elapsed, 2),
        "fps": round(processed_idx / elapsed, 2) if elapsed > 0 else 0.0,
    }
