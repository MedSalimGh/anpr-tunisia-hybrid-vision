"""Étape 5 : OCR hybride PP-OCRv5 (Serveur + Arabe v5/v3), Double Polarité, MVCP et validation tunisienne."""

from collections import defaultdict
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd

from .stage4_rectifier import (
    detect_plate_polarity_is_dark,
    enhance_plate_morphology_and_polarity,
    rectify_plate_homography,
    resize_keep_aspect,
)

BIDI_CONTROL_CHARS = (
    "\u200e", "\u200f", "\u202a", "\u202b", "\u202c",
    "\u202d", "\u202e", "\u2066", "\u2067", "\u2068", "\u2069", "\u061c",
)
ARABIC_TASHKEEL_RE = re.compile(r"[\u064b-\u065f\u0670]")
ARABIC_DIGITS_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
NUMERIC_OCR_SUBS = str.maketrans({"O": "0", "I": "1", "B": "8", "S": "5"})

_OCR_MODELS: Dict[str, Any] = {}


def _fix_numeric_group(group: str) -> Tuple[str, bool]:
    fixed = group.translate(NUMERIC_OCR_SUBS)
    return fixed, (fixed != group)


def _validation_result(
    cleaned_plate: str = "",
    plate_format: str = "unknown",
    is_valid: bool = False,
    correction_applied: bool = False,
    read_status: str = "syntax_rejected",
) -> Dict[str, Any]:
    return {
        "cleaned_plate": cleaned_plate,
        "plate_format": plate_format,
        "is_valid": is_valid,
        "correction_applied": correction_applied,
        "read_status": read_status,
    }


def validate_tunisian_plate(raw_text: Any) -> Dict[str, Any]:
    """Normalisation Unicode/chiffres/diacritiques et validation stricte des grammaires tunisiennes."""
    if not isinstance(raw_text, str):
        return _validation_result(read_status="unreadable")

    text = unicodedata.normalize("NFKC", raw_text)
    for ch in BIDI_CONTROL_CHARS:
        text = text.replace(ch, "")
    text = ARABIC_TASHKEEL_RE.sub("", text)
    text = text.translate(ARABIC_DIGITS_TRANS)
    text = re.sub(r"\s+", " ", text.upper().strip())

    if not text:
        return _validation_result(read_status="unreadable")

    # 1. Série Normale : 1-3 chiffres + (تونس | TUNISIE | TN) + 1-4 chiffres
    m_std = re.fullmatch(r"([0-9OIBS]{1,3})\s*(تونس|TUNISIE|TN)\s*([0-9OIBS]{1,4})", text)
    if m_std:
        g1, c1 = _fix_numeric_group(m_std.group(1))
        marker = m_std.group(2)
        g2, c2 = _fix_numeric_group(m_std.group(3))
        cleaned = f"{g1} {marker} {g2}"
        if re.fullmatch(r"\d{1,3} (تونس|TUNISIE|TN) \d{1,4}", cleaned):
            return _validation_result(cleaned, "Série Normale", True, c1 or c2, "syntax_matched")

    # 2. Régime Suspensif : RS + 5-6 chiffres
    m_rs = re.fullmatch(r"RS\s*([0-9OIBS]{5,6})", text)
    if m_rs:
        g, corr = _fix_numeric_group(m_rs.group(1))
        cleaned = f"RS {g}"
        if re.fullmatch(r"RS \d{5,6}", cleaned):
            return _validation_result(cleaned, "Régime Suspensif", True, corr, "syntax_matched")

    # 3. Étatique : 2 chiffres + (- ou /) + 4-5 chiffres
    m_gov = re.fullmatch(r"([0-9OIBS]{2})\s*([-/])\s*([0-9OIBS]{4,5})", text)
    if m_gov:
        g1, c1 = _fix_numeric_group(m_gov.group(1))
        sep = m_gov.group(2)
        g2, c2 = _fix_numeric_group(m_gov.group(3))
        cleaned = f"{g1}{sep}{g2}"
        if re.fullmatch(r"\d{2}[-/]\d{4,5}", cleaned):
            return _validation_result(cleaned, "Étatique", True, c1 or c2, "syntax_matched")

    # 4. Série NT (Temporaire / Transit) : 4-6 chiffres + (ن ت | نت) ou inversement
    m_nt_r = re.fullmatch(r"([0-9OIBS]{4,6})\s*(?:ن\s*ت|نت)", text)
    m_nt_l = re.fullmatch(r"(?:ن\s*ت|نت)\s*([0-9OIBS]{4,6})", text)
    m_nt = m_nt_r or m_nt_l
    if m_nt:
        g, corr = _fix_numeric_group(m_nt.group(1))
        cleaned = f"{g} ن ت"
        if re.fullmatch(r"\d{4,6} ن ت", cleaned):
            return _validation_result(cleaned, "Série NT", True, corr, "syntax_matched")

    return _validation_result(read_status="syntax_rejected")


def get_ocr_stack():
    """Initialise les modèles PaddleOCR v5/v3 locaux avec garde OpenBLAS/MKL-DNN sous Windows."""
    if not _OCR_MODELS:
        import torch

        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        from paddleocr import TextDetection, TextRecognition

        device_str = "gpu:0" if torch.cuda.is_available() else "cpu"
        _OCR_MODELS["det"] = TextDetection(
            model_name="PP-OCRv5_mobile_det",
            device=device_str,
            enable_mkldnn=False,
            unclip_ratio=1.1,
            box_thresh=0.4,
        )
        # Modèle Serveur PP-OCRv5 pour les chiffres et caractères latins haute précision
        try:
            _OCR_MODELS["srv"] = TextRecognition(
                model_name="PP-OCRv5_server_rec",
                device=device_str,
                enable_mkldnn=False,
            )
        except Exception:
            _OCR_MODELS["srv"] = TextRecognition(
                model_name="PP-OCRv5_mobile_rec",
                device=device_str,
                enable_mkldnn=False,
            )
        _OCR_MODELS["mob"] = _OCR_MODELS["srv"]
        # Modèles arabes v5 (primaire) + v3 (complémentaire sur plaques noires)
        try:
            _OCR_MODELS["ar5"] = TextRecognition(
                model_name="arabic_PP-OCRv5_mobile_rec",
                device=device_str,
                enable_mkldnn=False,
            )
        except Exception:
            _OCR_MODELS["ar5"] = None
        _OCR_MODELS["ar3"] = TextRecognition(
            model_name="arabic_PP-OCRv3_mobile_rec",
            device=device_str,
            enable_mkldnn=False,
        )
    return _OCR_MODELS


def get_paddle_recognizer():
    """Compatibilité ascendante : retourne le reconnaisseur arabe principal."""
    stack = get_ocr_stack()
    return stack["ar5"] or stack["ar3"]


def _split_by_two_widest_gaps(crop_bgr: np.ndarray) -> Optional[List[np.ndarray]]:
    """Sépare une plaque horizontale en [Gauche, Milieu arabe, Droite] via les 2 plus grands intervalles."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    thresh_flag = cv2.THRESH_BINARY if np.mean(gray) < 127 else cv2.THRESH_BINARY_INV
    _, bw = cv2.threshold(gray, 0, 255, thresh_flag + cv2.THRESH_OTSU)

    h, w = bw.shape
    inner = bw[int(0.15 * h):int(0.85 * h), :]
    col_sum = np.sum(inner > 0, axis=0)
    is_gap = col_sum <= max(1, int(0.06 * inner.shape[0]))

    gaps = []
    in_gap = False
    g_start = 0
    lo, hi = int(0.15 * w), int(0.85 * w)
    for x in range(lo, hi):
        if is_gap[x] and not in_gap:
            in_gap, g_start = True, x
        elif not is_gap[x] and in_gap:
            in_gap = False
            gaps.append((x - g_start, g_start, x))
    if in_gap:
        gaps.append((hi - g_start, g_start, hi))

    gaps.sort(reverse=True)
    chosen: List[int] = []
    for _, gs, ge in gaps:
        center = (gs + ge) // 2
        if all(abs(center - c) >= int(0.12 * w) for c in chosen):
            chosen.append(center)
        if len(chosen) == 2:
            break

    if len(chosen) < 2:
        smooth = np.convolve(col_sum.astype(np.float32), np.ones(3, dtype=np.float32) / 3.0, mode="same")
        left_reg = smooth[int(0.18 * w):int(0.46 * w)]
        right_reg = smooth[int(0.54 * w):int(0.82 * w)]
        if len(left_reg) == 0 or len(right_reg) == 0:
            return None
        left_c = int(0.18 * w) + int(np.argmin(left_reg))
        right_c = int(0.54 * w) + int(np.argmin(right_reg))
        if np.mean(col_sum[left_c:right_c]) < 0.05 * inner.shape[0]:
            return None
    else:
        left_c, right_c = sorted(chosen)
    return [
        crop_bgr[:, :min(w, left_c + 2)],
        crop_bgr[:, max(0, left_c - 1):min(w, right_c + 1)],
        crop_bgr[:, max(0, right_c - 2):],
    ]


def _predict_text(model: Any, crop_bgr: np.ndarray) -> Tuple[str, float]:
    if model is None:
        return "", 0.0
    resized = resize_keep_aspect(crop_bgr, target_height=48, min_width=0)
    if resized is None:
        return "", 0.0
    out = list(model.predict(input=resized, batch_size=1))
    if not out:
        return "", 0.0
    return str(out[0].get("rec_text", "")).strip(), float(out[0].get("rec_score", 0.0))


def _recognize_arabic_ensemble(stack: Dict[str, Any], crop_bgr: np.ndarray) -> Tuple[str, float]:
    """Combine arabic_PP-OCRv5 (prioritaire) et arabic_PP-OCRv3 sur un jeton ou une plaque."""
    t5, c5 = _predict_text(stack.get("ar5"), crop_bgr)
    t3, c3 = _predict_text(stack.get("ar3"), crop_bgr)

    if "تونس" in t5:
        return t5, c5
    if "تونس" in t3:
        return t3, c3

    has_ar5 = bool(re.search(r"[\u0600-\u06FF]", t5))
    has_ar3 = bool(re.search(r"[\u0600-\u06FF]", t3))
    if has_ar5 and (not has_ar3 or c5 >= c3 - 0.05):
        return t5, c5
    if has_ar3:
        return t3, c3
    return (t5, c5) if c5 >= c3 else (t3, c3)


def _recognize_single_variant(img_bgr: np.ndarray, stack: Dict[str, Any]) -> Tuple[str, float]:
    """Reconnaît une variante prétraitée via détection de jetons, interstice arabe et split 3 zones."""
    r96 = resize_keep_aspect(img_bgr, target_height=96, min_width=0)
    if r96 is None:
        return "", 0.0

    det_res = list(stack["det"].predict(input=r96, batch_size=1))
    polys = det_res[0].get("dt_polys", []) if det_res else []

    boxes = []
    for poly in polys:
        pts = np.array(poly, dtype=np.int32)
        tx1 = max(0, int(pts[:, 0].min()) - 2)
        ty1 = max(0, int(pts[:, 1].min()) - 2)
        tx2 = min(r96.shape[1], int(pts[:, 0].max()) + 2)
        ty2 = min(r96.shape[0], int(pts[:, 1].max()) + 2)
        if tx2 > tx1 + 6 and ty2 > ty1 + 6:
            boxes.append((tx1, ty1, tx2, ty2))

    if not boxes:
        boxes = [(0, 0, r96.shape[1], r96.shape[0])]
    boxes.sort(key=lambda b: b[0])

    max_h = max(b[3] - b[1] for b in boxes)
    boxes = [
        b for b in boxes
        if (b[3] - b[1]) >= 0.45 * max_h
        and not (len(boxes) > 1 and (b[3] - b[1]) < 0.65 * max_h and (b[2] - b[0]) > 0.6 * r96.shape[1])
    ] or boxes

    if len(boxes) == 1:
        bx1, by1, bx2, by2 = boxes[0]
        sub = r96[by1:by2, bx1:bx2]
        rect_sub, _ = rectify_plate_homography(sub)
        if rect_sub is not None:
            sub = rect_sub

        candidates: List[Tuple[str, float]] = []
        if ((bx2 - bx1) / max(1, by2 - by1)) > 2.2:
            parts = _split_by_two_widest_gaps(sub)
            if parts is not None:
                lt, lc = _predict_text(stack["srv"], parts[0])
                mt, mc = _recognize_arabic_ensemble(stack, parts[1])
                rt, rc = _predict_text(stack["srv"], parts[2])
                joined = " ".join(p for p in (lt, mt, rt) if p)
                if joined:
                    candidates.append((joined, float((lc + mc + rc) / 3.0)))

        w_ar, ca = _recognize_arabic_ensemble(stack, sub)
        w_srv, cs = _predict_text(stack["srv"], sub)
        if parts is not None and lt.isdigit() and rt.isdigit() and "تونس" in w_ar:
            # L'image prouve lt à gauche et rt à droite ; si w_ar confirme "تونس", corriger toute inversion RTL
            m_swap = re.fullmatch(r"(\d{1,4})\s*تونس\s*(\d{1,4})", w_ar.strip())
            if m_swap and (m_swap.group(2) == lt or m_swap.group(1) == rt):
                w_ar = f"{lt} تونس {rt}"
                ca = max(ca, float((lc + rc) / 2.0))
        if w_ar:
            candidates.append((w_ar, ca))
        if w_srv:
            candidates.append((w_srv, cs))
        return max(candidates, key=lambda item: _score_candidate(item[0], item[1])) if candidates else ("", 0.0)

    # Plusieurs boîtes détectées : inspecter aussi les grands interstices manqués entre deux blocs de chiffres
    tokens_out: List[str] = []
    confs: List[float] = []
    for idx, (tx1, ty1, tx2, ty2) in enumerate(boxes):
        tok_crop = r96[ty1:ty2, tx1:tx2]
        mt, mc = _predict_text(stack["srv"], tok_crop)
        at, ac = _recognize_arabic_ensemble(stack, tok_crop)
        if len(mt) > 10 and " " in mt:
            continue
        has_arabic = bool(re.search(r"[\u0600-\u06FF]", at))
        if has_arabic and (not mt.isdigit() or mc < 0.85) and ac >= 0.60:
            tokens_out.append(at)
            confs.append(ac)
        elif mt:
            tokens_out.append(mt)
            confs.append(mc)

        # Interstice entre deux blocs numériques (souvent "تونس" non détecté par det)
        if idx + 1 < len(boxes):
            nx1, ny1, nx2, ny2 = boxes[idx + 1]
            gap_w = nx1 - tx2
            if gap_w >= max(14, int(0.35 * max_h)):
                gy1 = max(0, min(ty1, ny1) - 2)
                gy2 = min(r96.shape[0], max(ty2, ny2) + 2)
                gap_crop = r96[gy1:gy2, max(0, tx2 - 2):min(r96.shape[1], nx1 + 2)]
                gt, gc = _recognize_arabic_ensemble(stack, gap_crop)
                if gt and re.search(r"[\u0600-\u06FF]", gt) and gc >= 0.55:
                    tokens_out.append(gt)
                    confs.append(gc)

    joined = " ".join(tokens_out)
    avg_conf = float(sum(confs) / len(confs)) if confs else 0.0
    return joined, avg_conf


def _score_candidate(text: str, conf: float) -> float:
    """Évalue un candidat OCR en combinant confiance, script arabe et validation syntaxique tunisienne."""
    if not text:
        return -1.0
    val = validate_tunisian_plate(text)
    bonus = 0.45 if val["is_valid"] else 0.0
    if re.search(r"[\u0600-\u06FF]", text):
        bonus += 0.12
    return float(conf + bonus)


def recognize_paddleocr(plate_bgr: np.ndarray) -> Tuple[str, float]:
    """OCR hybride multi-variantes : originale rectifiée + Top-Hat/Polarité auto-adaptative."""
    if plate_bgr is None or plate_bgr.size == 0:
        return "", 0.0
    try:
        stack = get_ocr_stack()
        txt_main, conf_main = _recognize_single_variant(plate_bgr, stack)
        best_txt, best_conf = txt_main, conf_main
        best_score = _score_candidate(txt_main, conf_main)

        # Sortie anticipée si la lecture principale valide déjà une plaque tunisienne à haute confiance
        if validate_tunisian_plate(txt_main)["is_valid"] and conf_main >= 0.85:
            return best_txt, float(best_conf)

        is_dark = detect_plate_polarity_is_dark(plate_bgr)
        pol_crop, _ = enhance_plate_morphology_and_polarity(plate_bgr)
        txt_pol, conf_pol = _recognize_single_variant(pol_crop, stack)
        score_pol = _score_candidate(txt_pol, conf_pol)

        if score_pol > best_score + (0.0 if is_dark else 0.05):
            best_txt, best_conf = txt_pol, conf_pol
            best_score = score_pol

        if not validate_tunisian_plate(best_txt)["is_valid"] and not is_dark and conf_main < 0.78:
            dark_forced, _ = enhance_plate_morphology_and_polarity(plate_bgr, force_polarity="dark")
            txt_df, conf_df = _recognize_single_variant(dark_forced, stack)
            if _score_candidate(txt_df, conf_df) > best_score:
                best_txt, best_conf = txt_df, conf_df

        return best_txt, float(best_conf)
    except Exception:
        return "", 0.0


def aggregate_track_mvcp(weighted_reads: List[Tuple[str, float]]) -> Tuple[str, float]:
    """Vote majoritaire par position de caractère (MVCP) sur les lectures d'une piste."""
    if not weighted_reads:
        return "", 0.0
    if len(weighted_reads) == 1:
        return weighted_reads[0][0], 1.0

    total_weight = sum(max(0.01, w) for _, w in weighted_reads)
    # 1. Si des lectures valides de Série Normale existent, voter slot par slot (gauche, marqueur, droite)
    std_slots = []
    for txt, w in weighted_reads:
        v = validate_tunisian_plate(txt)
        if v["is_valid"] and v["plate_format"] == "Série Normale":
            parts = v["cleaned_plate"].split(" ")
            if len(parts) == 3:
                std_slots.append((parts[0], parts[1], parts[2], max(0.01, w)))

    if std_slots:
        def _vote_slot(items_with_w: List[Tuple[str, float]]) -> str:
            len_scores: Dict[int, float] = defaultdict(float)
            for s, w in items_with_w:
                len_scores[len(s)] += w
            target_len = max(len_scores, key=len_scores.get)
            aligned = [(s, w) for s, w in items_with_w if len(s) == target_len]
            chars = []
            for pos in range(target_len):
                ch_scores: Dict[str, float] = defaultdict(float)
                for s, w in aligned:
                    ch_scores[s[pos]] += w
                chars.append(max(ch_scores, key=ch_scores.get))
            return "".join(chars)

        left_s = _vote_slot([(a, w) for a, _, _, w in std_slots])
        marker_scores: Dict[str, float] = defaultdict(float)
        for _, m, _, w in std_slots:
            marker_scores[m] += w
        mid_s = max(marker_scores, key=marker_scores.get)
        right_s = _vote_slot([(c, w) for _, _, c, w in std_slots])
        reconstructed = f"{left_s} {mid_s} {right_s}"

        # Confiance de stabilité basée sur le poids des lectures compatibles
        agree_w = sum(w for txt, w in weighted_reads if validate_tunisian_plate(txt).get("cleaned_plate") == reconstructed)
        if agree_w == 0:
            agree_w = sum(w for _, _, _, w in std_slots)
        return reconstructed, float(min(1.0, agree_w / total_weight))

    # 2. Vote MVCP générique par longueur dominante sur chaînes normalisées
    norm_reads = [(re.sub(r"\s+", " ", t.strip()), max(0.01, w)) for t, w in weighted_reads if t.strip()]
    if not norm_reads:
        return "", 0.0

    len_scores: Dict[int, float] = defaultdict(float)
    for txt, w in norm_reads:
        len_scores[len(txt)] += w
    dom_len = max(len_scores, key=len_scores.get)
    same_len = [(txt, w) for txt, w in norm_reads if len(txt) == dom_len]

    out_chars = []
    for pos in range(dom_len):
        ch_w: Dict[str, float] = defaultdict(float)
        for txt, w in same_len:
            ch_w[txt[pos]] += w
        out_chars.append(max(ch_w, key=ch_w.get))
    mvcp_str = re.sub(r"\s+", " ", "".join(out_chars).strip())

    # Repli si l'assemblage caractère par caractère produit une chaîne absurde par rapport au vote global
    whole_scores: Dict[str, float] = defaultdict(float)
    for txt, w in norm_reads:
        whole_scores[txt] += w
    best_whole = max(whole_scores, key=whole_scores.get)
    if validate_tunisian_plate(best_whole)["is_valid"] and not validate_tunisian_plate(mvcp_str)["is_valid"]:
        mvcp_str = best_whole

    agree_ratio = min(1.0, sum(w for t, w in norm_reads if t == mvcp_str) / total_weight)
    if agree_ratio == 0.0:
        agree_ratio = min(1.0, sum(w for _, w in same_len) / total_weight)
    return mvcp_str, float(agree_ratio)


def levenshtein_distance(reference: str, hypothesis: str) -> int:
    """Distance d'édition caractère par caractère (pour le calcul du CER)."""
    ref, hyp = str(reference), str(hypothesis)
    rows, cols = len(ref) + 1, len(hyp) + 1
    dp = np.zeros((rows, cols), dtype=np.int32)
    dp[:, 0] = np.arange(rows)
    dp[0, :] = np.arange(cols)
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return int(dp[-1, -1])


def calculate_ocr_metrics(
    results_df: pd.DataFrame,
    gt_col: str = "ground_truth",
    pred_col: str = "prediction",
) -> Dict[str, Any]:
    """Calcule Exact Match, CER, Character Accuracy, confiance moyenne et temps moyen."""
    if len(results_df) == 0:
        return {"samples": 0, "exact_match_accuracy": np.nan, "cer": np.nan, "character_accuracy": np.nan}

    exact = float((results_df[gt_col].astype(str) == results_df[pred_col].astype(str)).mean())
    total_dist = sum(
        levenshtein_distance(gt, pr)
        for gt, pr in zip(results_df[gt_col], results_df[pred_col])
    )
    total_chars = sum(max(len(str(gt)), 1) for gt in results_df[gt_col])
    cer = float(total_dist / total_chars)
    return {
        "samples": len(results_df),
        "exact_match_accuracy": exact,
        "cer": cer,
        "character_accuracy": float(max(0.0, 1.0 - cer)),
        "mean_confidence": float(results_df["confidence"].mean()) if "confidence" in results_df else np.nan,
        "mean_time_ms": float(results_df["time_ms"].mean()) if "time_ms" in results_df else np.nan,
    }
