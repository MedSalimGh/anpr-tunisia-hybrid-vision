"""Étape 1 : Amélioration avancée de la scène (Courbe Zero-DCE++, Retinex multi-échelle économe en RAM, anti-reflets, CLAHE LAB)."""

import cv2
import numpy as np


def _apply_zero_dce_curve(image_bgr: np.ndarray, num_iters: int = 6) -> np.ndarray:
    """Rehaussement inspiré de Zero-DCE++ : courbe quadratique calculée en place à faible empreinte mémoire."""
    h, w = image_bgr.shape[:2]
    proxy_w = max(64, min(320, w))
    proxy_h = max(48, int(h * (proxy_w / max(1, w))))

    small = cv2.resize(image_bgr, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    small *= (1.0 / 255.0)
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    illum = cv2.GaussianBlur(gray_small, (0, 0), sigmaX=max(3.0, proxy_w * 0.04))

    alpha_small = np.clip((0.48 - illum) * 2.1, -0.35, 0.90).astype(np.float32)
    alpha = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]

    out = image_bgr.astype(np.float32)
    out *= (1.0 / 255.0)
    tmp = np.empty_like(out)
    for _ in range(num_iters):
        # out += alpha * out * (1.0 - out) sans multiplier les allocations
        np.subtract(1.0, out, out=tmp)
        tmp *= out
        tmp *= alpha
        out += tmp
    out *= 255.0
    np.clip(out, 0.0, 255.0, out=out)
    return out.astype(np.uint8)


def _apply_fast_retinex_luma(l_ch: np.ndarray, strength: float = 0.28) -> np.ndarray:
    """Retinex multi-échelle rapide et léger (enveloppe d'illumination calculée à demi-résolution)."""
    h, w = l_ch.shape[:2]
    half_w, half_h = max(32, w // 2), max(32, h // 2)
    l_small = cv2.resize(l_ch, (half_w, half_h), interpolation=cv2.INTER_AREA).astype(np.float32) + 1.0

    b1 = cv2.GaussianBlur(l_small, (0, 0), sigmaX=3.0) + 1.0
    b2 = cv2.GaussianBlur(l_small, (0, 0), sigmaX=10.0) + 1.0
    b3 = cv2.GaussianBlur(l_small, (0, 0), sigmaX=24.0) + 1.0

    illum_log_small = (np.log(b1) + np.log(b2) + np.log(b3)) * (1.0 / 3.0)
    illum_log = cv2.resize(illum_log_small, (w, h), interpolation=cv2.INTER_LINEAR)

    msr = np.log(l_ch.astype(np.float32) + 1.0)
    msr -= illum_log
    lo, hi = np.percentile(msr, (1.5, 98.5))
    if hi - lo < 1e-4:
        return l_ch
    msr -= lo
    msr *= (255.0 / (hi - lo))
    np.clip(msr, 0.0, 255.0, out=msr)
    blended = cv2.addWeighted(l_ch.astype(np.float32), 1.0 - strength, msr, strength, 0.0)
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _suppress_specular_glare(l_ch: np.ndarray, high_thresh: float = 235.0) -> np.ndarray:
    """Atténue les reflets spéculaires (phares, carrosserie) tout en préservant le texte."""
    l_f = l_ch.astype(np.float32)
    mask = l_f > high_thresh
    if not np.any(mask):
        return l_ch
    l_f[mask] = high_thresh + (l_f[mask] - high_thresh) * 0.35
    return np.clip(l_f, 0.0, 255.0).astype(np.uint8)


def enhance_scene_image(
    image_bgr: np.ndarray,
    apply_denoise: bool = True,
    gamma_threshold: float = 105.0,
    enable_zero_dce_curve: bool = True,
    enable_msrcr: bool = True,
    enable_glare_suppression: bool = True,
    shadow_luma_cutoff: float = 75.0,
    shadow_ratio_threshold: float = 0.18,
) -> np.ndarray:
    """Améliore une trame : Zero-DCE++ courbe adaptative, Retinex ombres, anti-reflets et CLAHE LAB."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("L'image d'entrée est vide ou invalide.")

    work = image_bgr
    if apply_denoise:
        work = cv2.bilateralFilter(work, d=5, sigmaColor=30, sigmaSpace=30)

    lab_init = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_init = lab_init[:, :, 0]
    mean_l = float(np.mean(l_init))
    shadow_ratio = float(np.mean(l_init < shadow_luma_cutoff))

    if enable_zero_dce_curve and (mean_l < gamma_threshold or shadow_ratio >= shadow_ratio_threshold):
        work = _apply_zero_dce_curve(work, num_iters=6)

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    if enable_msrcr:
        retinex_strength = 0.32 if (mean_l < gamma_threshold or shadow_ratio >= shadow_ratio_threshold) else 0.16
        l_ch = _apply_fast_retinex_luma(l_ch, strength=retinex_strength)

    if enable_glare_suppression:
        l_ch = _suppress_specular_glare(l_ch)

    mean_post = float(np.mean(l_ch))
    if 1.0 < mean_post < 95.0:
        gamma = float(np.clip(np.log(115.0 / 255.0) / np.log(mean_post / 255.0), 0.55, 1.0))
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        l_ch = cv2.LUT(l_ch, lut)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)

    merged = cv2.merge([l_enhanced, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
