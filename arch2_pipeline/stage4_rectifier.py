"""Étape 4 : Rectification 4 points (Homographie), Top-Hat/Polarité, Défloutage Wiener & Super-Résolution Multi-Trames."""

from typing import List, Optional, Tuple
import cv2
import numpy as np


def resize_keep_aspect(
    image: np.ndarray,
    target_height: int = 64,
    min_width: int = 192,
) -> Optional[np.ndarray]:
    """Redimensionne la plaque en préservant le ratio (INTER_LANCZOS4 si agrandissement)."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return None
    scale = target_height / h
    new_w = max(int(round(w * scale)), min_width)
    interp = cv2.INTER_LANCZOS4 if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(image, (new_w, target_height), interpolation=interp)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 sommets [Haut-Gauche, Haut-Droite, Bas-Droite, Bas-Gauche]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def rectify_plate_homography(plate_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """Redressement 3D par homographie 4 points (quadrilatère) avec repli affine minAreaRect."""
    if plate_bgr is None or plate_bgr.size == 0:
        return None, 0.0

    h, w = plate_bgr.shape[:2]
    if h < 12 or w < 24:
        return plate_bgr, 0.0

    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 5, 40, 40)
    edges = cv2.Canny(smooth, 45, 145)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return plate_bgr, 0.0

    plate_area = float(h * w)
    # 1. Recherche d'un vrai quadrilatère externe (>= 52% de l'aire pour ne jamais rogner les chiffres)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(cnt)
        if area < 0.52 * plate_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            src = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
            top_w = float(np.linalg.norm(src[1] - src[0]))
            bot_w = float(np.linalg.norm(src[2] - src[3]))
            left_h = float(np.linalg.norm(src[3] - src[0]))
            right_h = float(np.linalg.norm(src[2] - src[1]))
            out_w = int(round(max(top_w, bot_w)))
            out_h = int(round(max(left_h, right_h)))
            if out_w >= int(0.75 * w) and out_h >= int(0.65 * h):
                ratio = out_w / max(1.0, float(out_h))
                if 1.6 <= ratio <= 7.0:
                    dst = np.array(
                        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                        dtype=np.float32,
                    )
                    h_mat = cv2.getPerspectiveTransform(src, dst)
                    warped = cv2.warpPerspective(
                        plate_bgr,
                        h_mat,
                        (out_w, out_h),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    dy = float(src[1][1] - src[0][1])
                    dx = max(1.0, float(src[1][0] - src[0][0]))
                    angle_deg = float(np.degrees(np.arctan2(dy, dx)))
                    return warped, angle_deg

    # 2. Repli par angle minimal du contour principal (rotation affine 2D)
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.15 * plate_area:
        return plate_bgr, 0.0

    angle = float(cv2.minAreaRect(largest)[2])
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0

    if abs(angle) < 1.5 or abs(angle) > 22.0:
        return plate_bgr, 0.0

    rot_matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        plate_bgr,
        rot_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def rectify_plate_perspective(plate_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """Compatibilité ascendante : applique la rectification par homographie 4 points + repli affine."""
    return rectify_plate_homography(plate_bgr)


def compute_sharpness_score(plate_bgr: np.ndarray) -> float:
    """Score combiné de netteté (Variance Laplacien + Tenengrad) pondéré par la résolution."""
    if plate_bgr is None or plate_bgr.size == 0:
        return 0.0
    h, w = plate_bgr.shape[:2]
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY) if plate_bgr.ndim == 3 else plate_bgr
    std_norm = cv2.resize(gray, (160, 48), interpolation=cv2.INTER_AREA) if (w != 160 or h != 48) else gray
    lap_var = float(cv2.Laplacian(std_norm, cv2.CV_32F).var())
    gx = cv2.Sobel(std_norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(std_norm, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    res_factor = min(2.0, max(0.35, h / 32.0))
    return float((lap_var * 0.6 + tenengrad * 0.04) * res_factor)


def detect_plate_polarity_is_dark(plate_bgr: np.ndarray) -> bool:
    """Détermine si la plaque a un fond sombre avec texte clair (typique des séries tunisiennes)."""
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY) if plate_bgr.ndim == 3 else plate_bgr
    # La médiane globale d'une plaque à fond noir (80% de surface sombre) reste < 115
    h, w = gray.shape[:2]
    inner = gray[int(0.1 * h):max(1, int(0.9 * h)), int(0.05 * w):max(1, int(0.95 * w))]
    sample = inner if inner.size > 0 else gray
    return float(np.median(sample)) < 118.0


def deblur_wiener_plate(plate_bgr: np.ndarray, ksize: int = 3, snr: float = 18.0) -> np.ndarray:
    """Déconvolution Wiener légère en domaine fréquentiel pour atténuer le flou de mouvement."""
    if plate_bgr is None or plate_bgr.size == 0:
        return plate_bgr
    h, w = plate_bgr.shape[:2]
    if h < 10 or w < 10:
        return plate_bgr

    # Filtre de Wiener appliqué sur la luminance Y pour préserver la colorimétrie
    ycrcb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) / 255.0

    psf = np.zeros((h, w), dtype=np.float32)
    half = ksize // 2
    cy, cx = h // 2, w // 2
    psf[max(0, cy - half):min(h, cy + half + 1), max(0, cx - half):min(w, cx + half + 1)] = 1.0
    # Légère pondération horizontale (mouvement véhicule)
    psf = cv2.GaussianBlur(psf, (ksize, ksize), 0.75)
    psf_sum = float(np.sum(psf))
    if psf_sum > 0:
        psf /= psf_sum
    psf = np.fft.ifftshift(psf)

    y_fft = np.fft.fft2(y)
    h_fft = np.fft.fft2(psf)
    wiener = np.conj(h_fft) / (np.abs(h_fft) ** 2 + (1.0 / max(1.0, snr)))
    restored = np.real(np.fft.ifft2(y_fft * wiener))
    # Fusion équilibrée (55% déconvolué + 45% original) pour restaurer la netteté des traits fins
    blended = np.clip((0.55 * restored + 0.45 * y) * 255.0, 0, 255).astype(np.uint8)
    ycrcb[:, :, 0] = blended
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def enhance_plate_morphology_and_polarity(
    plate_bgr: np.ndarray,
    force_polarity: Optional[str] = None,
) -> Tuple[np.ndarray, bool]:
    """Top-Hat + inversion de polarité pour plaques noires tunisiennes, ou Black-Hat pour plaques claires."""
    if plate_bgr is None or plate_bgr.size == 0:
        return plate_bgr, False

    is_dark = (
        True if force_polarity == "dark"
        else False if force_polarity == "light"
        else detect_plate_polarity_is_dark(plate_bgr)
    )
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    h = gray.shape[0]
    k_dim = max(7, min(19, (int(h * 0.22) | 1)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_dim, k_dim))

    if is_dark:
        # Top-Hat extrait les glyphes blancs sur fond noir puis inversion en texte noir sur fond blanc
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        boosted = cv2.addWeighted(gray, 0.75, tophat, 0.90, 0)
        normalized = cv2.bitwise_not(boosted)
    else:
        # Black-Hat renforce les glyphes sombres sur fond blanc/jaune
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        normalized = cv2.subtract(gray, cv2.convertScaleAbs(blackhat, alpha=0.45))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))
    clahe_img = clahe.apply(normalized)
    return cv2.cvtColor(clahe_img, cv2.COLOR_GRAY2BGR), is_dark


def fuse_multiframe_plates(
    crops_bgr: List[np.ndarray],
    target_height: int = 80,
) -> Optional[np.ndarray]:
    """Super-résolution multi-trames (MFSR) : alignement sous-pixel ECC et fusion pondérée par netteté."""
    valid = [c for c in crops_bgr if c is not None and c.size > 0 and c.shape[0] >= 8 and c.shape[1] >= 16]
    if not valid:
        return None
    if len(valid) == 1:
        return resize_keep_aspect(valid[0], target_height=target_height, min_width=0)

    scored = sorted(
        [(compute_sharpness_score(c), c) for c in valid],
        key=lambda x: x[0],
        reverse=True,
    )
    ref_score, ref_crop = scored[0]
    ref_up = resize_keep_aspect(ref_crop, target_height=target_height, min_width=0)
    if ref_up is None:
        return None

    rh, rw = ref_up.shape[:2]
    ref_gray = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    acc = ref_up.astype(np.float32) * max(1.0, ref_score)
    total_w = max(1.0, ref_score)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)

    for score, crop in scored[1:5]:
        cand = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_CUBIC)
        cand_gray = cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        warp_mat = np.eye(2, 3, dtype=np.float32)
        try:
            _, warp_mat = cv2.findTransformECC(
                ref_gray,
                cand_gray,
                warp_mat,
                cv2.MOTION_AFFINE,
                criteria,
            )
            aligned = cv2.warpAffine(
                cand,
                warp_mat,
                (rw, rh),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            w_val = max(0.25, score * 0.85)
            acc += aligned.astype(np.float32) * w_val
            total_w += w_val
        except cv2.error:
            continue

    fused = np.clip(acc / total_w, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(fused, (0, 0), sigmaX=0.9)
    return cv2.addWeighted(fused, 1.30, blurred, -0.30, 0)


def binarize_plate_adaptive(plate_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Applique une binarisation adaptative gaussienne pour inspection des caractères."""
    if plate_bgr is None or plate_bgr.size == 0:
        return None
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 5
    )


def preprocess_plate(
    plate_bgr: np.ndarray,
    mode: str = "enhanced",
    target_height: int = 64,
    min_width: int = 192,
    enable_homography: bool = True,
    enable_deblur_sr: bool = True,
) -> Optional[np.ndarray]:
    """Prétraitement complet de la vignette : Homographie -> SR/Défloutage Wiener -> CLAHE + Unsharp."""
    if plate_bgr is None or plate_bgr.size == 0:
        return None

    work = plate_bgr
    if mode == "enhanced" and enable_homography:
        rectified, _ = rectify_plate_homography(work)
        if rectified is not None:
            work = rectified

    if mode == "enhanced" and enable_deblur_sr and work.shape[0] < 40:
        # Super-résolution préalable + défloutage sur très petites vignettes
        up2 = resize_keep_aspect(work, target_height=max(target_height, 80), min_width=min_width)
        if up2 is not None:
            work = deblur_wiener_plate(up2, ksize=3, snr=18.0)

    resized = resize_keep_aspect(work, target_height=target_height, min_width=min_width)
    if resized is None or mode == "raw":
        return resized

    if mode != "enhanced":
        raise ValueError("mode doit être 'raw' ou 'enhanced'")

    if enable_deblur_sr:
        resized = deblur_wiener_plate(resized, ksize=3, snr=20.0)

    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)
