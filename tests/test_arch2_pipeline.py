"""Tests unitaires complets pour le pipeline Architecture 2 amélioré (sans dépendance réseau)."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arch2_pipeline.stage1_enhancer import enhance_scene_image
from arch2_pipeline.stage2_vehicle_detector import generate_sahi_tiles
from arch2_pipeline.stage3_plate_detector import (
    calculate_iou,
    crop_with_padding,
    non_max_suppression_boxes,
)
from arch2_pipeline.stage4_rectifier import (
    binarize_plate_adaptive,
    compute_sharpness_score,
    deblur_wiener_plate,
    detect_plate_polarity_is_dark,
    enhance_plate_morphology_and_polarity,
    fuse_multiframe_plates,
    preprocess_plate,
    rectify_plate_homography,
    resize_keep_aspect,
)
from arch2_pipeline.stage5_ocr_validator import (
    aggregate_track_mvcp,
    levenshtein_distance,
    validate_tunisian_plate,
)
from arch2_pipeline.pipeline_runner import KalmanBoxTracker, analyze_image


class TestValidateTunisianPlate(unittest.TestCase):
    def test_serie_normale_arabic_digits_and_bidi(self):
        res = validate_tunisian_plate("\u200f١٢\u200e تونسْ ٣٤٥٦")
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["plate_format"], "Série Normale")
        self.assertEqual(res["cleaned_plate"], "12 تونس 3456")
        self.assertFalse(res["correction_applied"])

    def test_regime_suspensif_with_substitution(self):
        res = validate_tunisian_plate("RS I234O")
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["plate_format"], "Régime Suspensif")
        self.assertEqual(res["cleaned_plate"], "RS 12340")
        self.assertTrue(res["correction_applied"])

    def test_etatique_and_nt(self):
        res = validate_tunisian_plate("12 / 3456")
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["plate_format"], "Étatique")
        self.assertEqual(res["cleaned_plate"], "12/3456")

        nt1 = validate_tunisian_plate("267015 نت")
        self.assertTrue(nt1["is_valid"])
        self.assertEqual(nt1["plate_format"], "Série NT")
        self.assertEqual(nt1["cleaned_plate"], "267015 ن ت")

        nt2 = validate_tunisian_plate("ن ت 211173")
        self.assertTrue(nt2["is_valid"])
        self.assertEqual(nt2["cleaned_plate"], "211173 ن ت")

    def test_unreadable_and_rejected(self):
        self.assertEqual(validate_tunisian_plate(None)["read_status"], "unreadable")
        self.assertEqual(validate_tunisian_plate("   ")["read_status"], "unreadable")
        rej = validate_tunisian_plate("CT 630HC")
        self.assertFalse(rej["is_valid"])
        self.assertEqual(rej["read_status"], "syntax_rejected")


class TestGeometryAndDeduplication(unittest.TestCase):
    def test_pre_ocr_nms_suppresses_duplicate_plate_boxes(self):
        dets = [
            {"bbox": [100, 200, 220, 240], "conf": 0.92, "vehicle_idx": 0},
            {"bbox": [104, 202, 222, 241], "conf": 0.85, "vehicle_idx": 1},
            {"bbox": [180, 205, 218, 238], "conf": 0.80, "vehicle_idx": 0},
            {"bbox": [500, 200, 620, 240], "conf": 0.88, "vehicle_idx": 2},
        ]
        kept = non_max_suppression_boxes(dets, iou_thresh=0.50, iomin_thresh=0.70)
        self.assertEqual(len(kept), 2)
        self.assertGreater(calculate_iou(dets[0]["bbox"], dets[1]["bbox"]), 0.7)

    def test_crop_with_padding_clamps_bounds(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        crop, box = crop_with_padding(img, 0, 0, 50, 40, pad_ratio=0.10)
        self.assertIsNotNone(crop)
        self.assertEqual(box[0], 0)
        self.assertEqual(box[1], 0)

    def test_sahi_tiling_covers_full_image(self):
        tiles = generate_sahi_tiles(1280, 720, rows=2, cols=2, overlap_ratio=0.20)
        self.assertEqual(len(tiles), 4)
        self.assertEqual(tiles[0][0], 0)
        self.assertEqual(tiles[-1][2], 1280)
        self.assertEqual(tiles[-1][3], 720)


class TestEnhancementAndPreprocessing(unittest.TestCase):
    def test_stage1_enhancer_handles_dark_frame_with_zero_dce_and_retinex(self):
        dark = np.full((120, 160, 3), 25, dtype=np.uint8)
        enhanced = enhance_scene_image(dark)
        self.assertEqual(enhanced.shape, dark.shape)
        self.assertGreater(enhanced.mean(), dark.mean())

    def test_stage4_homography_tophat_polarity_wiener_and_mfsr(self):
        dark_plate = np.full((36, 144, 3), 18, dtype=np.uint8)
        cv2.putText(dark_plate, "231", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        self.assertTrue(detect_plate_polarity_is_dark(dark_plate))

        inverted, is_dark = enhance_plate_morphology_and_polarity(dark_plate)
        self.assertTrue(is_dark)
        self.assertGreater(float(np.median(inverted)), 150.0)

        rect, _ = rectify_plate_homography(dark_plate)
        self.assertIsNotNone(rect)

        deblurred = deblur_wiener_plate(dark_plate)
        self.assertEqual(deblurred.shape, dark_plate.shape)

        fused = fuse_multiframe_plates([dark_plate, dark_plate.copy(), dark_plate.copy()], target_height=64)
        self.assertIsNotNone(fused)
        self.assertEqual(fused.shape[0], 64)

        self.assertGreater(compute_sharpness_score(dark_plate), 0.0)

    def test_stage4_preprocessing_and_binarization(self):
        plate = np.random.randint(0, 255, (30, 120, 3), dtype=np.uint8)
        resized = resize_keep_aspect(plate, target_height=64, min_width=192)
        self.assertEqual(resized.shape[0], 64)
        self.assertGreaterEqual(resized.shape[1], 192)
        pre = preprocess_plate(plate, mode="enhanced")
        binary = binarize_plate_adaptive(pre)
        self.assertEqual(binary.ndim, 2)


class TestTrackingAndMVCP(unittest.TestCase):
    def test_kalman_tracker_predict_and_update(self):
        kf = KalmanBoxTracker([100, 100, 220, 140])
        pred1 = kf.predict()
        self.assertEqual(len(pred1), 4)
        kf.update([108, 102, 228, 142])
        pred2 = kf.predict()
        self.assertGreater(pred2[0], 100)

    def test_mvcp_reconstructs_noisy_reads(self):
        reads = [
            ("231 تونس 988", 0.8),
            ("230 تونس 989", 0.8),
            ("231 تونس 989", 1.2),
        ]
        best, stability = aggregate_track_mvcp(reads)
        self.assertEqual(best, "231 تونس 989")
        self.assertGreater(stability, 0.3)

    def test_analyze_image_empty_scene_no_crash(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        mock_veh = MagicMock()
        mock_box_container = MagicMock()
        mock_box_container.boxes = None
        mock_veh.predict.return_value = [mock_box_container]
        mock_plate = MagicMock()
        mock_plate.predict.return_value = [mock_box_container]

        res = analyze_image(frame, mock_veh, mock_plate, device="cpu", include_stage_images=True)
        self.assertEqual(res["vehicle_count"], 0)
        self.assertEqual(res["plate_count"], 0)
        self.assertTrue(len(res["output_image_b64"]) > 0)

    def test_levenshtein_distance(self):
        self.assertEqual(levenshtein_distance("143 تونس 2555", "143 تونس 2555"), 0)
        self.assertEqual(levenshtein_distance("1234", "1284"), 1)


if __name__ == "__main__":
    unittest.main()
