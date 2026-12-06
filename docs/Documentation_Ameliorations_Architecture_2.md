# Documentation Technique — Améliorations SOTA de l'Architecture 2 (ANPR Tunisien)

> **Projet :** Reconnaissance Automatique de Plaques d'Immatriculation Tunisiennes (ANPR)  
> **Architecture concernée :** Architecture 2 (`arch2_pipeline/` — Pipeline Python modulaire 100 % hors-ligne)  
> **Date de mise à niveau :** Décembre 2026  

---

## 1. Diagnostic initial : pourquoi l'Architecture 1 gardait un avantage ?

Avant cette mise à niveau, la comparaison sur les **41 trames clés** ([`comparison_41_frames_baseline.json`](arch2_outputs/comparison_41_frames_baseline.json)) montrait que l'Architecture 2 éliminait efficacement les doublons (`26` supprimés pré-OCR), mais restait en retrait sur trois points face à Roboflow + Google Vision OCR :

1. **Prétraitement de l'étape 4 désactivé par défaut :** dans `config.py`, `preprocess_mode` était réglé sur `"raw"` et l'étape 1 (`enhance_scene_image`) ne s'exécutait que si la luminance globale de l'image tombait sous `85.0`, ignorant les plaques situées à l'ombre d'un pare-chocs en plein jour.
2. **Détection limitée aux boîtes standard basse résolution :** absence de découpage multi-tuiles pour les véhicules lointains, et redressement limité à une rotation affine 2D sans correction de perspective ni traitement morphologique spécifique aux plaques tunisiennes blanc-sur-noir.
3. **Moteur OCR arabe d'ancienne génération et échantillonnage vidéo fixe :** utilisation d'`arabic_PP-OCRv3_mobile_rec` + `PP-OCRv5_mobile_rec` et appels OCR fixes toutes les 5 trames (`ocr_interval = 5`) sans filtre de netteté ni fusion multi-trames.

---

## 2. Synthèse des Améliorations Computer Vision Implémentées (2024–2025)

| Étape | Technique implémentée | Source / Référence CV | Fichier & Fonctions clés |
| :--- | :--- | :--- | :--- |
| **Étape 1** | **Courbe d'exposition Zero-DCE++** (calculée sur proxy basse résolution en place) | Guo et al., *CVPR 2020* / Li et al., *TPAMI 2021* | `arch2_pipeline/stage1_enhancer.py` (`_apply_zero_dce_curve`) |
| **Étape 1** | **Retinex Multi-Échelle (MSR)** en demi-résolution sur `L*` + **Anti-reflets spéculaires** | Land / Jobson MSRCR, traitement dynamique ombres/phares | `stage1_enhancer.py` (`_apply_fast_retinex_luma`, `_suppress_specular_glare`) |
| **Étape 1** | **Déclenchement sensible aux ombres (`shadow_ratio`)** même en scène diurne | Analyse locale d'histogramme `L* < 75` | `config.py`, `pipeline_runner.py` (`_prepare_detect_input`) |
| **Étape 2** | **SAHI (*Slicing Aided Hyper Inference*)** grille chevauchante `2×2` + passe `imgsz=960` | Akyon et al., *ICIP 2022* (petits objets & véhicules lointains) | `stage2_vehicle_detector.py` (`generate_sahi_tiles`, `detect_vehicles`) |
| **Étape 3** | **Zoom sous-ROI pare-chocs** (65 % inférieurs du véhicule en repli) + **Passe pleine trame** + **NMS pré-OCR (IoU + IoMin)** | Pipeline ANPR multi-échelle sans doublons | `stage3_plate_detector.py` (`detect_plates_with_dedup`) |
| **Étape 4** | **Homographie perspective 4 points** (`approxPolyDP` + `warpPerspective`) avec repli affine | Rectification frontale type WPOD-NET / quadrilatère | `stage4_rectifier.py` (`rectify_plate_homography`) |
| **Étape 4** | **Top-Hat / Black-Hat morphologique + Inversion automatique de polarité** (blanc-sur-noir $\rightarrow$ noir-sur-blanc) | Prétraitement standard plaques sombres (Maghreb / Moyen-Orient) | `stage4_rectifier.py` (`detect_plate_polarity_is_dark`, `enhance_plate_morphology_and_polarity`) |
| **Étape 4** | **Déconvolution de Wiener** fréquentielle + **Suréchantillonnage Lanczos** (`< 40 px`) | Restauration flou de mouvement véhicule | `stage4_rectifier.py` (`deblur_wiener_plate`, `preprocess_plate`) |
| **Étape 4** | **Score de netteté Laplacien + Tenengrad** & **Super-Résolution Multi-Trames (MFSR)** via `findTransformECC` | *UFPR-SR-Plates 2025* / recalage sous-pixel multi-trames | `stage4_rectifier.py` (`compute_sharpness_score`, `fuse_multiframe_plates`) |
| **Étape 5** | **`PP-OCRv5_server_rec`** + **Ensemble `arabic_PP-OCRv5_mobile_rec` + `arabic_PP-OCRv3_mobile_rec`** | PaddleOCR 3.7 / PP-OCRv5 (2025) | `stage5_ocr_validator.py` (`get_ocr_stack`, `_recognize_arabic_ensemble`) |
| **Étape 5** | **Inspecteur d'interstice arabe** + **Multi-variantes auto-polarité** + **Garde ordre gauche $\rightarrow$ droite** | Fusion hybride arabe/latin contrainte par grammaire tunisienne | `stage5_ocr_validator.py` (`_recognize_single_variant`, `recognize_paddleocr`) |
| **Étape 5 / Vidéo** | **Vote Majoritaire par Position de Caractère (MVCP)** par slot grammatical | *UFPR-SR-Plates 2025* / alignement positionnel | `stage5_ocr_validator.py` (`aggregate_track_mvcp`) |
| **Suivi Vidéo** | **ByteTrack 2 passes + Filtre de Kalman 8 états** & **Planification OCR guidée par la netteté** | Zhang et al., *ECCV 2022 (ByteTrack)* | `pipeline_runner.py` (`KalmanBoxTracker`, `run_video_pipeline`) |

---

## 3. Détails d'Implémentation par Étape

### 3.1 Étape 1 — Scène complète (`arch2_pipeline/stage1_enhancer.py`)
- **Courbe récursive inspirée de Zero-DCE++ (`_apply_zero_dce_curve`) :** estime une carte d'illumination lissée à résolution réduite (`max 320 px` de large), calcule la carte de paramètres $\alpha \in [-0.35, +0.90]$ puis applique 6 itérations de la courbe quadratique $I_{t+1} = I_t + \alpha \cdot I_t (1 - I_t)$ en arithmétique en place (*in-place*) afin de limiter l'empreinte RAM sur CPU.
- **Retinex Multi-Échelle économe en mémoire (`_apply_fast_retinex_luma`) :** calcule l'enveloppe d'illumination multi-échelle ($\sigma \in \{3, 10, 24\}$) à demi-résolution avant soustraction logarithmique sur `L*` et normalisation robuste par percentiles `(1.5 %, 98.5 %)`.
- **Suppression des reflets spéculaires (`_suppress_specular_glare`) :** compresse doucement les hautes lumières (`L* > 235`) causées par les phares et carrosseries chromées lors du car meet.

### 3.2 Étapes 2 & 3 — Véhicules et Plaques (`stage2_vehicle_detector.py`, `stage3_plate_detector.py`)
- **SAHI intégré sans dépendance externe (`generate_sahi_tiles`) :** découpe les trames HD en grille chevauchante `2×2` (recouvrement de `20 %`), exécute `yolo11n.pt` sur chaque tuile en complément de la passe globale (`imgsz=960`), puis fusionne toutes les détections par NMS (IoU `0.55`, IoMin `0.80`).
- **Sous-ROI pare-chocs & passe pleine trame (`detect_plates_with_dedup`) :** si le détecteur de plaques ne trouve rien sur l'image complète d'un véhicule, un zoom automatique est effectué sur les `65 %` inférieurs du véhicule (zone de pare-chocs). La passe pleine trame (`always_full_frame_plate_pass = True`) rattrape les plaques dont le véhicule n'aurait pas été détecté.

### 3.3 Étape 4 — Rectification, Polarité, Défloutage & Super-Résolution (`stage4_rectifier.py`)
- **Homographie 4 points sécurisée (`rectify_plate_homography`) :** recherche un quadrilatère convexe externe couvrant au moins `52 %` de l'aire de la vignette (garantie pour ne jamais rogner un chiffre périphérique comme le `1` de `231` ou le `A` de `A-63`), ordonne les 4 coins `[HG, HD, BD, BG]` et applique `cv2.warpPerspective`. En l'absence de quadrilatère net, repli automatique sur la rotation affine `minAreaRect`.
- **Polarité auto-adaptative & Morphologie (`enhance_plate_morphology_and_polarity`) :**
  - Si le fond médian est sombre (`< 118` $\rightarrow$ plaque tunisienne standard), applique un **Top-Hat morphologique (`cv2.MORPH_TOPHAT`)** pour isoler les caractères blancs, puis une **inversion de polarité (`cv2.bitwise_not`)** afin de présenter aux modèles PaddleOCR du **texte noir sur fond blanc**.
  - Si le fond est clair (plaques libyennes, européennes ou RS), applique un **Black-Hat morphologique** sans inversion.
- **Défloutage de Wiener (`deblur_wiener_plate`) & MFSR (`fuse_multiframe_plates`) :** filtre de Wiener fréquentiel sur le canal de luminance `Y` + fusion multi-trames alignée au sous-pixel via `cv2.findTransformECC` (`MOTION_AFFINE`) sur les `top-4` vignettes les plus nettes de chaque piste suivie.

### 3.4 Étape 5 & Suivi Vidéo (`stage5_ocr_validator.py`, `pipeline_runner.py`)
- **Stack OCR renforcée :** `PP-OCRv5_server_rec` (remplace `mobile_rec` pour les blocs numériques/latins), `arabic_PP-OCRv5_mobile_rec` en primaire et `arabic_PP-OCRv3_mobile_rec` en complémentaire.
- **Capture de l'interstice arabe :** lorsque `PP-OCRv5_mobile_det` sépare les chiffres gauche et droit en omettant le mot central « تونس » peu contrasté, l'interstice entre les deux boîtes est extrait et lu directement par l'ensemble arabe.
- **Sortie anticipée & garde gauche $\rightarrow$ droite :** évite une double passe OCR inutile lorsque la variante principale valide déjà une plaque tunisienne avec `conf >= 0.85`, et corrige l'inversion RTL si le modèle arabe a permuté les deux blocs numériques alors que la lecture par intervalles gauche/milieu/droite est formelle.
- **ByteTrack + Kalman + MVCP :** filtre de Kalman 8 états (`KalmanBoxTracker`), appariement à deux niveaux (`plate_conf = 0.25` puis récupération basse confiance jusqu'à `0.15`), déclenchement OCR prioritaire quand la netteté (`compute_sharpness_score`) progresse de `+15 %`, et consolidation finale par position de caractère (`aggregate_track_mvcp`).
- **Stabilité Windows :** verrouillage explicite `OMP_NUM_THREADS=1` et `OPENBLAS_NUM_THREADS=1` avant initialisation PaddlePaddle.

---

## 4. Résultats Mesurés (Avant vs Après sur les mêmes données réelles)

### 4.1 Tests unitaires (`tests/test_arch2_pipeline.py`)
- Exécution : `E:\venvs\anpr_arch2\Scripts\python.exe -m pytest -v tests/test_arch2_pipeline.py`
- Résultat : **`14 passed in 1.83s`** (validation des 4 grammaires tunisiennes, NMS IoU/IoMin, tuiles SAHI, Zero-DCE++/Retinex, homographie, polarité/Top-Hat, Wiener, MFSR, filtre de Kalman et vote MVCP).

### 4.2 Benchmark comparatif sur les 41 trames clés (`evaluation/compare_41_frames.py`)

| Indicateur mesuré (41 trames) | Architecture 1 (Roboflow + Vision) | Architecture 2 (Baseline avant) | **Architecture 2 (SOTA améliorée)** | Évolution Arch 2 |
| :--- | :---: | :---: | :---: | :---: |
| Véhicules détectés | `207` | `152` | **`197`** | **`+29,6 %`** |
| Plaques retenues après NMS | `59` *(avec doublons)* | `32` | **`37`** | **`+15,6 %`** |
| Doublons supprimés pré-OCR | `0` | `26` | **`44`** | **`+69,2 %`** |
| **Plaques tunisiennes validées** | — | **`2`** | **`7`** | **`× 3,5`** |
| Temps moyen à chaud (CPU) | Cloud API | `574,46 ms` (`1,74 FPS`) | `3 971,74 ms` (`0,25 FPS`) | Coût SAHI + Serveur OCR |

**Plaques tunisiennes validées obtenues sur les 41 trames après améliorations :**
- `[00:00]` : `23 تونس 989`
- `[01:03]` : `264716 ن ت`
- `[01:10]` : **`143 تونس 2555`** *(nouvelle validation stricte)*
- `[01:41]` : **`91 تونس 5555`** *(nouvelle validation stricte)*
- `[01:48]` : `80 تونس 2936`
- `[01:55]` : `267015 ن ت`
- `[01:59]` : `211173 ن ت`

*(Lectures latines/internationales également relevées : `CT630HC`, `HH.NZ269`, `00044-120 07`, `BFY-543-HN`, `HME197`.)*

### 4.3 Validation vidéo avec suivi ByteTrack + MFSR + MVCP (`arch2_outputs/arch2_sota_smoke_4s.mp4`)
- Segment testé (`0:00–0:04`, `frame_stride=6`, `enable_sahi_vehicles=False` pour cadence vidéo CPU) :
  - **`40` trames traitées** en **`64,0 s`** (`0,63 FPS`), `0` erreur.
  - **`94` véhicules** et **`17` plaques** détectés, **`5` doublons supprimés pré-OCR**.
  - **`10` appels OCR** au total dont **`2` appels MFSR multi-trames**, répartis sur **`5` pistes uniques**.

### 4.4 Traitement complet de la 1re minute (`0:00–1:00`, `arch2_outputs/arch2_minute1_0m00_1m00.mp4`)
- Exécuté via `evaluation/run_minute1_arch2.py` (`1 800` trames à `30 FPS`, `frame_stride=2`, profil vidéo SOTA CPU : `ByteTrack/Kalman + Zero-DCE++/Retinex ombres + Homographie + Top-Hat/Polarité + Wiener + MFSR + PP-OCRv5_server/arabe v5-v3 + MVCP`) :
  - **`1 800 / 1 800` trames traitées** en **`2 202,9 s`** (`0,82 FPS` sur CPU), `12` trames sans véhicule gérées sans erreur.
  - **`7 851` détections véhicules** et **`1 455` détections de plaques**, **`288` doublons supprimés pré-OCR**.
  - Seulement **`296` appels OCR** au total (**`-79,7 %` d'appels OCR**, dont **`51` appels MFSR multi-trames**), consolidés sur **`80` pistes uniques**.
  - Lectures remarquables consolidées : `'231 تونس 989'` (`stability: 0.527`, `best_sharpness: 7550.85`), `'264716 ن ت'` (`stability: 0.638`, `58` trames), `'FJ686VY'` (`stability: 1.0`, `53` trames), `'00044-12007'` (`37` trames), `'HH-NZ269'` (`36` trames), `'GT630HC'` (`85` trames).
  - Fichiers générés : `arch2_outputs/arch2_minute1_0m00_1m00.mp4` (`108 668 675` octets, ~`103,6 Mo`) et `arch2_outputs/arch2_minute1_summary.json` (`12 693` octets).

---

## 5. Limites CPU et Pistes d'Évolution GPU / Entraînement

1. **Arbitrage vitesse/précision sur CPU :** avec SAHI `2×2` + `imgsz=960` + `PP-OCRv5_server_rec` + double polarité, la latence atteint `~3,97 s/trame` sur CPU seul. En traitement vidéo, désactiver SAHI (`enable_sahi_vehicles=False`) maintient une cadence exploitable tout en conservant `ByteTrack`, `Homographie`, `Top-Hat/Polarité`, `MFSR`, `PP-OCRv5_server` et `MVCP`.
2. **Pour égaler ou dépasser Google Vision OCR sur les très petites plaques (`< 20 px` de haut) :**
   - **Fine-tuning spécialisé :** générer 10 000–20 000 plaques synthétiques tunisiennes (police officielle blanche sur noir, inclinaisons 3D, flou de mouvement, compression) pour fine-tuner **`arabic_PP-OCRv5_mobile_rec`** ou **`PARSeq`**.
   - **Détecteur 4 coins (`YOLOv11-Pose`) + SR neuronale (`NAFNet` / `Real-ESRGAN` x2) sur GPU :** avec une carte CUDA, la latence passe sous `30–60 ms/trame` tout en conservant l'ensemble des modules activés.
