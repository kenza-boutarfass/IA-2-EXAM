"""Protection de la vie privée sur les images (Contrainte C12).

- Détection et floutage local des visages via OpenCV `FaceDetectorYN` (YuNet ONNX 227 Ko,
  licence MIT OpenCV Zoo, compatible OpenCV 4.x et 5.x, avec repli `CascadeClassifier` si besoin).
- Zéro appel réseau pendant l'inférence, zéro stockage biométrique.
- Suppression systématique des métadonnées EXIF (dont coordonnées GPS éventuelles) à la sauvegarde.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

YUNET_ASSET_PATH = Path(__file__).resolve().parent / "assets" / "face_detection_yunet_2023mar.onnx"


@dataclass(frozen=True)
class FaceMaskResult:
    """Résultat du passage dans le filtre de vie privée C12."""

    image: Image.Image
    faces_detected: int
    bounding_boxes: List[Tuple[int, int, int, int]]
    exif_stripped: bool = True


_YUNET_SINGLETON: Optional[object] = None


def _detect_faces_yunet(bgr_array: np.ndarray, score_threshold: float = 0.65) -> List[Tuple[int, int, int, int]]:
    """Détecte les visages avec le réseau léger YuNet intégré (`cv2.FaceDetectorYN`)."""
    global _YUNET_SINGLETON
    height, width = bgr_array.shape[:2]
    if not YUNET_ASSET_PATH.exists():
        raise FileNotFoundError(f"Modèle YuNet C12 introuvable : {YUNET_ASSET_PATH}")

    if _YUNET_SINGLETON is None:
        _YUNET_SINGLETON = cv2.FaceDetectorYN.create(
            str(YUNET_ASSET_PATH),
            "",
            (width, height),
            score_threshold,
            0.3,
            5000,
        )
    detector = _YUNET_SINGLETON
    detector.setInputSize((width, height))  # type: ignore[attr-defined]
    _, faces = detector.detect(bgr_array)  # type: ignore[attr-defined]

    boxes: List[Tuple[int, int, int, int]] = []
    if faces is not None:
        for row in faces:
            x, y, w, h = int(round(row[0])), int(round(row[1])), int(round(row[2])), int(round(row[3]))
            if w >= 12 and h >= 12:
                boxes.append((x, y, w, h))
    return boxes


def _detect_faces_haar_fallback(rgb_array: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Repli sur `cv2.CascadeClassifier` pour environnements OpenCV 4.x sans ONNX."""
    if not hasattr(cv2, "CascadeClassifier"):
        return []
    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    base_dir = getattr(cv2.data, "haarcascades", "")
    cascade_path = str(Path(base_dir) / "haarcascade_frontalface_default.xml")
    clf = cv2.CascadeClassifier(cascade_path)
    if clf.empty():
        return []
    raw_boxes = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    return [(int(bx), int(by), int(bw), int(bh)) for bx, by, bw, bh in raw_boxes] if len(raw_boxes) > 0 else []


def blur_regions(
    rgb_array: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    kernel_divisor: int = 3,
) -> np.ndarray:
    """Applique un flou gaussien fort sur chaque boîte englobante `(x, y, w, h)`."""
    output = rgb_array.copy()
    height, width = output.shape[:2]

    for x, y, w, h in boxes:
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(width, int(x + w))
        y1 = min(height, int(y + h))
        if x1 <= x0 or y1 <= y0:
            continue

        roi = output[y0:y1, x0:x1]
        kx = max(15, ((x1 - x0) // max(1, kernel_divisor)) | 1)
        ky = max(15, ((y1 - y0) // max(1, kernel_divisor)) | 1)
        if kx % 2 == 0:
            kx += 1
        if ky % 2 == 0:
            ky += 1
        output[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (kx, ky), sigmaX=30, sigmaY=30)

    return output


def mask_faces_in_pil_image(
    pil_image: Image.Image,
    score_threshold: float = 0.65,
) -> FaceMaskResult:
    """Détecte et masque les visages présents sur une image PIL et purge ses métadonnées EXIF/GPS."""
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    if hasattr(cv2, "FaceDetectorYN") and YUNET_ASSET_PATH.exists():
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        detected_boxes = _detect_faces_yunet(bgr, score_threshold=score_threshold)
    else:
        detected_boxes = _detect_faces_haar_fallback(rgb)

    unique_boxes = _deduplicate_boxes(detected_boxes)
    masked_rgb = blur_regions(rgb, unique_boxes) if unique_boxes else rgb.copy()

    # Recréer une image PIL neuve depuis le tableau NumPy supprime tout bloc EXIF/GPS (C12)
    clean_image = Image.fromarray(masked_rgb, mode="RGB")
    return FaceMaskResult(
        image=clean_image,
        faces_detected=len(unique_boxes),
        bounding_boxes=unique_boxes,
        exif_stripped=True,
    )


def sanitize_image_file(
    input_path: Path | str,
    output_path: Path | str | None = None,
) -> FaceMaskResult:
    """Charge un fichier image, floute les visages, purge les EXIF/GPS et sauvegarde le résultat."""
    src = Path(input_path)
    dst = Path(output_path) if output_path is not None else src
    with Image.open(src) as img:
        result = mask_faces_in_pil_image(img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"quality": 92} if dst.suffix.lower() in {".jpg", ".jpeg"} else {}
    result.image.save(dst, **save_kwargs)
    return result


def _deduplicate_boxes(
    boxes: List[Tuple[int, int, int, int]],
    iou_threshold: float = 0.35,
) -> List[Tuple[int, int, int, int]]:
    """Fusionne/filtre les boîtes englobantes redondantes par IoU."""
    if not boxes:
        return []
    sorted_boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: List[Tuple[int, int, int, int]] = []
    for cand in sorted_boxes:
        if all(_compute_iou(cand, prev) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


def _compute_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(bx2 if False else bx2, ax2)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    union_area = aw * ah + bw * bh - inter_area
    return inter_area / float(union_area)
