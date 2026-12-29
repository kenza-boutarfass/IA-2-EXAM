"""Pipeline d'inférence Vision de bout en bout (Exigences F1, F2, F3, F4 et Contrainte C12).

Chaîne exécutée sur chaque image soumise à FèsGuide :
1. `validate_upload` (`F1`) : vérifie l'existence, l'extension (`.jpg`, `.jpeg`, `.png`),
   la taille stricte `<= 10 Mo`, et l'intégrité + *magic bytes* réels via Pillow (`JPEG` ou `PNG`
   exclusivement). Lève `ImageUploadValidationError` avec message explicite en français sinon.
2. Anonymisation immédiate (`C12`) : réutilise `mask_faces_in_pil_image` (`src/vision/privacy.py`)
   pour supprimer 100 % des métadonnées EXIF/GPS et flouter tout visage détecté par YuNet.
3. Classification Top-3 calibrée (`F2`) : transformation d'évaluation, passage dans le modèle
   PyTorch, `TemperatureScaler` et extraction des 3 classes les plus probables avec libellés FR.
4. Évaluation du doute hors-classes (`F4`) : `OODDetector` ; si `is_uncertain` vaut `True`,
   `predicted_class` et `predicted_label_fr` restent à `None` (aucune classe connue n'est forcée)
   et l'avertissement sur la limite du patrimoine européen est attaché.
5. Explicabilité visuelle (`F3`) : génération systématique de la carte thermique `GradCAM`
   superposée en `COLORMAP_JET` sur l'image **déjà anonymisée** (`C12`).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from src.vision.data_pipeline import CANONICAL_8_CLASSES
from src.vision.datasets import build_transforms
from src.vision.gradcam import GradCAM
from src.vision.ood import OODAssessment, OODDetector, TemperatureScaler
from src.vision.privacy import FaceMaskResult, mask_faces_in_pil_image
from src.vision.trainer import load_vision_checkpoint

MAX_UPLOAD_BYTES_DEFAULT: int = 10 * 1024 * 1024  # 10 Mo exacts (Exigence F1)
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
ALLOWED_PILLOW_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG"})

# Libellés français d'affichage pour l'interface et l'agent (Exigence F2)
CLASS_LABELS_FR: Dict[str, str] = {
    "colonne": "Colonne",
    "voute": "Voûte",
    "dome_exterieur": "Dôme extérieur",
    "dome_interieur": "Dôme intérieur",
    "clocher": "Clocher",
    "vitrail": "Vitrail",
    "arc_boutant": "Arc-boutant",
    "gargouille": "Gargouille",
}


class ImageUploadValidationError(ValueError):
    """Erreur levée lorsqu'un fichier image ne respecte pas l'exigence F1 (format ou taille)."""


@dataclass(frozen=True)
class TopKPrediction:
    """Entrée unitaire du classement Top-3 (`F2`)."""

    rank: int
    class_key: str
    label_fr: str
    probability: float


@dataclass(frozen=True)
class VisionInferenceResult:
    """Résultat complet retourné par le module Vision à l'Agent et à l'Interface Web."""

    is_uncertain: bool
    predicted_class: Optional[str]
    predicted_label_fr: Optional[str]
    confidence_score: float
    top3: List[TopKPrediction]
    ood_assessment: OODAssessment
    warning_message: Optional[str]
    faces_masked: int
    exif_stripped: bool
    sanitized_image: Image.Image
    gradcam_overlay: Image.Image
    gradcam_heatmap: np.ndarray
    gradcam_target_class: str

    def to_agent_dict(self) -> Dict[str, object]:
        """Sérialisation JSON propre destinée à l'outil `vision_architecture` de l'Agent LLM."""
        return {
            "status": "uncertain_ood" if self.is_uncertain else "recognized",
            "is_uncertain": self.is_uncertain,
            "predicted_class": self.predicted_class,
            "predicted_label_fr": self.predicted_label_fr,
            "confidence_score": round(self.confidence_score, 4),
            "ood_threshold": round(self.ood_assessment.threshold, 4),
            "top3_classes": [
                {
                    "rank": item.rank,
                    "class_key": item.class_key,
                    "label_fr": item.label_fr,
                    "score": round(item.probability, 4),
                }
                for item in self.top3
            ],
            "privacy": {
                "faces_masked": self.faces_masked,
                "exif_stripped": self.exif_stripped,
            },
            "gradcam_generated": True,
            "gradcam_explained_class": CLASS_LABELS_FR.get(
                self.gradcam_target_class, self.gradcam_target_class
            ),
            "warning_message": self.warning_message,
        }


def validate_upload(
    source: Union[Path, str, bytes],
    filename: Optional[str] = None,
    max_size_mb: float = 10.0,
) -> Image.Image:
    """Valide un fichier ou buffer image selon `F1` (JPG/PNG véritable, non corrompu, <= 10 Mo).

    Args:
        source: Chemin du fichier local ou octets bruts (`bytes`) provenant de l'upload Web.
        filename: Nom du fichier d'origine (requis pour contrôler l'extension si `source` est en `bytes`).
        max_size_mb: Taille maximale autorisée en mégaoctets (10 Mo par défaut).

    Returns:
        Image PIL RGB vérifiée et décodée en mémoire.

    Raises:
        ImageUploadValidationError: Message explicite en français si taille > 10 Mo, extension
            interdite, signature binaire non JPEG/PNG ou fichier corrompu.
    """
    max_bytes = int(round(max_size_mb * 1024 * 1024))

    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise ImageUploadValidationError(f"Fichier image introuvable : '{path.name}'.")
        ext = path.suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ImageUploadValidationError(
                f"Format de fichier non autorisé ('{ext or 'sans extension'}'). "
                "Veuillez charger uniquement une photo au format JPG ou PNG (10 Mo maximum)."
            )
        file_size = path.stat().st_size
        if file_size == 0:
            raise ImageUploadValidationError("Le fichier image sélectionné est vide (0 octet).")
        if file_size > max_bytes:
            size_mb = file_size / (1024 * 1024)
            raise ImageUploadValidationError(
                f"Image trop volumineuse ({size_mb:.2f} Mo). "
                f"La taille maximale autorisée est de {max_size_mb:.0f} Mo."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        if filename is not None:
            ext = Path(filename).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                raise ImageUploadValidationError(
                    f"Extension de fichier non autorisée ('{ext or 'sans extension'}'). "
                    "Formats acceptés : JPG ou PNG (10 Mo maximum)."
                )
        raw_bytes = bytes(source)
        if len(raw_bytes) == 0:
            raise ImageUploadValidationError("Le contenu de l'image envoyée est vide (0 octet).")
        if len(raw_bytes) > max_bytes:
            size_mb = len(raw_bytes) / (1024 * 1024)
            raise ImageUploadValidationError(
                f"Image trop volumineuse ({size_mb:.2f} Mo). "
                f"La taille maximale autorisée est de {max_size_mb:.0f} Mo."
            )
    else:
        raise ImageUploadValidationError("Source d'image invalide : chemin ou flux d'octets attendu.")

    # Inspection des magic bytes réels et vérification structurelle complète via Pillow
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageUploadValidationError(
            "Fichier image invalide ou corrompu. Veuillez fournir une photo JPG ou PNG intègre."
        ) from exc

    if detected_format not in ALLOWED_PILLOW_FORMATS:
        raise ImageUploadValidationError(
            f"Signature binaire non supportée ({detected_format or 'inconnue'}). "
            "Seuls les vrais fichiers JPEG et PNG de 10 Mo au plus sont acceptés."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as decoded:
            decoded.load()
            # On préserve l'image décodée (et ses éventuels EXIF avant passage explicite dans C12)
            copied = decoded.copy()
    except (OSError, ValueError) as exc:
        raise ImageUploadValidationError(
            "Impossible de décoder les pixels de l'image (données tronquées ou corrompues)."
        ) from exc

    return copied


class ArchitecturalVisionPredictor:
    """Moteur d'inférence complet combinant Validation F1, Vie privée C12, Top-3 F2, Grad-CAM F3 et Doute F4."""

    def __init__(
        self,
        model: nn.Module,
        classes: Sequence[str] = CANONICAL_8_CLASSES,
        image_size: int = 224,
        temperature: float = 1.0,
        ood_threshold: float = 0.55,
        max_upload_mb: float = 10.0,
        mask_faces: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.classes = tuple(classes)
        self.image_size = image_size
        self.max_upload_mb = max_upload_mb
        self.mask_faces = mask_faces

        self.transform = build_transforms(image_size=image_size, is_train=False)
        self.scaler = TemperatureScaler(temperature=temperature)
        self.ood_detector = OODDetector(threshold=ood_threshold)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[Path, str],
        default_ood_threshold: float = 0.55,
        device: Optional[torch.device] = None,
    ) -> "ArchitecturalVisionPredictor":
        """Charge un checkpoint `.pt` entraîné (Tâche 03) avec sa température et son seuil calibrés."""
        model, payload = load_vision_checkpoint(checkpoint_path, device=device)
        classes = list(payload.get("classes", CANONICAL_8_CLASSES))
        temperature = float(payload.get("temperature") or 1.0)
        threshold_raw = payload.get("calibrated_threshold")
        threshold = float(threshold_raw) if threshold_raw is not None else default_ood_threshold
        return cls(
            model=model,
            classes=classes,
            temperature=temperature,
            ood_threshold=threshold,
            device=device,
        )

    def predict(
        self,
        source: Union[Path, str, bytes],
        filename: Optional[str] = None,
        gradcam_alpha: float = 0.42,
    ) -> VisionInferenceResult:
        """Exécute la chaîne complète `F1 -> C12 -> F2 -> F4 -> F3` sur une image."""
        # 1. F1 : Validation taille <= 10 Mo, extension et magic bytes JPEG/PNG
        validated_pil = validate_upload(
            source=source,
            filename=filename,
            max_size_mb=self.max_upload_mb,
        )

        # 2. C12 : Floutage local des visages (YuNet) + purge totale EXIF/GPS
        if self.mask_faces:
            privacy_res: FaceMaskResult = mask_faces_in_pil_image(validated_pil)
        else:
            clean_arr = np.asarray(validated_pil.convert("RGB"), dtype=np.uint8)
            privacy_res = FaceMaskResult(
                image=Image.fromarray(clean_arr, mode="RGB"),
                faces_detected=0,
                bounding_boxes=[],
                exif_stripped=True,
            )

        sanitized_img = privacy_res.image
        input_tensor = self.transform(sanitized_img).unsqueeze(0).to(self.device)

        # 3. F2 : Inférence PyTorch & Softmax calibré Top-3
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = self.scaler.scaled_probabilities(logits).squeeze(0).cpu()

        k = min(3, len(self.classes))
        top_probs, top_indices = torch.topk(probs, k=k)
        top3: List[TopKPrediction] = []
        for rank_idx, (prob_val, cls_idx) in enumerate(
            zip(top_probs.tolist(), top_indices.tolist()), start=1
        ):
            cls_key = self.classes[int(cls_idx)]
            top3.append(
                TopKPrediction(
                    rank=rank_idx,
                    class_key=cls_key,
                    label_fr=CLASS_LABELS_FR.get(cls_key, cls_key),
                    probability=round(float(prob_val), 6),
                )
            )

        # 4. F4 : Détection de doute OOD (zellige, mouqarnas, minaret...)
        ood_res = self.ood_detector.assess_probabilities(probs)
        top1_class = top3[0].class_key
        if ood_res.is_uncertain:
            predicted_class = None
            predicted_label_fr = None
        else:
            predicted_class = top1_class
            predicted_label_fr = top3[0].label_fr

        # 5. F3 : Carte Grad-CAM superposée sur l'image DÉJÀ anonymisée (C12)
        top1_idx = int(top_indices[0].item())
        with GradCAM(self.model) as cam_engine:
            cam_out = cam_engine.generate(
                input_tensor=input_tensor,
                base_pil_image=sanitized_img,
                target_class_idx=top1_idx,
                alpha_overlay=gradcam_alpha,
            )

        return VisionInferenceResult(
            is_uncertain=ood_res.is_uncertain,
            predicted_class=predicted_class,
            predicted_label_fr=predicted_label_fr,
            confidence_score=ood_res.combined_score,
            top3=top3,
            ood_assessment=ood_res,
            warning_message=ood_res.warning_message,
            faces_masked=privacy_res.faces_detected,
            exif_stripped=privacy_res.exif_stripped,
            sanitized_image=sanitized_img,
            gradcam_overlay=cam_out.overlay_image,
            gradcam_heatmap=cam_out.heatmap_normalized,
            gradcam_target_class=top1_class,
        )
