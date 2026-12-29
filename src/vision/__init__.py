"""Module Vision PyTorch (F1 à F4, C3, C4, C12)."""

from src.vision.data_pipeline import (
    CANONICAL_8_CLASSES,
    ImageRecord,
    export_split_manifest_csv,
    normalize_ahe_class_name,
    scan_and_deduplicate_dataset,
    stratified_group_split,
    verify_split_integrity,
)
from src.vision.datasets import AHEManifestDataset, build_class_mappings, build_transforms, create_seeded_dataloader
from src.vision.models import (
    HeritageCNNFromScratch,
    PretrainedHeritageClassifier,
    build_vision_model,
    count_parameters,
)
from src.vision.privacy import FaceMaskResult, blur_regions, mask_faces_in_pil_image, sanitize_image_file
from src.vision.trainer import (
    EpochMetrics,
    TrainingSummary,
    evaluate_loader,
    load_vision_checkpoint,
    save_vision_checkpoint,
    train_vision_classifier,
)

__all__ = [
    "AHEManifestDataset",
    "CANONICAL_8_CLASSES",
    "EpochMetrics",
    "FaceMaskResult",
    "HeritageCNNFromScratch",
    "ImageRecord",
    "PretrainedHeritageClassifier",
    "TrainingSummary",
    "blur_regions",
    "build_class_mappings",
    "build_transforms",
    "build_vision_model",
    "count_parameters",
    "create_seeded_dataloader",
    "evaluate_loader",
    "export_split_manifest_csv",
    "load_vision_checkpoint",
    "mask_faces_in_pil_image",
    "normalize_ahe_class_name",
    "sanitize_image_file",
    "save_vision_checkpoint",
    "scan_and_deduplicate_dataset",
    "stratified_group_split",
    "train_vision_classifier",
    "verify_split_integrity",
]
