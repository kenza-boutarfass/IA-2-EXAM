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
from src.vision.privacy import FaceMaskResult, blur_regions, mask_faces_in_pil_image, sanitize_image_file

__all__ = [
    "CANONICAL_8_CLASSES",
    "FaceMaskResult",
    "ImageRecord",
    "blur_regions",
    "export_split_manifest_csv",
    "mask_faces_in_pil_image",
    "normalize_ahe_class_name",
    "sanitize_image_file",
    "scan_and_deduplicate_dataset",
    "stratified_group_split",
    "verify_split_integrity",
]
