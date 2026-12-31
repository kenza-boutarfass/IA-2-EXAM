"""Module Extraction NLP & Fine-tuning QLoRA (F5, C5)."""

from src.nlp.evaluation import (
    ExtractionEvalSummary,
    evaluate_extraction_predictions,
    render_finetuning_comparison_markdown,
)
from src.nlp.extractor import (
    ExtractionResult,
    PreferenceExtractor,
    extract_preferences_rule_based,
)
from src.nlp.finetuning import (
    EXTRACTION_SYSTEM_PROMPT,
    FEW_SHOT_DEMOS,
    QLoRAConfig,
    build_few_shot_messages,
    build_zero_shot_extraction_messages,
    format_sft_training_record,
)
from src.nlp.schema import (
    ALLOWED_INTERESTS,
    ALLOWED_MOBILITY,
    VisitDatasetExample,
    VisitPreferences,
    check_no_split_overlap,
    extract_json_object_str,
    load_jsonl_dataset,
    parse_visit_preferences_json,
)

__all__ = [
    "ALLOWED_INTERESTS",
    "ALLOWED_MOBILITY",
    "EXTRACTION_SYSTEM_PROMPT",
    "ExtractionEvalSummary",
    "ExtractionResult",
    "FEW_SHOT_DEMOS",
    "PreferenceExtractor",
    "QLoRAConfig",
    "VisitDatasetExample",
    "VisitPreferences",
    "build_few_shot_messages",
    "build_zero_shot_extraction_messages",
    "check_no_split_overlap",
    "evaluate_extraction_predictions",
    "extract_json_object_str",
    "extract_preferences_rule_based",
    "format_sft_training_record",
    "load_jsonl_dataset",
    "parse_visit_preferences_json",
    "render_finetuning_comparison_markdown",
]
