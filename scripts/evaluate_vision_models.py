"""CLI d'évaluation finale figée des deux modèles Vision (Tâche 05 — C3, L4).

Usage :
    python scripts/evaluate_vision_models.py ^
        --cnn-ckpt models/vision_cnn_scratch_best.pt ^
        --pretrained-ckpt models/vision_pretrained_best.pt ^
        --ahe-manifest data/ahe/ahe_8classes_splits.csv ^
        --ahe-root data/ahe/raw
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.reproducibility import set_global_seed
from src.vision.datasets import AHEManifestDataset, create_seeded_dataloader
from src.vision.evaluation import (
    calibrate_model_on_val,
    evaluate_manifest_classification,
    evaluate_ood_manifest,
    render_vision_comparison_markdown,
    update_checkpoint_calibration,
)
from src.vision.trainer import load_vision_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évalue de façon figée CNN scratch vs Pré-entraîné sur AHE-test, Fes-50 et OOD-20.")
    parser.add_argument("--cnn-ckpt", type=Path, default=PROJECT_ROOT / "models" / "vision_cnn_scratch_best.pt")
    parser.add_argument("--pretrained-ckpt", type=Path, default=PROJECT_ROOT / "models" / "vision_pretrained_best.pt")
    parser.add_argument("--ahe-manifest", type=Path, default=PROJECT_ROOT / "data" / "ahe" / "ahe_8classes_splits.csv")
    parser.add_argument("--ahe-root", type=Path, required=True, help="Dossier racine des images AHE (contenant column/, vault/...)")
    parser.add_argument("--fes-manifest", type=Path, default=PROJECT_ROOT / "data" / "fes_photos" / "fes_50_manifest.csv")
    parser.add_argument("--fes-root", type=Path, default=PROJECT_ROOT / "data" / "fes_photos" / "images")
    parser.add_argument("--ood-manifest", type=Path, default=PROJECT_ROOT / "data" / "ood_photos" / "ood_20_manifest.csv")
    parser.add_argument("--ood-root", type=Path, default=PROJECT_ROOT / "data" / "ood_photos" / "images")
    parser.add_argument("--target-id-recall", type=float, default=0.90, help="Rappel ID cible sur val pour calibrer le seuil OOD")
    parser.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "results" / "vision_metrics.json")
    parser.add_argument("--output-md", type=Path, default=PROJECT_ROOT / "results" / "vision_comparison_table.md")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "docs" / "figures" / "vision_errors")
    parser.add_argument("--save-calibration-to-ckpt", action="store_true", help="Sauvegarde T et seuil calibrés sur val dans les .pt")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _evaluate_one_model(
    *,
    ckpt_path: Path,
    val_loader: torch.utils.data.DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    export_gradcam_errors: bool,
) -> Dict[str, object]:
    model, payload = load_vision_checkpoint(ckpt_path, device=device)
    model_kind = str(payload["model_kind"])
    classes = list(payload["classes"])

    # 1. Calibration stricte sur split='val' uniquement
    scaler, ood_detector = calibrate_model_on_val(
        model=model,
        val_loader=val_loader,
        target_id_recall=args.target_id_recall,
        device=device,
    )
    if args.save_calibration_to_ckpt:
        update_checkpoint_calibration(
            ckpt_path,
            temperature=scaler.temperature,
            calibrated_threshold=ood_detector.threshold,
            device=device,
        )

    fig_dir = args.figures_dir / model_kind if export_gradcam_errors else None

    # 2. Passe unique figée sur AHE-test
    ahe_report, ahe_errors = evaluate_manifest_classification(
        model=model,
        manifest_csv=args.ahe_manifest,
        images_root=args.ahe_root,
        dataset_name="ahe_test",
        path_column="relative_path",
        label_column="label",
        split_filter="test",
        scaler=scaler,
        ood_detector=ood_detector,
        classes=classes,
        device=device,
        error_figures_dir=fig_dir,
        max_error_figures=3 if export_gradcam_errors else 0,
    )

    # 3. Passe unique figée sur Fes-50 (test externe)
    fes_report, fes_errors = evaluate_manifest_classification(
        model=model,
        manifest_csv=args.fes_manifest,
        images_root=args.fes_root,
        dataset_name="fes_50",
        path_column="local_filename",
        label_column="label",
        split_filter=None,
        scaler=scaler,
        ood_detector=ood_detector,
        classes=classes,
        device=device,
        error_figures_dir=fig_dir,
        max_error_figures=4 if export_gradcam_errors else 0,
    )

    # 4. Passe unique figée sur OOD-20 (signalement de doute F4)
    ood_report, ood_missed = evaluate_ood_manifest(
        model=model,
        ood_manifest_csv=args.ood_manifest,
        images_root=args.ood_root,
        scaler=scaler,
        ood_detector=ood_detector,
        classes=classes,
        device=device,
        error_figures_dir=fig_dir,
        max_error_figures=3 if export_gradcam_errors else 0,
    )

    return {
        "model_kind": model_kind,
        "checkpoint": str(ckpt_path),
        "calibration_on_val": {
            "temperature": scaler.temperature,
            "ood_threshold": ood_detector.threshold,
            "target_id_recall": args.target_id_recall,
        },
        "ahe_test": asdict(ahe_report),
        "fes_50": asdict(fes_report),
        "ood_20": asdict(ood_report),
        "europe_to_fes_f1_gap": round(ahe_report.f1_macro - fes_report.f1_macro, 4),
        "sample_error_cases": [asdict(e) for e in (ahe_errors[:5] + fes_errors[:5] + ood_missed[:5])],
    }


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = AHEManifestDataset(args.ahe_manifest, args.ahe_root, split="val", image_size=224)
    val_loader = create_seeded_dataloader(val_ds, batch_size=32, shuffle=False, seed=args.seed)

    cnn_res = _evaluate_one_model(
        ckpt_path=args.cnn_ckpt,
        val_loader=val_loader,
        args=args,
        device=device,
        export_gradcam_errors=False,
    )
    pre_res = _evaluate_one_model(
        ckpt_path=args.pretrained_ckpt,
        val_loader=val_loader,
        args=args,
        device=device,
        export_gradcam_errors=True,
    )

    full_metrics = {
        "seed": args.seed,
        "device": str(device),
        "cnn_scratch": cnn_res,
        "pretrained": pre_res,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(full_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    md_table = render_vision_comparison_markdown(full_metrics)
    args.output_md.write_text(md_table, encoding="utf-8")
    print(md_table)


if __name__ == "__main__":
    main()
