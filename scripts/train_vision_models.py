"""CLI d'entraînement des deux modèles Vision PyTorch sur `train` et `val` uniquement (C2, C3, C9).

Exemples :
    # 1) CNN from scratch
    python scripts/train_vision_models.py --model cnn_scratch --manifest data/ahe/ahe_8classes_splits.csv --images-root data/ahe/raw --epochs 35 --output models/vision_cnn_scratch_best.pt

    # 2) Modèle pré-entraîné ResNet50 (2 phases : tête gelée 3 époques + fine-tuning complet 12 époques)
    python scripts/train_vision_models.py --model resnet50 --manifest data/ahe/ahe_8classes_splits.csv --images-root data/ahe/raw --warmup-epochs 3 --epochs 12 --output models/vision_pretrained_best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.reproducibility import set_global_seed
from src.vision.datasets import AHEManifestDataset, create_seeded_dataloader
from src.vision.models import PretrainedHeritageClassifier, build_vision_model
from src.vision.trainer import train_vision_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraîne un modèle Vision FèsGuide sur train/val (zéro accès au test).")
    parser.add_argument("--model", choices=["cnn_scratch", "resnet50", "resnet18", "efficientnet_b0"], required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Manifeste CSV généré par prepare_ahe_splits.py")
    parser.add_argument("--images-root", type=Path, required=True, help="Racine des images AHE")
    parser.add_argument("--output", type=Path, required=True, help="Chemin de sortie du checkpoint .pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Époques backbone gelé pour modèle pré-entraîné")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # IMPORTANT : On n'instancie QUE 'train' et 'val'. Le split 'test' n'est jamais chargé ici.
    train_ds = AHEManifestDataset(args.manifest, args.images_root, split="train", image_size=224)
    val_ds = AHEManifestDataset(args.manifest, args.images_root, split="val", image_size=224)

    pin_mem = device.type == "cuda"
    train_loader = create_seeded_dataloader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, seed=args.seed, pin_memory=pin_mem
    )
    val_loader = create_seeded_dataloader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, seed=args.seed, pin_memory=pin_mem
    )

    model = build_vision_model(args.model, pretrained=True)

    if isinstance(model, PretrainedHeritageClassifier) and args.warmup_epochs > 0:
        # Phase 1 : Adaptation rapide de la tête linéaire (backbone gelé)
        model.set_backbone_trainable(False)
        train_vision_classifier(
            model=model,
            model_kind=args.model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=args.output,
            epochs=args.warmup_epochs,
            learning_rate=1e-3,
            patience=args.warmup_epochs + 1,
            seed=args.seed,
            device=device,
        )
        # Phase 2 : Fine-tuning différentiel complet (backbone LR faible, tête LR modéré)
        model.set_backbone_trainable(True)
        diff_opt = torch.optim.AdamW(
            list(model.parameter_groups(backbone_lr=args.lr * 0.1, head_lr=args.lr * 0.5)),
            weight_decay=1e-4,
        )
        summary = train_vision_classifier(
            model=model,
            model_kind=args.model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=args.output,
            epochs=args.epochs,
            learning_rate=args.lr * 0.5,
            patience=6,
            seed=args.seed,
            device=device,
            optimizer=diff_opt,
        )
    else:
        summary = train_vision_classifier(
            model=model,
            model_kind=args.model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=args.output,
            epochs=args.epochs,
            learning_rate=args.lr,
            patience=7,
            seed=args.seed,
            device=device,
        )

    log_json = args.output.with_suffix(".training_summary.json")
    log_json.write_text(json.dumps(asdict(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
