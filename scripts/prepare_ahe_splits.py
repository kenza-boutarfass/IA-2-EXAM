"""Script CLI de découpage sans doublon ni fuite pour Architectural Heritage Elements (C4, C9, L4).

Usage (en local ou directement dans le notebook Colab de la Tâche 03) :
    python scripts/prepare_ahe_splits.py --dataset-root data/ahe/raw --output-csv data/ahe/ahe_8classes_splits.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.reproducibility import set_global_seed
from src.vision.data_pipeline import (
    export_split_manifest_csv,
    scan_and_deduplicate_dataset,
    stratified_group_split,
    verify_split_integrity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prépare et vérifie le split C4 sur AHE (8 classes sur 10).")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Dossier racine contenant les sous-dossiers AHE.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "ahe" / "ahe_8classes_splits.csv",
        help="Chemin du manifeste CSV de sortie.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire déterministe (C9).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    records, scan_stats = scan_and_deduplicate_dataset(args.dataset_root)
    assigned = stratified_group_split(records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=args.seed)
    integrity = verify_split_integrity(assigned)
    export_split_manifest_csv(assigned, args.output_csv)

    report = {
        "seed": args.seed,
        "scan_stats": scan_stats,
        "integrity": integrity,
        "manifest_csv": str(args.output_csv),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
