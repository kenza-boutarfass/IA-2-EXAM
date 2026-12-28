"""Script d'acquisition automatisée et créditée des jeux `Fes-50` et `OOD-20` (Tâche 02).

Exécution :
    python scripts/prepare_fes_and_ood_datasets.py

Produit :
- 50 images de test externe Fès / monuments marocains dans `data/fes_photos/images/` (ignoré par Git)
  réparties sur <= 4 classes connues (`colonne`, `voute`, `dome_exterieur`, `dome_interieur`).
- 20 images hors-classes connues dans `data/ood_photos/images/` (ignoré par Git)
  incluant obligatoirement `zellige`, `mouqarnas` et `minaret` (+ portes en bois/bronze sculpté).
- Les manifestes CSV versionnés dans Git (`L4`, `PRUD-4`) :
  - `data/fes_photos/fes_50_manifest.csv`
  - `data/ood_photos/ood_20_manifest.csv`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.reproducibility import set_global_seed
from src.vision.wikimedia_collector import (
    USER_AGENT,
    CuratedImageEntry,
    collect_quota_from_queries,
    export_curated_manifest_csv,
)

# Plan de collecte Fès-50 (4 classes au plus — cahier des charges p. 2 : "Colonnes, voûtes et dômes")
# Priorité systématique aux catégories officielles Wikimedia Commons des monuments de Fès,
# avec repli documenté sur monuments marocains si besoin (solution de secours p. 2).
FES_50_PLAN: List[Tuple[str, int, List[Tuple[str, str]]]] = [
    (
        "colonne",
        18,
        [
            ("Category:Al-Qarawiyyin courtyard", "Fes"),
            ("Category:Main courtyard of the Bou Inania Madrasa, Fes", "Fes"),
            ("Category:Al-Attarine Madrasa", "Fes"),
            ("Category:Sahrij Madrasa", "Fes"),
            ("Category:Cherratine Madrasa", "Fes"),
            ("Category:Columns in Morocco", "Maroc (secours p.2)"),
            ("Category:Capitals (architecture) in Morocco", "Maroc (secours p.2)"),
        ],
    ),
    (
        "voute",
        16,
        [
            ("Category:Bab Bou Jeloud", "Fes"),
            ("Category:Prayer hall of the Bou Inania Madrasa, Fes", "Fes"),
            ("Category:Side passages of the Bou Inania Madrasa, Fes", "Fes"),
            ("Category:Vestibule of the Bou Inania Madrasa, Fes", "Fes"),
            ("Category:Arches in Morocco", "Maroc (secours p.2)"),
            ("Category:Portuguese cistern of El Jadida", "Maroc (secours p.2)"),
        ],
    ),
    (
        "dome_exterieur",
        8,
        [
            ("Category:Exterior of the Zawiya of Moulay Idris II", "Fes"),
            ("Category:Al-Qarawiyyin", "Fes"),
            ("Category:Domes in Morocco", "Maroc (secours p.2)"),
            ("Category:Koutoubia Mosque", "Maroc (secours p.2)"),
            ("Category:Mosque of the Andalusians", "Fes"),
        ],
    ),
    (
        "dome_interieur",
        8,
        [
            ("Category:Al-Qarawiyyin interior", "Fes"),
            ("Category:Interior of the Zawiya of Moulay Idris II", "Fes"),
            ("Category:Mihrab of the Bou Inania Madrasa, Fes", "Fes"),
            ("Category:Ceilings in Morocco", "Maroc (secours p.2)"),
            ("Category:Saadian Tombs", "Maroc (secours p.2)"),
        ],
    ),
]

# Plan de collecte OOD-20 (hors des 8 classes AHE — cahier des charges p. 2 & F4 : zellige, mouqarnas, minaret)
OOD_20_PLAN: List[Tuple[str, int, List[Tuple[str, str]]]] = [
    (
        "zellige",
        7,
        [
            ("Category:Zellij", "Fes / Maroc"),
            ("Category:Fountains in Fes", "Fes"),
        ],
    ),
    (
        "mouqarnas",
        6,
        [
            ("Category:Muqarnas in Morocco", "Fes / Maroc"),
        ],
    ),
    (
        "minaret",
        5,
        [
            ("Category:Minarets in Fes", "Fes"),
            ("Category:Minaret of the Bou Inania Madrasa, Fes", "Fes"),
            ("Category:Minaret of al-Qarawiyyin Mosque", "Fes"),
            ("Category:Minarets in Morocco", "Maroc"),
        ],
    ),
    (
        "bois_bronze_sculpte",
        2,
        [
            ("Category:Dar al-Makhzen (Fes)", "Fes"),
            ("Category:Fondouk el-Nejjarine", "Fes"),
        ],
    ),
]


def main() -> None:
    set_global_seed(42)

    fes_img_dir = PROJECT_ROOT / "data" / "fes_photos" / "images"
    ood_img_dir = PROJECT_ROOT / "data" / "ood_photos" / "images"
    fes_manifest = PROJECT_ROOT / "data" / "fes_photos" / "fes_50_manifest.csv"
    ood_manifest = PROJECT_ROOT / "data" / "ood_photos" / "ood_20_manifest.csv"

    seen_titles: Set[str] = set()
    seen_sha256: Set[str] = set()
    seen_dhashes: List[int] = []

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    fes_entries: List[CuratedImageEntry] = []
    next_fes_id = 1
    for class_name, quota, queries in FES_50_PLAN:
        batch = collect_quota_from_queries(
            dataset_type="fes_50",
            label=class_name,
            expected_known_class=True,
            target_count=quota,
            queries=queries,
            output_dir=fes_img_dir,
            id_prefix="fes",
            start_index=next_fes_id,
            session=session,
            seen_titles=seen_titles,
            seen_sha256=seen_sha256,
            seen_dhashes=seen_dhashes,
            sleep_seconds=0.15,
        )
        if len(batch) < quota:
            raise RuntimeError(f"Quota non atteint pour Fès/{class_name} : {len(batch)}/{quota}")
        fes_entries.extend(batch)
        next_fes_id += len(batch)

    ood_entries: List[CuratedImageEntry] = []
    next_ood_id = 1
    for ood_cat, quota, queries in OOD_20_PLAN:
        batch = collect_quota_from_queries(
            dataset_type="ood_20",
            label=ood_cat,
            expected_known_class=False,
            target_count=quota,
            queries=queries,
            output_dir=ood_img_dir,
            id_prefix="ood",
            start_index=next_ood_id,
            session=session,
            seen_titles=seen_titles,
            seen_sha256=seen_sha256,
            seen_dhashes=seen_dhashes,
            sleep_seconds=0.15,
        )
        if len(batch) < quota:
            raise RuntimeError(f"Quota non atteint pour OOD/{ood_cat} : {len(batch)}/{quota}")
        ood_entries.extend(batch)
        next_ood_id += len(batch)

    export_curated_manifest_csv(fes_entries, fes_manifest)
    export_curated_manifest_csv(ood_entries, ood_manifest)

    summary: Dict[str, object] = {
        "fes_50_total": len(fes_entries),
        "fes_50_by_class": {cls: sum(1 for e in fes_entries if e.label == cls) for cls, _, _ in FES_50_PLAN},
        "fes_50_strictly_fes_count": sum(1 for e in fes_entries if e.location_scope == "Fes"),
        "fes_50_faces_masked_total": sum(e.faces_masked for e in fes_entries),
        "ood_20_total": len(ood_entries),
        "ood_20_by_category": {cat: sum(1 for e in ood_entries if e.label == cat) for cat, _, _ in OOD_20_PLAN},
        "ood_20_faces_masked_total": sum(e.faces_masked for e in ood_entries),
    }

    summary_path = PROJECT_ROOT / "data" / "vision_external_datasets_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
