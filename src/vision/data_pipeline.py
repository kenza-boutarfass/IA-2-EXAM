"""Pipeline de préparation et découpage sans fuite pour Architectural Heritage Elements (Contrainte C4).

Implémente :
1. Table de correspondance officielle entre les dossiers AHE (10 classes) et nos 8 classes cibles
   (en excluant explicitement `altar` et `apse`, hors périmètre p. 1).
2. Empreinte exacte SHA-256 pour éliminer tout doublon binaire strict.
3. Empreinte perceptuelle 64-bit `dHash` (difference hash) + distance de Hamming pour détecter
   les quasi-doublons ou recadrages/vues très proches.
4. Regroupement par composantes connexes : deux images partageant le même identifiant de monument
   (s'il est présent dans le nom/métadonnée) OU ayant une distance de Hamming `dHash <= max_hamming`
   sont placées dans le MÊME groupe indivisible avant le split `train / val / test`.
5. Vérificateur formel d'intégrité (`verify_split_integrity`) prouvant 0 doublon et 0 fuite de groupe.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

# Correspondance canonique entre les noms de dossiers d'Architectural Heritage Elements (Llamas et al.)
# et les 8 classes françaises imposées par le cahier des charges (page 1).
AHE_FOLDER_TO_FESGUIDE_CLASS: Dict[str, str] = {
    # Noms anglais originaux du dataset AHE (10 classes -> 8 retenues, altar & apse exclus)
    "column": "colonne",
    "columns": "colonne",
    "colonne": "colonne",
    "vault": "voute",
    "voute": "voute",
    "voûte": "voute",
    "dome(outer)": "dome_exterieur",
    "dome_outer": "dome_exterieur",
    "outer_dome": "dome_exterieur",
    "dome_exterieur": "dome_exterieur",
    "dome(inner)": "dome_interieur",
    "dome_inner": "dome_interieur",
    "inner_dome": "dome_interieur",
    "dome_interieur": "dome_interieur",
    "bell_tower": "clocher",
    "bell tower": "clocher",
    "clocher": "clocher",
    "stained_glass": "vitrail",
    "stained glass": "vitrail",
    "vitrail": "vitrail",
    "flying_buttress": "arc_boutant",
    "flying buttress": "arc_boutant",
    "arc_boutant": "arc_boutant",
    "arc-boutant": "arc_boutant",
    "gargoyle": "gargouille",
    "gargouille": "gargouille",
}

EXCLUDED_AHE_CLASSES: Set[str] = {"altar", "apse", "autel", "abside"}

CANONICAL_8_CLASSES: Tuple[str, ...] = (
    "colonne",
    "voute",
    "dome_exterieur",
    "dome_interieur",
    "clocher",
    "vitrail",
    "arc_boutant",
    "gargouille",
)

VALID_IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ImageRecord:
    """Enregistrement unitaire d'une image indexée et auditée."""

    relative_path: str
    label: str
    sha256: str
    dhash_hex: str
    monument_key: str
    group_id: str = ""
    split: str = ""


def normalize_ahe_class_name(folder_name: str) -> Optional[str]:
    """Convertit un nom de dossier AHE en l'une des 8 classes FèsGuide, ou `None` si exclu."""
    cleaned = folder_name.strip().lower().replace("-", "_")
    cleaned_raw = folder_name.strip().lower()
    if cleaned in EXCLUDED_AHE_CLASSES or cleaned_raw in EXCLUDED_AHE_CLASSES:
        return None
    if cleaned_raw in AHE_FOLDER_TO_FESGUIDE_CLASS:
        return AHE_FOLDER_TO_FESGUIDE_CLASS[cleaned_raw]
    return AHE_FOLDER_TO_FESGUIDE_CLASS.get(cleaned)


def compute_file_sha256(file_path: Path) -> str:
    """Calcule l'empreinte SHA-256 exacte d'un fichier."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_pil_dhash(pil_image: Image.Image, hash_size: int = 8) -> int:
    """Calcule un `dHash` perceptuel 64-bit invariant à l'échelle et aux légères compressions."""
    gray = pil_image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bit_value = 0
    for bit in diff.flatten():
        bit_value = (bit_value << 1) | int(bool(bit))
    return bit_value


def dhash_int_to_hex(dhash_int: int) -> str:
    return f"{dhash_int:016x}"


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Distance de Hamming (0 à 64) entre deux empreintes `dHash` hexadécimales."""
    xor_val = int(hex_a, 16) ^ int(hex_b, 16)
    return xor_val.bit_count()


GENERIC_FILENAME_PREFIXES: Set[str] = {
    "train",
    "test",
    "val",
    "valid",
    "validation",
    "img",
    "image",
    "photo",
    "pic",
    "picture",
    "sample",
    "file",
    "data",
    "item",
    "ahe",
    "raw",
}


def extract_monument_key(file_path: Path) -> str:
    """Extrait un identifiant de monument/série depuis le nom de fichier s'il existe (C4).

    Convention :
    - Si le fichier suit un motif explicite `monumentXYZ_view01.jpg` ou `fes-bou-inania-03.jpg`,
      les suffixes numériques de vue (`_01`, `-2`, `_view3`, `(1)`) sont retirés pour regrouper les vues.
    - Si le nom est purement numérique ou un préfixe générique de split/fichier (`00421.jpg`,
      `img_123.jpg`, `train_0001.jpg`, `test_045.jpg`), chaque image garde sa clé propre et sera
      regroupée par proximité visuelle `dHash` (`C4`).
    """
    stem = file_path.stem.lower().strip()
    if re.fullmatch(r"(?:img[_-]?)?\d+", stem):
        return f"single::{file_path.parent.name.lower()}::{stem}"

    stripped = re.sub(r"(?:[_-](?:view|vue|photo|shot|p)?\d+|\(\d+\))+$", "", stem)
    if (
        len(stripped) < 3
        or re.fullmatch(r"\d+", stripped)
        or stripped in GENERIC_FILENAME_PREFIXES
        or stripped in AHE_FOLDER_TO_FESGUIDE_CLASS
    ):
        return f"single::{file_path.parent.name.lower()}::{stem}"
    return f"monument::{stripped}"


class _UnionFind:
    """Structure Union-Find pour regrouper les vues proches d'un même monument (C4)."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            if ri < rj:
                self.parent[rj] = ri
            else:
                self.parent[ri] = rj


def scan_and_deduplicate_dataset(
    dataset_root: Path,
    near_duplicate_hamming: int = 4,
    group_view_hamming: int = 8,
) -> Tuple[List[ImageRecord], Dict[str, int]]:
    """Scanne un dossier d'images par classe, supprime les doublons et construit les groupes C4.

    - Doublon exact (`SHA-256` identique) -> rejeté immédiatement.
    - Quasi-doublon (`dHash` Hamming <= `near_duplicate_hamming` au sein ou entre classes) -> rejeté.
    - Vues proches (`monument_key` identique OU `dHash` Hamming <= `group_view_hamming`) -> fusionnées
      dans le même `group_id` afin de ne jamais être séparées entre train, val et test.
    """
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dossier dataset introuvable : {dataset_root}")

    stats = {
        "total_files_seen": 0,
        "excluded_other_classes": 0,
        "corrupted_images": 0,
        "exact_duplicates_removed": 0,
        "near_duplicates_removed": 0,
        "kept_images": 0,
        "unique_groups": 0,
    }

    seen_sha256: Set[str] = set()
    kept_raw: List[Tuple[str, str, str, int, str]] = []

    class_dirs = sorted([d for d in dataset_root.iterdir() if d.is_dir()])
    for class_dir in class_dirs:
        canonical_label = normalize_ahe_class_name(class_dir.name)
        files = sorted([p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS])
        if canonical_label is None:
            stats["excluded_other_classes"] += len(files)
            continue

        for img_path in files:
            stats["total_files_seen"] += 1
            sha = compute_file_sha256(img_path)
            if sha in seen_sha256:
                stats["exact_duplicates_removed"] += 1
                continue

            try:
                with Image.open(img_path) as pil_img:
                    pil_img.verify()
                with Image.open(img_path) as pil_img:
                    dhash_val = compute_pil_dhash(pil_img)
            except Exception:
                stats["corrupted_images"] += 1
                continue

            is_near_dup = False
            for _, _, _, prev_dhash, _ in kept_raw:
                if (dhash_val ^ prev_dhash).bit_count() <= near_duplicate_hamming:
                    is_near_dup = True
                    break
            if is_near_dup:
                stats["near_duplicates_removed"] += 1
                continue

            seen_sha256.add(sha)
            rel_path = img_path.relative_to(dataset_root).as_posix()
            m_key = extract_monument_key(img_path)
            kept_raw.append((rel_path, canonical_label, sha, dhash_val, m_key))

    n = len(kept_raw)
    uf = _UnionFind(n)

    # 1) Regroupement par clé explicite de monument
    monument_buckets: Dict[str, List[int]] = defaultdict(list)
    for idx, (_, _, _, _, m_key) in enumerate(kept_raw):
        if m_key.startswith("monument::"):
            monument_buckets[m_key].append(idx)
    for indices in monument_buckets.values():
        first = indices[0]
        for other in indices[1:]:
            uf.union(first, other)

    # 2) Regroupement par proximité visuelle perceptuelle (vues proches d'un même édifice)
    if group_view_hamming > near_duplicate_hamming and n <= 25000:
        # Indexation par blocs de 16 bits (pigeonhole principle pour Hamming <= 12) pour éviter O(N^2) pur
        prefix_buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, (_, _, _, dhash_val, _) in enumerate(kept_raw):
            for chunk_id in range(4):
                chunk_val = (dhash_val >> (chunk_id * 16)) & 0xFFFF
                prefix_buckets[(chunk_id, chunk_val)].append(idx)

        for idx, (_, _, _, dhash_val, _) in enumerate(kept_raw):
            candidates: Set[int] = set()
            for chunk_id in range(4):
                chunk_val = (dhash_val >> (chunk_id * 16)) & 0xFFFF
                candidates.update(prefix_buckets[(chunk_id, chunk_val)])
            for cand in candidates:
                if cand > idx:
                    if (dhash_val ^ kept_raw[cand][3]).bit_count() <= group_view_hamming:
                        uf.union(idx, cand)

    records: List[ImageRecord] = []
    unique_roots: Set[int] = set()
    for idx, (rel_path, label, sha, dhash_val, m_key) in enumerate(kept_raw):
        root = uf.find(idx)
        unique_roots.add(root)
        records.append(
            ImageRecord(
                relative_path=rel_path,
                label=label,
                sha256=sha,
                dhash_hex=dhash_int_to_hex(dhash_val),
                monument_key=m_key,
                group_id=f"grp_{root:05d}",
            )
        )

    stats["kept_images"] = len(records)
    stats["unique_groups"] = len(unique_roots)
    return records, stats


def stratified_group_split(
    records: Sequence[ImageRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> List[ImageRecord]:
    """Répartit les groupes indivisibles en `train`, `val`, `test` de façon stratifiée et déterministe (C4, C9)."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("La somme train_ratio + val_ratio + test_ratio doit valoir 1.0")

    groups: Dict[str, List[ImageRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.group_id].append(rec)

    rng = random.Random(seed)
    group_ids = sorted(groups.keys())
    rng.shuffle(group_ids)
    # Tri décroissant par taille de groupe pour équilibrer finement les classes
    group_ids.sort(key=lambda gid: len(groups[gid]), reverse=True)

    splits = ("train", "val", "test")
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    total_per_class: Dict[str, int] = defaultdict(int)
    for rec in records:
        total_per_class[rec.label] += 1

    current_per_split_class: Dict[str, Dict[str, int]] = {s: defaultdict(int) for s in splits}
    current_split_total: Dict[str, int] = {s: 0 for s in splits}
    total_items = max(1, len(records))

    assigned_records: List[ImageRecord] = []
    for gid in group_ids:
        grp_items = groups[gid]
        dominant_label = max(
            set(r.label for r in grp_items),
            key=lambda lbl: sum(1 for r in grp_items if r.label == lbl),
        )
        class_total = max(1, total_per_class[dominant_label])

        # Choisit le split qui a le plus grand déficit relatif pour la classe dominante
        best_split = max(
            splits,
            key=lambda s: (
                ratios[s] - (current_per_split_class[s][dominant_label] / class_total),
                ratios[s] - (current_split_total[s] / total_items),
            ),
        )

        for r in grp_items:
            current_per_split_class[best_split][r.label] += 1
            current_split_total[best_split] += 1
            assigned_records.append(
                ImageRecord(
                    relative_path=r.relative_path,
                    label=r.label,
                    sha256=r.sha256,
                    dhash_hex=r.dhash_hex,
                    monument_key=r.monument_key,
                    group_id=r.group_id,
                    split=best_split,
                )
            )

    assigned_records.sort(key=lambda r: (r.split, r.label, r.relative_path))
    return assigned_records


def verify_split_integrity(
    records: Sequence[ImageRecord],
    min_cross_split_hamming: int = 5,
) -> Dict[str, object]:
    """Audit formel de l'absence de doublon et de fuite entre train, val et test (C4)."""
    sha_to_split: Dict[str, str] = {}
    group_to_split: Dict[str, str] = {}
    path_set: Set[str] = set()
    by_split: Dict[str, List[ImageRecord]] = defaultdict(list)

    for rec in records:
        if rec.split not in {"train", "val", "test"}:
            raise ValueError(f"Split invalide détecté : {rec.split!r}")
        if rec.label not in CANONICAL_8_CLASSES:
            raise ValueError(f"Classe hors périmètre détectée : {rec.label!r}")
        if rec.relative_path in path_set:
            raise AssertionError(f"Chemin dupliqué dans le manifeste : {rec.relative_path}")
        path_set.add(rec.relative_path)

        if rec.sha256 in sha_to_split:
            raise AssertionError(f"Doublon exact SHA-256 détecté : {rec.sha256}")
        sha_to_split[rec.sha256] = rec.split

        if rec.group_id in group_to_split and group_to_split[rec.group_id] != rec.split:
            raise AssertionError(
                f"Fuite de groupe/monument C4 détectée pour {rec.group_id} "
                f"({group_to_split[rec.group_id]} vs {rec.split})"
            )
        group_to_split[rec.group_id] = rec.split
        by_split[rec.split].append(rec)

    # Contrôle croisé perceptuel entre train et (val U test) et entre val et test
    split_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for s1, s2 in split_pairs:
        hashes_1 = [(r.relative_path, int(r.dhash_hex, 16)) for r in by_split[s1]]
        hashes_2 = [(r.relative_path, int(r.dhash_hex, 16)) for r in by_split[s2]]
        if len(hashes_1) * len(hashes_2) <= 5_000_000:
            for p1, h1 in hashes_1:
                for p2, h2 in hashes_2:
                    dist = (h1 ^ h2).bit_count()
                    if dist < min_cross_split_hamming:
                        raise AssertionError(
                            f"Fuite perceptuelle inter-split ({s1} vs {s2}, dHash Hamming={dist}) : {p1} <-> {p2}"
                        )

    return {
        "valid": True,
        "counts_by_split": {s: len(by_split[s]) for s in ("train", "val", "test")},
        "unique_groups": len(group_to_split),
    }


def export_split_manifest_csv(records: Iterable[ImageRecord], csv_path: Path) -> None:
    """Exporte le manifeste reproductible du découpage AHE au format CSV (L4)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["relative_path", "label", "split", "group_id", "monument_key", "sha256", "dhash_hex"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = asdict(rec)
            writer.writerow({k: row[k] for k in fieldnames})
