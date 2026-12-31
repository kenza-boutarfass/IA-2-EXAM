"""Générateur contrôlé et reproductible des 300 exemples train + 50 exemples val pour F5 (Tâche 08).

Conformément au cahier des charges (page 2) :
- 300 exemples d'entraînement (`data/nlp/train.jsonl`) et 50 exemples de validation (`data/nlp/val.jsonl`)
  peuvent être générés de façon synthétique diversifiée.
- Les **50 exemples de test** (`data/nlp/test_manual.jsonl`) doivent être **écrits et annotés à la main**
  par l'étudiant (via `scripts/annotate_manual_test_50.py`).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.reproducibility import set_global_seed
from src.nlp.schema import VisitDatasetExample, VisitPreferences, check_no_split_overlap

LIEUX_FES: List[Tuple[Optional[str], List[str]]] = [
    (None, ["", "à Fès", "dans la médina"]),
    ("Médersa Bou Inania", ["à la médersa Bou Inania", "autour de Bou Inania", "près de la médersa Bou Inania"]),
    ("Université Al Quaraouiyine", ["autour d'Al Quaraouiyine", "près de la mosquée Al Quaraouiyine", "vers Al Quaraouiyine"]),
    ("Bab Boujloud", ["en partant de Bab Boujloud", "depuis la porte Bab Boujloud", "près de Bab Boujloud"]),
    ("Médersa Attarine", ["à la médersa Attarine", "autour de la médersa Attarine"]),
    ("Fondouk el-Nejjarine", ["vers la place Nejjarine", "près du musée Nejjarine"]),
    ("Tanneries Chouara", ["du côté des tanneries Chouara", "vers les tanneries de Fès"]),
    ("Musée du Batha", ["autour du musée du Batha", "en commençant par Dar Batha"]),
    ("Mellah de Fès", ["dans le quartier du Mellah", "autour du Mellah et de la synagogue"]),
    ("Borj Nord", ["du côté du Borj Nord", "depuis le fort Borj Nord"]),
    ("Jardin Jnan Sbil", ["près du jardin Jnan Sbil", "en passant par Jnan Sbil"]),
    ("Fès el-Bali", ["dans Fès el-Bali", "au cœur de Fès el-Bali"]),
    ("Palais royal (Dar al-Makhzen)", ["devant le Palais royal", "près des portes du Palais royal"]),
    ("Place Seffarine", ["autour de la place Seffarine", "vers Seffarine"]),
    ("Mausolée de Moulay Idriss II", ["près du mausolée Moulay Idriss II", "autour de Moulay Idriss II"]),
]

DUREES: List[Tuple[Optional[int], List[str]]] = [
    (None, [""]),
    (45, ["45 minutes", "trois quarts d'heure"]),
    (60, ["une heure", "1h", "environ 60 minutes"]),
    (90, ["une heure et demie", "1h30", "90 minutes"]),
    (120, ["deux heures", "2 heures", "2h devant moi"]),
    (150, ["2h30", "deux heures et demie"]),
    (180, ["trois heures", "3 heures", "3h libres"]),
    (210, ["3h30", "trois heures et demie"]),
    (240, ["quatre heures", "une demi-journée", "4 heures"]),
    (300, ["cinq heures", "5h"]),
    (360, ["six heures", "6h", "une bonne partie de la journée"]),
    (480, ["toute la journée", "une journée complète", "8 heures"]),
]

INTERETS_PHRASES: List[Tuple[str, List[str]]] = [
    ("medersas", ["les médersas", "les anciennes médersas mérinides", "les écoles coraniques historiques"]),
    ("architecture", ["l'architecture traditionnelle", "le zellige et les portes sculptées", "les colonnes et voûtes"]),
    ("musees", ["les musées", "les collections d'art et musées", "les palais-musées"]),
    ("artisanat", ["l'artisanat du cuir et du bois", "les tanneries et ateliers d'artisans", "le savoir-faire artisanal"]),
    ("souks", ["les souks animés", "les marchés aux épices", "les ruelles commerçantes"]),
    ("mosquees", ["les mosquées historiques", "les sanctuaires et mosquées"]),
    ("jardins", ["les jardins ombragés", "un coin de verdure et des jardins"]),
    ("histoire", ["l'histoire de la ville", "les récits historiques et dynasties", "le patrimoine historique"]),
    ("patrimoine_juif", ["le patrimoine judéo-marocain", "les synagogues et l'ancien quartier juif"]),
    ("panoramas", ["les points de vue panoramiques", "les forts et vues sur la médina"]),
]

MOBILITES: List[Tuple[Optional[str], List[str]]] = [
    (None, [""]),
    (
        "normale",
        [
            "je marche normalement",
            "aucun souci pour marcher et monter des escaliers",
            "je suis bon marcheur",
            "rythme de marche classique",
        ],
    ),
    (
        "lente",
        [
            "je marche lentement",
            "je préfère un rythme calme avec des pauses",
            "je suis avec mes parents âgés, on avance doucement",
            "j'ai du mal à marcher vite",
            "pas trop de marche rapide s'il vous plaît",
        ],
    ),
    (
        "pmr",
        [
            "je suis en fauteuil roulant",
            "j'ai une mobilité réduite et je dois éviter les escaliers",
            "accès PMR indispensable sans marches",
            "nous avons une poussette/fauteuil, pas de ruelles pentues ni d'escaliers",
        ],
    ),
]

TEMPLATES: List[str] = [
    "Bonjour, je voudrais organiser une visite {lieu_p} {duree_p} {interets_p} {mob_p}.",
    "Salut FèsGuide ! {interets_cap} {duree_p} {lieu_p} {mob_p}.",
    "Peux-tu me proposer un parcours {lieu_p} ? {duree_cap} {interets_p} {mob_p}.",
    "Je visite Fès aujourd'hui : {interets_p} {lieu_p}, {duree_p} {mob_p}.",
    "On cherche un itinéraire {lieu_p} {duree_p}. {interets_cap} {mob_p}.",
    "Quel circuit conseilles-tu {lieu_p} ? {mob_cap} {duree_p} {interets_p}.",
    "J'aimerais découvrir {interets_raw} {lieu_p} {duree_p} {mob_p}.",
    "Prépare-moi une balade {lieu_p} {duree_p}, surtout pour {interets_raw}. {mob_cap}.",
]


def _clean_sentence(text: str) -> str:
    s = " ".join(text.split())
    s = s.replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace("..", ".").replace(", .", ".")
    s = s.replace(": ,", ":").replace("  ", " ").strip()
    if s and s[-1] not in ".!?":
        s += "."
    return s


def _build_one_candidate(rng: random.Random) -> Tuple[str, VisitPreferences]:
    # 1. Lieu (35 % null pour couvrir les demandes générales)
    if rng.random() < 0.35:
        lieu_val, lieu_phrase = None, rng.choice(["", "à Fès", "dans la médina"])
    else:
        lieu_val, phrases = rng.choice(LIEUX_FES[1:])
        lieu_phrase = rng.choice(phrases)

    # 2. Durée (20 % null pour déclencher F11 en production)
    if rng.random() < 0.20:
        duree_val, duree_phrase, duree_cap = None, "", ""
    else:
        duree_val, phrases = rng.choice(DUREES[1:])
        raw_d = rng.choice(phrases)
        duree_phrase = rng.choice([f"pendant {raw_d}", f"d'environ {raw_d}", f"pour {raw_d}", f"(j'ai {raw_d})"])
        duree_cap = rng.choice([f"J'ai {raw_d}.", f"Je dispose de {raw_d}."])

    # 3. Intérêts (0 à 3 catégories)
    n_int = rng.choices([0, 1, 2, 3], weights=[0.08, 0.44, 0.36, 0.12], k=1)[0]
    chosen_int = rng.sample(INTERETS_PHRASES, k=n_int)
    interet_keys = sorted([k for k, _ in chosen_int])
    interet_texts = [rng.choice(ph) for _, ph in chosen_int]

    if not interet_texts:
        interets_raw = "les incontournables"
        interets_p = ""
        interets_cap = "Je veux voir les principaux lieux."
    elif len(interet_texts) == 1:
        interets_raw = interet_texts[0]
        interets_p = rng.choice([f"en privilégiant {interets_raw}", f"car j'aime {interets_raw}", f"axé sur {interets_raw}"])
        interets_cap = f"J'adore {interets_raw}."
    else:
        interets_raw = ", ".join(interet_texts[:-1]) + f" et {interet_texts[-1]}"
        interets_p = rng.choice([f"autour de {interets_raw}", f"car je m'intéresse à {interets_raw}", f"pour voir {interets_raw}"])
        interets_cap = f"J'aime beaucoup {interets_raw}."

    # 4. Mobilité (28 % null pour déclencher F11)
    if rng.random() < 0.28:
        mob_val, mob_phrase, mob_cap = None, "", ""
    else:
        mob_val, phrases = rng.choice(MOBILITES[1:])
        raw_m = rng.choice(phrases)
        mob_phrase = rng.choice([f"et {raw_m}", f"; {raw_m}", f"({raw_m})"])
        mob_cap = raw_m[0].upper() + raw_m[1:] + "."

    tpl = rng.choice(TEMPLATES)
    if "interets_raw" in tpl and not interet_keys:
        tpl = TEMPLATES[0]

    msg = _clean_sentence(
        tpl.format(
            lieu_p=lieu_phrase,
            duree_p=duree_phrase,
            duree_cap=duree_cap,
            interets_p=interets_p,
            interets_cap=interets_cap,
            interets_raw=interets_raw,
            mob_p=mob_phrase,
            mob_cap=mob_cap,
        )
    )
    prefs = VisitPreferences(
        lieu=lieu_val,
        duree=duree_val,
        interets=interet_keys,
        mobilite=mob_val,
    )
    return msg, prefs


def generate_train_and_val(seed: int = 42, n_train: int = 300, n_val: int = 50) -> Tuple[List[VisitDatasetExample], List[VisitDatasetExample]]:
    rng = random.Random(seed)
    seen_msgs = set()
    all_pairs: List[Tuple[str, VisitPreferences]] = []

    target_total = n_train + n_val
    attempts = 0
    while len(all_pairs) < target_total and attempts < 50000:
        attempts += 1
        msg, prefs = _build_one_candidate(rng)
        norm = msg.lower().strip()
        if len(norm) < 18 or norm in seen_msgs:
            continue
        seen_msgs.add(norm)
        all_pairs.append((msg, prefs))

    if len(all_pairs) < target_total:
        raise RuntimeError(f"Impossible de générer {target_total} messages uniques.")

    rng.shuffle(all_pairs)
    train_examples = [
        VisitDatasetExample(
            example_id=f"tr_{i:03d}",
            split="train",
            author_type="synthetic_controlled",
            message=msg,
            target=prefs,
        )
        for i, (msg, prefs) in enumerate(all_pairs[:n_train], start=1)
    ]
    val_examples = [
        VisitDatasetExample(
            example_id=f"va_{i:03d}",
            split="val",
            author_type="synthetic_controlled",
            message=msg,
            target=prefs,
        )
        for i, (msg, prefs) in enumerate(all_pairs[n_train:target_total], start=1)
    ]
    return train_examples, val_examples


def write_jsonl(examples: List[VisitDatasetExample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for ex in examples:
            handle.write(json.dumps(ex.model_dump(), ensure_ascii=False) + "\n")


def main() -> None:
    set_global_seed(42)
    out_dir = PROJECT_ROOT / "data" / "nlp"
    train_ex, val_ex = generate_train_and_val(seed=42, n_train=300, n_val=50)
    audit = check_no_split_overlap(train_ex, val_ex)

    write_jsonl(train_ex, out_dir / "train.jsonl")
    write_jsonl(val_ex, out_dir / "val.jsonl")

    # Crée un petit fichier exemple de 3 lignes (non utilisé en évaluation) pour montrer le format exact du test manuel
    template_examples = [
        VisitDatasetExample(
            example_id="tpl_001",
            split="test",
            author_type="manual_human",
            message="J'aime les médersas, j'ai trois heures et je marche lentement.",
            target=VisitPreferences(lieu=None, duree=180, interets=["medersas"], mobilite="lente"),
        ),
        VisitDatasetExample(
            example_id="tpl_002",
            split="test",
            author_type="manual_human",
            message="Nous voulons visiter autour de Bab Boujloud en 1h30 avec un fauteuil roulant, surtout l'architecture.",
            target=VisitPreferences(lieu="Bab Boujloud", duree=90, interets=["architecture"], mobilite="pmr"),
        ),
        VisitDatasetExample(
            example_id="tpl_003",
            split="test",
            author_type="manual_human",
            message="Que voir au Mellah ? J'aime l'histoire et le patrimoine juif.",
            target=VisitPreferences(lieu="Mellah de Fès", duree=None, interets=["histoire", "patrimoine_juif"], mobilite=None),
        ),
    ]
    write_jsonl(template_examples, out_dir / "test_manual_template.jsonl")

    print(json.dumps({"status": "ok", "audit": audit, "output_dir": str(out_dir)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
