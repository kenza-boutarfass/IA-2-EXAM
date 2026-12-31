"""Script de collecte vérifiée du Corpus RAG de Fès (>= 20 documents en accès libre — C6, PRUD-1, PRUD-4).

Récupère en direct via l'API publique officielle MediaWiki (Wikipédia francophone, licence CC BY-SA 4.0)
et la fiche officielle du patrimoine mondial UNESCO (Médina de Fès, réf. 170) plus de 20 documents
structurés par sections réelles sur les monuments, l'histoire et l'architecture de Fès.

Produit :
- `data/corpus/documents/*.txt` : textes complets structurés avec sections (`== Section ==`)
- `data/corpus/corpus_inventory.csv` : inventaire C6 obligatoire (doc_id, title, organization, date, url, license, local_file)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.corpus import CorpusDocumentMeta, save_corpus_inventory

WIKI_FR_API = "https://fr.wikipedia.org/w/api.php"
UNESCO_FES_URL = "https://whc.unesco.org/fr/list/170/"
USER_AGENT = "FesGuideAcademicProject/0.1 (https://github.com/kenza-boutarfass/IA-2-EXAM; academic-heritage@edu.ma)"

# 25 articles de référence francophones vérifiés (licence libre CC BY-SA 4.0) + notice UNESCO (total = 26 docs >= 20 C6)
# Couvre explicitement :
# - La médina et la fondation de Fès (avec les 2 versions historiques : 789 par Idriss Ier vs 808-809 par Idriss II — PRUD-1 & Scénario 3)
# - Al Quaraouiyine & Fatima al-Fihriya, Médersas Bou Inania, Attarine, Seffarine, Cherratine
# - Bab Boujloud, Mausolée de Moulay Idriss II, Musée du Batha, Palais royal (Fès), Mosquée des Andalous
# - Borj Nord, Fès el-Bali, Mellah, Synagogue Aben Danan, Zellige, Muqarnas, Architecture islamique, Mérinides, Idrissides
WIKI_CORPUS_SPECS: List[Tuple[str, str, str]] = [
    ("doc_01_medina_fes", "Médina de Fès", "medina_unesco"),
    ("doc_02_histoire_fes", "Fès", "histoire_fondation"),
    ("doc_03_al_quaraouiyine", "Université Al Quaraouiyine", "mosquee_universite"),
    ("doc_04_bou_inania", "Médersa Bou Inania de Fès", "medersa"),
    ("doc_05_al_attarine", "Médersa Attarine", "medersa"),
    ("doc_06_seffarine", "Médersa Seffarine", "medersa"),
    ("doc_07_cherratine", "Médersa Cherratine", "medersa"),
    ("doc_08_bab_boujloud", "Bab Boujloud", "portes_remparts"),
    ("doc_09_moulay_idriss_ii", "Mausolée de Moulay Idriss II", "sanctuaire"),
    ("doc_10_dar_batha", "Musée du Batha", "musee_palais"),
    ("doc_11_palais_royal_fes", "Palais royal (Fès)", "palais_royal"),
    ("doc_12_mosquee_andalous", "Mosquée des Andalous", "mosquee"),
    ("doc_13_borj_nord", "Borj Nord", "fortification"),
    ("doc_14_fes_el_bali", "Fès el-Bali", "quartier_historique"),
    ("doc_15_mellah", "Mellah", "quartier_historique"),
    ("doc_16_synagogue_aben_danan", "Synagogue Aben Danan", "patrimoine_judeo_marocain"),
    ("doc_17_fatima_al_fihriya", "Fatima al-Fihriya", "personnalite_historique"),
    ("doc_18_idris_ier", "Idris Ier", "fondation_fes"),
    ("doc_19_idris_ii", "Idris II", "fondation_fes"),
    ("doc_20_medersa", "Médersa", "architecture_islamique"),
    ("doc_21_architecture_islamique", "Architecture islamique", "architecture_islamique"),
    ("doc_22_zellige", "Zellige", "architecture_marocaine"),
    ("doc_23_muqarnas", "Muqarnas", "architecture_marocaine"),
    ("doc_24_merinides", "Mérinides", "dynastie_fes"),
    ("doc_25_idrissides", "Idrissides", "dynastie_fondation"),
]


def fetch_wikipedia_fr_article(title: str, session: requests.Session) -> Dict[str, str]:
    """Récupère le texte intégral structuré (`extracts` en texte brut) et la date exacte de révision."""
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "redirects": 1,
        "prop": "extracts|revisions|info",
        "explaintext": 1,
        "exsectionformat": "wiki",
        "rvprop": "timestamp",
        "inprop": "url",
    }
    resp = session.get(WIKI_FR_API, params=params, timeout=(15, 30))
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    page = next(iter(pages.values()))
    if "missing" in page or not page.get("extract"):
        raise ValueError(f"Article Wikipédia FR introuvable ou vide : {title!r}")

    revs = page.get("revisions") or []
    rev_date = (revs[0].get("timestamp") or "2026-01-01")[:10] if revs else "2026-01-01"
    return {
        "canonical_title": page.get("title", title),
        "extract": page["extract"].strip(),
        "date": rev_date,
        "url": page.get("fullurl") or f"https://fr.wikipedia.org/wiki/{title.replace(' ', '_')}",
    }


def fetch_unesco_medina_fes(session: requests.Session) -> Dict[str, str] | None:
    """Tente de récupérer la notice officielle UNESCO (Médina de Fès, réf. 170) en français."""
    try:
        resp = session.get(UNESCO_FES_URL, timeout=(15, 30))
        if resp.status_code != 200:
            return None
        html_text = resp.text
        # Extraction propre des paragraphes principaux de la fiche UNESCO sans balises HTML
        paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", html_text, flags=re.DOTALL | re.IGNORECASE)
        cleaned_paras: List[str] = []
        for raw_p in paragraphs:
            text = re.sub(r"<[^>]+>", " ", raw_p)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) >= 120 and ("Fès" in text or "médina" in text.lower() or "patrimoine" in text.lower()):
                cleaned_paras.append(text)
        if len(cleaned_paras) < 2:
            return None
        body = "== Valeur universelle exceptionnelle (UNESCO) ==\n\n" + "\n\n".join(cleaned_paras[:12])
        return {
            "canonical_title": "Médina de Fès — Liste du patrimoine mondial (UNESCO, réf. 170)",
            "extract": body,
            "date": "1981 (inscription UNESCO, consulté 2026)",
            "url": UNESCO_FES_URL,
        }
    except requests.RequestException:
        return None


def main() -> None:
    docs_dir = PROJECT_ROOT / "data" / "corpus" / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    inventory_csv = PROJECT_ROOT / "data" / "corpus" / "corpus_inventory.csv"

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    inventory: List[CorpusDocumentMeta] = []

    # 1. Notice officielle UNESCO (Médina de Fès, site n° 170 inscrit en 1981)
    unesco_data = fetch_unesco_medina_fes(session)
    if unesco_data is not None:
        doc_id = "doc_00_unesco_medina_fes"
        rel_file = f"documents/{doc_id}.txt"
        (PROJECT_ROOT / "data" / "corpus" / rel_file).write_text(unesco_data["extract"], encoding="utf-8")
        inventory.append(
            CorpusDocumentMeta(
                doc_id=doc_id,
                title=unesco_data["canonical_title"],
                organization="UNESCO — Centre du patrimoine mondial",
                date=unesco_data["date"],
                url=unesco_data["url"],
                license="CC BY-SA 3.0 IGO (UNESCO Open Access)",
                local_file=rel_file,
                language="fr",
                topic="medina_unesco",
            )
        )
        print(f"[OK] {doc_id} ({len(unesco_data['extract'])} chars)", flush=True)

    # 2. 24 articles patrimoniaux Wikipédia FR vérifiés (CC BY-SA 4.0)
    for doc_id, wiki_title, topic in WIKI_CORPUS_SPECS:
        try:
            art = fetch_wikipedia_fr_article(wiki_title, session=session)
        except Exception as exc:
            print(f"[WARN] Échec pour {wiki_title}: {exc}", flush=True)
            continue

        rel_file = f"documents/{doc_id}.txt"
        out_path = PROJECT_ROOT / "data" / "corpus" / rel_file
        out_path.write_text(art["extract"], encoding="utf-8")

        inventory.append(
            CorpusDocumentMeta(
                doc_id=doc_id,
                title=art["canonical_title"],
                organization="Wikipédia francophone (Wikimedia Foundation)",
                date=art["date"],
                url=art["url"],
                license="CC BY-SA 4.0",
                local_file=rel_file,
                language="fr",
                topic=topic,
            )
        )
        print(f"[OK] {doc_id} -> {art['canonical_title']} ({len(art['extract'])} chars, {art['date']})", flush=True)
        time.sleep(0.15)

    if len(inventory) < 20:
        raise RuntimeError(f"Contrainte C6 non satisfaite : seulement {len(inventory)} documents collectés (< 20).")

    save_corpus_inventory(inventory, inventory_csv)
    print(json.dumps({"total_documents": len(inventory), "inventory_csv": str(inventory_csv)}, indent=2))


if __name__ == "__main__":
    main()
