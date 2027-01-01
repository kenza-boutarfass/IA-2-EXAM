"""Générateur du Carnet de visite PDF FèsGuide (Exigence F15).

Produit un document PDF propre contenant :
- Préférences de visite (sans aucune donnée GPS — C12)
- Étapes de l'itinéraire, durées de marche/visite, accès et mentions « à confirmer » (F12)
- Récits historiques, corrections validées par le guide (F16) et sources citées [Titre, Date, Section] (F7)
- Contact officiel du guide culturel agréé (F13)
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from fpdf import FPDF


def _to_latin1_safe(text: str) -> str:
    """Remplace les caractères Unicode hors Latin-1 (puces, tirets longs, apostrophes courbes) pour Helvetica PDF."""
    replacements = {
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u2022": "-",
        "\u00a0": " ",
        "\u202f": " ",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2192": "->",
        "\u0153": "oe",
        "\u0152": "OE",
    }
    cleaned = text or ""
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


class _FesGuidePDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(20, 62, 105)
        self.cell(0, 8, _to_latin1_safe("FèsGuide — Carnet de visite personnalisé de la médina de Fès"), new_x="LMARGIN", new_y="NEXT", align="C")
        self.set_draw_color(20, 62, 105)
        self.line(10, 19, 200, 19)
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(
            0,
            8,
            _to_latin1_safe(
                f"FèsGuide (C12 : zéro géolocalisation suivie) — Page {self.page_no()}"
            ),
            align="C",
        )


def generate_visit_booklet_pdf(
    output_path: Path,
    *,
    preferences: Dict[str, object],
    itinerary: Optional[Dict[str, object]] = None,
    narratives: Sequence[str] = (),
    sources: Sequence[Dict[str, object]] = (),
    vision_summary: Optional[str] = None,
    guide_contact: Optional[Dict[str, str]] = None,
) -> Path:
    """Génère le fichier PDF du carnet de visite (`F15`) et retourne son chemin."""
    pdf = _FesGuidePDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    generated_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 6, _to_latin1_safe(f"Généré le : {generated_date}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # 1. Préférences du visiteur
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 62, 105)
    pdf.cell(0, 7, _to_latin1_safe("1. Préférences de visite retenues"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)

    lieu = preferences.get("lieu") or "Médina de Fès (général)"
    duree = f"{preferences.get('duree')} minutes" if preferences.get("duree") else "Non précisée"
    mob = preferences.get("mobilite") or "Non précisée"
    interets_list = preferences.get("interets") or []
    interets_txt = ", ".join(str(x) for x in interets_list) if interets_list else "Découverte générale"

    pdf.multi_cell(
        0,
        5.5,
        _to_latin1_safe(
            f"- Lieu de départ / zone : {lieu}\n"
            f"- Durée disponible : {duree}\n"
            f"- Mobilité : {mob}\n"
            f"- Centres d'intérêt : {interets_txt}"
        ),
    )
    pdf.ln(2)

    # 2. Analyse architecturale éventuelle
    if vision_summary:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(20, 62, 105)
        pdf.cell(0, 7, _to_latin1_safe("2. Analyse architecturale (Vision & Grad-CAM)"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(0, 5.5, _to_latin1_safe(vision_summary))
        pdf.ln(2)

    # 3. Étapes, durées et accès de l'itinéraire
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 62, 105)
    pdf.cell(0, 7, _to_latin1_safe("3. Itinéraire détaillé, durées et conditions d'accès"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)

    if itinerary and itinerary.get("steps"):
        pdf.multi_cell(
            0,
            5.5,
            _to_latin1_safe(
                f"Durée totale estimée : {itinerary.get('total_duration_min')} min "
                f"(budget : {itinerary.get('budget_min')} min, marche : {itinerary.get('total_walk_min')} min, "
                f"visites : {itinerary.get('total_visit_min')} min, mobilité : {itinerary.get('mobility')})."
            ),
        )
        pdf.ln(1)
        for step in itinerary["steps"]:  # type: ignore[index]
            walk_info = "Départ" if step["walk_from_previous_min"] == 0 else f"+{step['walk_from_previous_min']} min marche"
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(
                0,
                5.5,
                _to_latin1_safe(
                    f"Étape {step['order']} : {step['place_name']} ({step['zone']}) — {walk_info} | Visite : {step['visit_duration_min']} min"
                ),
            )
            pdf.set_font("Helvetica", "", 9.5)
            pdf.multi_cell(
                0,
                5,
                _to_latin1_safe(
                    f"  Accès / Horaires : {step['access_hours_text']}\n"
                    f"  Contraintes : {step['access_notes']} (PMR : {'Oui' if step['pmr_accessible'] else 'Non / escaliers'})"
                ),
            )
            pdf.ln(1)
    else:
        pdf.multi_cell(
            0,
            5.5,
            _to_latin1_safe("Aucun itinéraire généré dans cette session (précisez votre durée et votre mobilité)."),
        )
    pdf.ln(2)

    # 4. Récits historiques & sources
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 62, 105)
    pdf.cell(0, 7, _to_latin1_safe("4. Récits historiques et sources vérifiées"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 30, 30)

    if narratives:
        for idx, text in enumerate(narratives, start=1):
            cleaned = text.replace("###", "").replace("**", "").strip()
            pdf.multi_cell(0, 5, _to_latin1_safe(f"[Note {idx}]\n{cleaned}"))
            pdf.ln(1.5)
    else:
        pdf.multi_cell(0, 5, _to_latin1_safe("Aucun récit historique demandé durant cette session."))

    if sources:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, _to_latin1_safe("Références bibliographiques utilisées :"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        seen_cites = set()
        for src in sources:
            cite = str(src.get("citation") or src.get("title") or "")
            url = str(src.get("url") or "")
            if cite and cite not in seen_cites:
                seen_cites.add(cite)
                pdf.multi_cell(0, 4.8, _to_latin1_safe(f"- {cite} ({url})"))
        pdf.ln(2)

    # 5. Contact guide culturel (F13)
    if guide_contact:
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_text_color(20, 62, 105)
        pdf.cell(0, 6.5, _to_latin1_safe("5. Contact guide culturel agréé (F13)"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(
            0,
            5,
            _to_latin1_safe(
                f"{guide_contact.get('name', '')}\n"
                f"Adresse : {guide_contact.get('address', '')}\n"
                f"Site officiel : {guide_contact.get('website', '')}\n"
                f"Note : {guide_contact.get('note', '')}"
            ),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    return output_path
