"""Tests unitaires et d'intégration — Tâche 13 : Export PDF F15, Correction Guide F16, Purge C12 et Interface Gradio."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from src.agent.memory import ConversationMemory, GuideValidationStore
from src.app.main import create_gradio_app
from src.app.pdf_generator import generate_visit_booklet_pdf
from src.tools.itinerary_tool import ItineraryTool


def test_f15_pdf_booklet_contains_steps_durations_narratives_access_and_sources(tmp_path: Path) -> None:
    """Vérifie F15 : génère un PDF réel lisible contenant étapes, durées, récits, accès et sources."""
    plan = ItineraryTool().plan(duree_min=180, interets=["medersas"], mobilite="lente").to_dict()
    pdf_path = tmp_path / "carnet_fes.pdf"

    generate_visit_booklet_pdf(
        output_path=pdf_path,
        preferences={"lieu": "Bab Boujloud", "duree": 180, "interets": ["medersas"], "mobilite": "lente"},
        itinerary=plan,
        narratives=[
            "La médersa Bou Inania fut fondée au XIVe siècle par le sultan mérinide Abou Inan [Médersa Bou Inania, 2026-05-21, Histoire]."
        ],
        sources=[
            {
                "citation": "[Médersa Bou Inania, 2026-05-21, Histoire]",
                "url": "https://fr.wikipedia.org/wiki/Medersa_Bou_Inania",
            }
        ],
        vision_summary="Colonne reconnue (confiance 0.96, 0 visage masqué).",
        guide_contact={
            "name": "Association Régionale des Guides de Fès",
            "address": "Place de la Résistance, Fès",
            "website": "https://www.visitmorocco.com/fr/voyage/fes",
            "note": "Contact officiel",
        },
    )

    assert pdf_path.exists() and pdf_path.stat().st_size > 1500
    reader = PdfReader(str(pdf_path))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    assert "Carnet de visite" in full_text
    assert "Bou Inania" in full_text
    assert "confirmer" in full_text.lower()
    assert "2026-05-21" in full_text
    assert "Association" in full_text


def test_f16_guide_validation_store_and_c12_memory_purge(tmp_path: Path) -> None:
    """Vérifie la persistance des corrections guide F16 et la purge complète C12."""
    store = GuideValidationStore(store_path=tmp_path / "corrections.json")
    saved = store.add_correction(
        topic_keyword="Al Quaraouiyine",
        corrected_narrative="Récit validé : fondée en 859 par Fatima al-Fihriya.",
        source_note="Archives patrimoine Fès",
    )
    assert saved.correction_id == "corr_001"
    found = store.find_matching_correction("Parle-moi d'Al Quaraouiyine")
    assert found is not None and "859" in found.corrected_narrative

    mem = ConversationMemory()
    mem.add_turn("user", "Je veux voir les médersas")
    mem.purge()
    assert mem.history == [] and mem.preferences.interets == []


def test_gradio_blocks_app_instantiates_cleanly() -> None:
    """Vérifie que l'interface Web Gradio (Mode Touriste + Mode Guide) se construit sans erreur."""
    demo = create_gradio_app(agent=None)
    assert demo is not None
    assert "FèsGuide" in (demo.title or "")
