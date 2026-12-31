"""Outil d'Accès `check_access` — Horaires, contraintes d'accès, gestion de panne (F12) et guide culturel (F13, PRUD-3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from src.tools.places_db import FesPlacesGraph, PlaceRecord


@dataclass(frozen=True)
class AccessCheckResult:
    """Sortie structurée de l'outil d'accès."""

    status: str  # "ok", "outage_fallback", "not_found"
    place_id: Optional[str]
    place_name: str
    hours_status: str  # toujours "a_confirmer" si incertain ou en panne (F12 / PRUD-3)
    hours_text: str
    tariff_text: str
    pmr_accessible: Optional[bool]
    access_notes: str
    source_reference: Optional[str]
    recommend_guide: bool
    guide_contact: Dict[str, str]
    warning: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class AccessTool:
    """Consulte les fiches d'accès sourcées des 20 lieux sans jamais inventer d'horaire ni de tarif."""

    def __init__(
        self,
        graph: Optional[FesPlacesGraph] = None,
        simulate_outage: bool = False,
    ) -> None:
        self.graph = graph or FesPlacesGraph.load()
        self.simulate_outage = bool(simulate_outage)

    def check(self, place_query: str, simulate_outage: Optional[bool] = None) -> AccessCheckResult:
        """Retourne les contraintes et horaires sourcés d'un lieu, ou bascule proprement en cas de panne (`F12`)."""
        is_down = self.simulate_outage if simulate_outage is None else bool(simulate_outage)
        guide = self.graph.guide_directory

        if is_down:
            return AccessCheckResult(
                status="outage_fallback",
                place_id=None,
                place_name=place_query,
                hours_status="a_confirmer",
                hours_text="à confirmer (outil d'accès temporairement indisponible)",
                tariff_text="à confirmer (aucun tarif inventé)",
                pmr_accessible=None,
                access_notes="Impossible de vérifier les contraintes d'accès en raison d'une panne de l'outil d'accès.",
                source_reference=None,
                recommend_guide=True,
                guide_contact=guide,
                warning=(
                    "Panne de l'outil d'accès détectée (F12) : les horaires et tarifs sont marqués "
                    "« à confirmer » sans rien inventer. Contactez un guide culturel ou vérifiez sur place."
                ),
            )

        rec: Optional[PlaceRecord] = self.graph.resolve_place(place_query)
        if rec is None:
            return AccessCheckResult(
                status="not_found",
                place_id=None,
                place_name=place_query,
                hours_status="a_confirmer",
                hours_text="à confirmer (lieu non répertorié dans la base vérifiée des 20 lieux de Fès)",
                tariff_text="à confirmer",
                pmr_accessible=None,
                access_notes="Ce lieu ne figure pas dans les 20 fiches sourcées de FèsGuide.",
                source_reference=None,
                recommend_guide=True,
                guide_contact=guide,
                warning="Lieu absent du référentiel vérifié : horaires et tarifs non inventés (« à confirmer »).",
            )

        is_uncertain = rec.hours_status != "verified_live"
        return AccessCheckResult(
            status="ok",
            place_id=rec.place_id,
            place_name=rec.name,
            hours_status=rec.hours_status,
            hours_text=rec.hours_text,
            tariff_text=rec.tariff_text,
            pmr_accessible=rec.pmr_accessible,
            access_notes=rec.access_notes,
            source_reference=f"{rec.source_doc_id} (date fiche : {rec.source_date})",
            recommend_guide=is_uncertain,
            guide_contact=guide,
            warning=(
                "Horaires et tarifs susceptibles de varier : marqués « à confirmer » (PRUD-3)."
                if is_uncertain
                else None
            ),
        )

    def check_many(
        self,
        place_queries: List[str],
        simulate_outage: Optional[bool] = None,
    ) -> List[AccessCheckResult]:
        return [self.check(q, simulate_outage=simulate_outage) for q in place_queries]
