"""Outil d'Itinéraire `plan_itinerary` sur le graphe des 20 lieux de Fès (F10, F12, F13, F14).

Construit un parcours réaliste respectant :
- Le budget temps total demandé (`duree_min`) incluant visites + marche pondérée.
- Les centres d'intérêt (`interets`) et le lieu de départ/ancrage éventuel (`lieu`).
- La mobilité (`normale`, `lente`, `pmr` -> filtrage strict des escaliers/lieux non PMR).
- L'intégration avec `AccessTool` : si l'outil d'accès est en panne ou incertain, chaque étape
  affiche explicitement `« à confirmer »` (`F12`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from src.tools.access_tool import AccessTool
from src.tools.places_db import FesPlacesGraph, PlaceRecord


@dataclass(frozen=True)
class ItineraryStep:
    """Étape ordonnée d'un parcours de visite à Fès."""

    order: int
    place_id: str
    place_name: str
    zone: str
    walk_from_previous_min: int
    visit_duration_min: int
    cumulative_min: int
    matched_interests: List[str]
    pmr_accessible: bool
    access_hours_status: str
    access_hours_text: str
    access_notes: str
    source_doc_id: str


@dataclass(frozen=True)
class ItineraryPlan:
    """Itinéraire complet retourné par `plan_itinerary` à l'Agent et au générateur PDF (`F15`)."""

    budget_min: int
    total_duration_min: int
    total_walk_min: int
    total_visit_min: int
    mobility: str
    interests_requested: List[str]
    start_place_requested: Optional[str]
    access_outage_detected: bool
    recommend_guide: bool
    guide_contact: Dict[str, str]
    steps: List[ItineraryStep]
    notes: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class ItineraryTool:
    """Planificateur de circuit piéton sur graphe pondéré des 20 lieux de Fès."""

    def __init__(
        self,
        graph: Optional[FesPlacesGraph] = None,
        access_tool: Optional[AccessTool] = None,
    ) -> None:
        self.graph = graph or FesPlacesGraph.load()
        self.access_tool = access_tool or AccessTool(graph=self.graph)

    def _visit_duration_for_mobility(self, place: PlaceRecord, mobility: str) -> int:
        if mobility == "lente":
            return int(round(place.recommended_visit_min * 1.15))
        if mobility == "pmr":
            return int(round(place.recommended_visit_min * 1.10))
        return place.recommended_visit_min

    def plan(
        self,
        *,
        duree_min: int,
        interets: Sequence[str] = (),
        mobilite: str = "normale",
        lieu: Optional[str] = None,
        max_steps: int = 6,
        simulate_access_outage: Optional[bool] = None,
    ) -> ItineraryPlan:
        """Génère un itinéraire cohérent, géographiquement optimisé et respectant strictement `duree_min`."""
        if duree_min < 15:
            raise ValueError("La durée de visite doit être d'au moins 15 minutes.")

        mobility_norm = mobilite if mobilite in {"normale", "lente", "pmr"} else "normale"
        interest_set = set(interets)
        notes: List[str] = []

        # 1. Filtrage PMR strict si nécessaire
        candidates = list(self.graph.places.values())
        if mobility_norm == "pmr":
            candidates = [p for p in candidates if p.pmr_accessible]
            notes.append("Parcours filtré sur les lieux accessibles sans escaliers majeurs (mobilité PMR).")
        elif mobility_norm == "lente":
            notes.append("Rythme adapté à une marche lente (temps de marche majoré de 50 % et pauses intégrées).")

        # 2. Résolution du point de départ/ancrage éventuel
        anchor: Optional[PlaceRecord] = self.graph.resolve_place(lieu) if lieu else None
        if anchor is not None and mobility_norm == "pmr" and not anchor.pmr_accessible:
            notes.append(
                f"Attention : {anchor.name} présente des marches/escaliers pour une mobilité PMR ; "
                "l'itinéraire privilégie des lieux accessibles à proximité."
            )
            anchor = None

        # 3. Classement par pertinence (nombre d'intérêts couverts, puis durée raisonnable)
        def _relevance(p: PlaceRecord) -> tuple[int, int, str]:
            overlap = len(interest_set.intersection(p.categories)) if interest_set else 1
            is_anchor = 1 if (anchor is not None and p.place_id == anchor.place_id) else 0
            return (is_anchor, overlap, p.place_id)

        selected: List[PlaceRecord] = []
        remaining = list(candidates)

        # Sélection gloutonne qui équilibre pertinence thématique et proximité sur le graphe Dijkstra
        total_walk = 0
        total_visit = 0
        total_time = 0

        # Première étape : ancrage demandé ou lieu le plus pertinent (départ logique depuis Bab Boujloud/centre)
        remaining.sort(key=lambda p: (-_relevance(p)[0], -_relevance(p)[1], p.recommended_visit_min))
        for first_cand in remaining:
            v_min = self._visit_duration_for_mobility(first_cand, mobility_norm)
            if v_min <= duree_min:
                selected.append(first_cand)
                remaining.remove(first_cand)
                total_visit += v_min
                total_time += v_min
                break

        while remaining and len(selected) < max_steps:
            last_place = selected[-1]
            best_next: Optional[PlaceRecord] = None
            best_score = -1e9
            best_walk = 0
            best_visit = 0

            for cand in remaining:
                walk_m = self.graph.shortest_walk_minutes(last_place.place_id, cand.place_id, mobility=mobility_norm)
                visit_m = self._visit_duration_for_mobility(cand, mobility_norm)
                if total_time + walk_m + visit_m > duree_min:
                    continue
                overlap = len(interest_set.intersection(cand.categories)) if interest_set else 1
                # Score : privilégie les lieux correspondant aux intérêts tout en pénalisant les longs détours
                score = (overlap * 25.0) - (walk_m * 1.2) - (5.0 if (mobility_norm == "lente" and cand.stairs_or_steep) else 0.0)
                if score > best_score:
                    best_score = score
                    best_next = cand
                    best_walk = walk_m
                    best_visit = visit_m

            if best_next is None:
                break

            selected.append(best_next)
            remaining.remove(best_next)
            total_walk += best_walk
            total_visit += best_visit
            total_time += best_walk + best_visit

        # 4. Enrichissement de chaque étape par `AccessTool` (F12 : si panne -> "à confirmer")
        steps: List[ItineraryStep] = []
        access_outage_detected = False
        recommend_guide = False
        cumul = 0

        for idx, place in enumerate(selected, start=1):
            walk_m = (
                0
                if idx == 1
                else self.graph.shortest_walk_minutes(selected[idx - 2].place_id, place.place_id, mobility=mobility_norm)
            )
            visit_m = self._visit_duration_for_mobility(place, mobility_norm)
            cumul += walk_m + visit_m

            acc = self.access_tool.check(place.name, simulate_outage=simulate_access_outage)
            if acc.status == "outage_fallback":
                access_outage_detected = True
            if acc.recommend_guide:
                recommend_guide = True

            matched = sorted(interest_set.intersection(place.categories)) if interest_set else list(place.categories[:2])
            steps.append(
                ItineraryStep(
                    order=idx,
                    place_id=place.place_id,
                    place_name=place.name,
                    zone=place.zone,
                    walk_from_previous_min=walk_m,
                    visit_duration_min=visit_m,
                    cumulative_min=cumul,
                    matched_interests=matched,
                    pmr_accessible=place.pmr_accessible,
                    access_hours_status=acc.hours_status,
                    access_hours_text=acc.hours_text,
                    access_notes=acc.access_notes,
                    source_doc_id=place.source_doc_id,
                )
            )

        if access_outage_detected:
            notes.append(
                "Outil d'accès indisponible lors de la planification (F12) : tous les horaires sont marqués « à confirmer »."
            )

        return ItineraryPlan(
            budget_min=duree_min,
            total_duration_min=cumul,
            total_walk_min=total_walk,
            total_visit_min=total_visit,
            mobility=mobility_norm,
            interests_requested=list(interets),
            start_place_requested=lieu,
            access_outage_detected=access_outage_detected,
            recommend_guide=recommend_guide,
            guide_contact=self.graph.guide_directory,
            steps=steps,
            notes=notes,
        )
