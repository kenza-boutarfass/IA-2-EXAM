"""Base structurée et graphe piéton pondéré des 20 lieux emblématiques de Fès (C12, F10, F12, F13).

Respecte la contrainte C12 : aucune position GPS de l'utilisateur n'est collectée ;
les trajets reposent exclusivement sur un graphe statique de temps de marche entre monuments.
"""

from __future__ import annotations

import heapq
import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.core.config import PROJECT_ROOT

DEFAULT_PLACES_JSON = PROJECT_ROOT / "data" / "places" / "fes_20_places.json"

MOBILITY_WALK_MULTIPLIER: Dict[str, float] = {
    "normale": 1.0,
    "lente": 1.5,
    "pmr": 1.6,
}


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower().strip()


@dataclass(frozen=True)
class PlaceRecord:
    """Fiche sourcée d'un monument/lieu de Fès."""

    place_id: str
    name: str
    aliases: List[str]
    zone: str
    categories: List[str]
    recommended_visit_min: int
    pmr_accessible: bool
    stairs_or_steep: bool
    hours_status: str
    hours_text: str
    tariff_text: str
    access_notes: str
    source_doc_id: str
    source_date: str


class FesPlacesGraph:
    """Référentiel des 20 lieux de Fès et plus courts chemins piétons (Dijkstra)."""

    def __init__(
        self,
        places: Dict[str, PlaceRecord],
        adjacency: Dict[str, List[Tuple[str, int]]],
        guide_directory: Dict[str, str],
    ) -> None:
        self.places = places
        self.adjacency = adjacency
        self.guide_directory = guide_directory

    @classmethod
    def load(cls, json_path: Path = DEFAULT_PLACES_JSON) -> "FesPlacesGraph":
        if not json_path.exists():
            raise FileNotFoundError(f"Base des 20 lieux introuvable : {json_path}")
        raw = json.loads(json_path.read_text(encoding="utf-8"))

        places: Dict[str, PlaceRecord] = {}
        for item in raw["places"]:
            rec = PlaceRecord(**item)
            places[rec.place_id] = rec

        adj: Dict[str, List[Tuple[str, int]]] = {pid: [] for pid in places}
        for u, v, minutes in raw["edges"]:
            if u in adj and v in adj:
                adj[u].append((v, int(minutes)))
                adj[v].append((u, int(minutes)))

        guide_dir = dict(raw["metadata"]["official_guide_directory"])
        return cls(places=places, adjacency=adj, guide_directory=guide_dir)

    def resolve_place(self, query: str) -> Optional[PlaceRecord]:
        """Retrouve un lieu parmi les 20 à partir d'un nom exact, alias ou correspondance partielle."""
        q = _fold(query)
        if not q:
            return None

        # 1. Correspondance exacte sur id, nom ou alias
        for rec in self.places.values():
            if q == _fold(rec.place_id) or q == _fold(rec.name):
                return rec
            if any(q == _fold(alias) for alias in rec.aliases):
                return rec

        # 2. Inclusion de chaîne sur nom ou alias
        for rec in self.places.values():
            candidates = [_fold(rec.name)] + [_fold(a) for a in rec.aliases]
            if any(q in cand or cand in q for cand in candidates if len(cand) >= 4):
                return rec

        return None

    def shortest_walk_minutes(
        self,
        start_id: str,
        end_id: str,
        mobility: str = "normale",
    ) -> int:
        """Calcule par Dijkstra le temps de marche (en minutes) adapté à la mobilité."""
        if start_id == end_id:
            return 0
        if start_id not in self.adjacency or end_id not in self.adjacency:
            raise KeyError(f"Lieu inconnu dans le graphe : {start_id!r} ou {end_id!r}")

        dist: Dict[str, float] = {start_id: 0.0}
        heap: List[Tuple[float, str]] = [(0.0, start_id)]

        while heap:
            cur_d, u = heapq.heappop(heap)
            if u == end_id:
                mult = MOBILITY_WALK_MULTIPLIER.get(mobility, 1.0)
                return int(math.ceil(cur_d * mult))
            if cur_d > dist.get(u, float("inf")):
                continue
            for v, weight in self.adjacency[u]:
                nd = cur_d + weight
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))

        raise ValueError(f"Aucun chemin piéton entre {start_id} et {end_id} dans le graphe.")
