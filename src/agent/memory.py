"""Mémoire conversationnelle (F14), purge vie privée (C12) et store de validation guide culturel (F16)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from src.core.config import PROJECT_ROOT
from src.nlp.schema import VisitPreferences

DEFAULT_GUIDE_CORRECTIONS_PATH = PROJECT_ROOT / "data" / "corpus" / "guide_corrections.json"


@dataclass
class ConversationTurn:
    """Tour de dialogue enregistré dans la session courante."""

    role: str  # "user" ou "assistant"
    content: str
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


class ConversationMemory:
    """Conserve les préférences de visite et le contexte sans les perdre entre deux tours (`F14`, `C12`)."""

    def __init__(self) -> None:
        self.preferences: VisitPreferences = VisitPreferences()
        self.history: List[ConversationTurn] = []
        self.last_vision_label_fr: Optional[str] = None
        self.last_vision_is_uncertain: bool = False
        self.last_itinerary: Optional[Dict[str, object]] = None
        self.last_sources: List[Dict[str, object]] = []
        self.last_tool_logs: List[Dict[str, object]] = []

    def merge_preferences(self, incoming: VisitPreferences) -> VisitPreferences:
        """Fusionne les nouvelles préférences sans écraser les champs déjà connus (`F14`)."""
        merged_lieu = incoming.lieu if incoming.lieu is not None else self.preferences.lieu
        merged_duree = incoming.duree if incoming.duree is not None else self.preferences.duree
        merged_mobilite = incoming.mobilite if incoming.mobilite is not None else self.preferences.mobilite
        merged_interets = sorted(set(self.preferences.interets).union(incoming.interets))

        self.preferences = VisitPreferences(
            lieu=merged_lieu,
            duree=merged_duree,
            interets=merged_interets,
            mobilite=merged_mobilite,
        )
        return self.preferences

    def add_turn(self, role: str, content: str) -> None:
        self.history.append(ConversationTurn(role=role, content=content))

    def purge(self) -> None:
        """Supprime intégralement préférences, historique et traces de session (`C12`)."""
        self.preferences = VisitPreferences()
        self.history.clear()
        self.last_vision_label_fr = None
        self.last_vision_is_uncertain = False
        self.last_itinerary = None
        self.last_sources.clear()
        self.last_tool_logs.clear()


@dataclass(frozen=True)
class GuideCorrection:
    """Correction ou validation apportée par un guide culturel sur un récit historique (`F16`)."""

    correction_id: str
    topic_keyword: str
    corrected_narrative: str
    source_note: str
    guide_name: str
    validated_at: str


class GuideValidationStore:
    """Persistance locale des récits validés ou corrigés par le guide culturel (`F16`)."""

    def __init__(self, store_path: Path = DEFAULT_GUIDE_CORRECTIONS_PATH) -> None:
        self.store_path = store_path

    def list_corrections(self) -> List[GuideCorrection]:
        if not self.store_path.exists():
            return []
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        return [GuideCorrection(**item) for item in raw]

    def add_correction(
        self,
        topic_keyword: str,
        corrected_narrative: str,
        source_note: str,
        guide_name: str = "Guide culturel agréé (Fès)",
    ) -> GuideCorrection:
        existing = self.list_corrections()
        new_item = GuideCorrection(
            correction_id=f"corr_{len(existing) + 1:03d}",
            topic_keyword=topic_keyword.strip(),
            corrected_narrative=corrected_narrative.strip(),
            source_note=source_note.strip(),
            guide_name=guide_name.strip(),
            validated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )
        existing.append(new_item)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(
            json.dumps([asdict(c) for c in existing], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return new_item

    def find_matching_correction(self, query_text: str) -> Optional[GuideCorrection]:
        q_low = (query_text or "").lower()
        for item in reversed(self.list_corrections()):
            if item.topic_keyword and item.topic_keyword.lower() in q_low:
                return item
        return None
