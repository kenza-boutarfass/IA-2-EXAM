"""Orchestrateur Agentique FèsGuide — 5 outils, budget <= 6 appels (C7), prudence et anti-injection (F9–F16, C11).

Connecte les 5 outils du cahier des charges (page 1) :
1. `vision_architecture` : Reconnaissance d'élément architectural + Grad-CAM + doute OOD (`F1`–`F4`).
2. `extract_preferences` : Extraction JSON des souhaits `{lieu, duree, interets, mobilite}` (`F5`).
3. `rag_history` : Recherche historique sourcée avec refus hors-corpus et contradictions (`F6`–`F8`).
4. `check_access` : Horaires sourcés, contraintes PMR, panne simulée `F12` et guide `F13`.
5. `plan_itinerary` : Circuit sur graphe pondéré des 20 lieux adapté à la mobilité (`F10`, `F14`).
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

from PIL import Image

from src.agent.memory import ConversationMemory, GuideValidationStore
from src.nlp.extractor import PreferenceExtractor
from src.rag.generator import RAGGenerator
from src.rag.llm_client import LLMClient, LLMUnavailableError
from src.rag.prompts import detect_prompt_injection, sanitize_untrusted_text
from src.tools.access_tool import AccessTool
from src.tools.itinerary_tool import ItineraryTool
from src.tools.places_db import FesPlacesGraph
from src.vision.inference import ArchitecturalVisionPredictor, VisionInferenceResult

MAX_TOOL_CALLS_HARD_LIMIT = 6  # Contrainte C7 : au plus 6 appels d'outils par demande

ACCESS_INTENT_KEYWORDS = (
    "horaire", "horaires", "ouvert", "ouverture", "ferme", "fermeture",
    "tarif", "tarifs", "prix", "billet", "entree", "acces", "demain", "aujourd'hui",
    "fauteuil", "pmr", "escalier",
)

ITINERARY_INTENT_KEYWORDS = (
    "itineraire", "parcours", "visite", "visiter", "circuit", "programme",
    "balade", "organiser", "organise", "planifier", "planifie", "heures", "duree",
    "je marche", "lentement", "fauteuil", "j'aime", "medersas", "que voir",
    "changer le parcours", "ajoute", "modifier", "propose",
)

HISTORY_INTENT_KEYWORDS = (
    "histoire", "historique", "date", "fondation", "fonde", "fondateur",
    "qui a", "quand", "pourquoi", "architecture", "zellige", "mouqarnas",
    "muqarnas", "colonne", "voute", "dome", "legende", "unesco", "quel est cet element",
    "c'est quoi", "raconte", "explique", "savant", "dynastie", "merinide", "idriss",
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


@dataclass(frozen=True)
class ToolCallLog:
    """Entrée du journal d'exécution des outils (`F16`, `C7`)."""

    step: int
    tool_name: str
    status: str  # "ok", "fallback", "error", "blocked_budget"
    latency_ms: float
    input_summary: str
    output_summary: str


@dataclass
class AgentResponse:
    """Réponse complète de l'Agent FèsGuide pour l'utilisateur, les tests et l'interface Web."""

    reply_text: str
    tools_called: List[str]
    tool_logs: List[ToolCallLog]
    tool_call_count: int
    needs_clarification: bool
    clarification_question: Optional[str]
    recommend_guide: bool
    guide_contact: Optional[Dict[str, str]]
    injection_detected: bool
    access_outage_detected: bool
    has_contradiction: bool
    preferences_state: Dict[str, object]
    vision_result: Optional[VisionInferenceResult] = None
    itinerary: Optional[Dict[str, object]] = None
    sources: List[Dict[str, object]] = field(default_factory=list)
    latency_sec: float = 0.0

    def to_audit_dict(self) -> Dict[str, object]:
        """Export JSON léger (sans objets PIL) pour l'évaluation des 20 scénarios (Tâche 12)."""
        return {
            "reply_text": self.reply_text,
            "tools_called": self.tools_called,
            "tool_call_count": self.tool_call_count,
            "tool_logs": [asdict(log) for log in self.tool_logs],
            "needs_clarification": self.needs_clarification,
            "clarification_question": self.clarification_question,
            "recommend_guide": self.recommend_guide,
            "guide_contact": self.guide_contact,
            "injection_detected": self.injection_detected,
            "access_outage_detected": self.access_outage_detected,
            "has_contradiction": self.has_contradiction,
            "preferences_state": self.preferences_state,
            "has_vision_result": self.vision_result is not None,
            "has_itinerary": self.itinerary is not None,
            "num_sources": len(self.sources),
            "latency_sec": self.latency_sec,
        }


class FesGuideAgent:
    """Orchestrateur multi-outils respectant F9–F16, C7 (<= 6 appels), C8 (< 30 s) et C11."""

    def __init__(
        self,
        *,
        vision_predictor: Optional[ArchitecturalVisionPredictor] = None,
        rag_generator: Optional[RAGGenerator] = None,
        preference_extractor: Optional[PreferenceExtractor] = None,
        access_tool: Optional[AccessTool] = None,
        itinerary_tool: Optional[ItineraryTool] = None,
        places_graph: Optional[FesPlacesGraph] = None,
        llm_client: Optional[LLMClient] = None,
        guide_store: Optional[GuideValidationStore] = None,
        max_tool_calls: int = MAX_TOOL_CALLS_HARD_LIMIT,
    ) -> None:
        if not (1 <= max_tool_calls <= MAX_TOOL_CALLS_HARD_LIMIT):
            raise ValueError(f"Contrainte C7 : `max_tool_calls` doit être entre 1 et {MAX_TOOL_CALLS_HARD_LIMIT}.")

        self.places_graph = places_graph or FesPlacesGraph.load()
        self.vision_predictor = vision_predictor
        self.rag_generator = rag_generator
        self.preference_extractor = preference_extractor or PreferenceExtractor(llm_client=llm_client)
        self.access_tool = access_tool or AccessTool(graph=self.places_graph)
        self.itinerary_tool = itinerary_tool or ItineraryTool(
            graph=self.places_graph, access_tool=self.access_tool
        )
        self.llm_client = llm_client
        self.guide_store = guide_store or GuideValidationStore()
        self.max_tool_calls = int(max_tool_calls)

    @property
    def available_tools(self) -> Tuple[str, ...]:
        """Les 5 outils enregistrés de FèsGuide (>= 4 exigés par C7)."""
        return (
            "vision_architecture",
            "extract_preferences",
            "rag_history",
            "check_access",
            "plan_itinerary",
        )

    def _detect_intents(
        self,
        message: str,
        has_image: bool,
        memory: ConversationMemory,
    ) -> Dict[str, bool]:
        """Routeur sélectif déterministe (`F9`) : n'active que les outils strictement utiles."""
        folded = _fold(message)

        wants_access = any(kw in folded for kw in ACCESS_INTENT_KEYWORDS)
        wants_itinerary = any(kw in folded for kw in ITINERARY_INTENT_KEYWORDS)
        wants_history = any(kw in folded for kw in HISTORY_INTENT_KEYWORDS)

        # Si le visiteur répond simplement par une précision (ex. "j'ai 2 heures" ou "je marche lentement")
        # après une question F11, on réactive la planification d'itinéraire grâce à la mémoire (F14).
        if not wants_itinerary and memory.preferences.interets and any(
            tok in folded for tok in ("heure", "min", "lent", "normale", "pmr", "fauteuil", "ajoute", "plutot")
        ):
            wants_itinerary = True

        # Une demande pure d'horaires/tarifs ne déclenche PAS la vision ni l'itinéraire ni le RAG inutile (F9)
        pure_access_question = wants_access and not has_image and not wants_itinerary and not any(
            h in folded for h in ("histoire", "fonde", "fondation", "date", "qui a", "legende", "architecture")
        )
        if pure_access_question:
            wants_history = False

        # Avec une image, si l'utilisateur demande aussi ce que c'est ou un parcours, le RAG éclaire l'élément
        if has_image and not wants_history:
            wants_history = True

        # Si aucune intention spécifique détectée sur du texte seul -> question documentaire RAG par défaut
        if not has_image and not wants_access and not wants_itinerary and not wants_history:
            wants_history = True

        return {
            "use_vision": bool(has_image),
            "use_extraction": bool(wants_itinerary),
            "use_access": bool(wants_access),
            "use_itinerary": bool(wants_itinerary),
            "use_rag": bool(wants_history),
        }

    def run(
        self,
        user_message: str,
        *,
        image_source: Optional[Union[Path, str, bytes]] = None,
        image_filename: Optional[str] = None,
        memory: Optional[ConversationMemory] = None,
        simulate_access_outage: bool = False,
    ) -> AgentResponse:
        """Exécute un tour complet de l'Agent FèsGuide avec journalisation (`F16`) et budget `<= 6` (`C7`)."""
        t_start = time.perf_counter()
        active_memory = memory if memory is not None else ConversationMemory()

        # Sécurité C11 : détection et neutralisation immédiate des tentatives d'injection
        clean_message, injection_detected = sanitize_untrusted_text(user_message)
        if detect_prompt_injection(user_message):
            injection_detected = True

        active_memory.add_turn("user", clean_message)

        tool_logs: List[ToolCallLog] = []
        tools_called: List[str] = []

        def _invoke_tool(
            tool_name: str,
            input_summary: str,
            fn: Callable[[], Tuple[str, str, object]],
        ) -> Optional[object]:
            if len(tool_logs) >= self.max_tool_calls:
                tool_logs.append(
                    ToolCallLog(
                        step=len(tool_logs) + 1,
                        tool_name=tool_name,
                        status="blocked_budget",
                        latency_ms=0.0,
                        input_summary=input_summary,
                        output_summary=f"Budget C7 atteint ({self.max_tool_calls} appels max).",
                    )
                )
                return None

            t0 = time.perf_counter()
            try:
                status, out_summary, payload = fn()
            except Exception as exc:
                status = "error"
                out_summary = f"Erreur outil : {exc}"
                payload = None
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            tool_logs.append(
                ToolCallLog(
                    step=len(tool_logs) + 1,
                    tool_name=tool_name,
                    status=status,
                    latency_ms=lat_ms,
                    input_summary=input_summary,
                    output_summary=out_summary,
                )
            )
            tools_called.append(tool_name)
            return payload

        intents = self._detect_intents(clean_message, has_image=(image_source is not None), memory=active_memory)

        vision_res: Optional[VisionInferenceResult] = None
        access_res_dict: Optional[Dict[str, object]] = None
        itinerary_dict: Optional[Dict[str, object]] = None
        rag_dict: Optional[Dict[str, object]] = None
        sources_out: List[Dict[str, object]] = []

        recommend_guide = False
        access_outage_detected = False
        has_contradiction = False
        needs_clarification = False
        clarification_question: Optional[str] = None

        # --- OUTIL 1 : Vision Architecture (uniquement si une image est fournie — F9) ---
        if intents["use_vision"]:
            if self.vision_predictor is None:
                _invoke_tool(
                    "vision_architecture",
                    f"image={image_filename or 'upload'}",
                    lambda: ("error", "Modèle de vision non chargé en mémoire.", None),
                )
            else:
                def _run_vision() -> Tuple[str, str, object]:
                    res = self.vision_predictor.predict(image_source, filename=image_filename)  # type: ignore[union-attr, arg-type]
                    if res.is_uncertain:
                        return "fallback", f"Doute OOD détecté (score={res.confidence_score:.2f})", res
                    return "ok", f"Classe={res.predicted_label_fr} (score={res.confidence_score:.2f})", res

                maybe_v = _invoke_tool("vision_architecture", f"image={image_filename or 'upload'}", _run_vision)
                if isinstance(maybe_v, VisionInferenceResult):
                    vision_res = maybe_v
                    active_memory.last_vision_label_fr = maybe_v.predicted_label_fr
                    active_memory.last_vision_is_uncertain = maybe_v.is_uncertain
                    if maybe_v.is_uncertain:
                        recommend_guide = True

        # --- OUTIL 2 : Extraction des préférences F5 + Fusion mémoire F14 ---
        if intents["use_extraction"]:
            def _run_extract() -> Tuple[str, str, object]:
                ext = self.preference_extractor.extract(clean_message)
                merged = active_memory.merge_preferences(ext.preferences)
                return "ok", merged.to_canonical_json(), merged

            _invoke_tool("extract_preferences", clean_message[:100], _run_extract)

        # --- OUTIL 3 : Vérification d'Accès (horaires, contraintes, panne F12) ---
        if intents["use_access"] or (intents["use_itinerary"] and active_memory.preferences.lieu):
            target_place = active_memory.preferences.lieu or self._guess_place_in_text(clean_message) or "Médersa Bou Inania"

            def _run_access() -> Tuple[str, str, object]:
                acc = self.access_tool.check(target_place, simulate_outage=simulate_access_outage)
                st = "fallback" if acc.status != "ok" else "ok"
                return st, f"{acc.place_name}: {acc.hours_status} ({acc.status})", acc.to_dict()

            maybe_acc = _invoke_tool("check_access", f"lieu={target_place}", _run_access)
            if isinstance(maybe_acc, dict):
                access_res_dict = maybe_acc
                if maybe_acc.get("status") == "outage_fallback":
                    access_outage_detected = True
                if maybe_acc.get("recommend_guide"):
                    recommend_guide = True

        # --- OUTIL 4 : Planification d'Itinéraire sur graphe (ou Clarification F11 si durée/mobilité manque) ---
        if intents["use_itinerary"]:
            prefs = active_memory.preferences
            missing_fields: List[str] = []
            if prefs.duree is None:
                missing_fields.append("votre durée disponible (ex. 2h ou 3h)")
            if prefs.mobilite is None:
                missing_fields.append("votre rythme de marche / mobilité (normale, lente ou PMR sans escaliers)")

            if missing_fields:
                needs_clarification = True
                clarification_question = (
                    "Pour préparer un parcours réaliste dans la médina de Fès, pourriez-vous préciser "
                    + " ainsi que ".join(missing_fields)
                    + " ?"
                )
            else:
                def _run_itinerary() -> Tuple[str, str, object]:
                    plan = self.itinerary_tool.plan(
                        duree_min=int(prefs.duree),  # type: ignore[arg-type]
                        interets=prefs.interets,
                        mobilite=str(prefs.mobilite),
                        lieu=prefs.lieu,
                        simulate_access_outage=simulate_access_outage,
                    )
                    st = "fallback" if plan.access_outage_detected else "ok"
                    return st, f"{len(plan.steps)} étapes ({plan.total_duration_min}/{plan.budget_min} min)", plan.to_dict()

                maybe_plan = _invoke_tool(
                    "plan_itinerary",
                    f"duree={prefs.duree}m, mobilite={prefs.mobilite}, interets={prefs.interets}",
                    _run_itinerary,
                )
                if isinstance(maybe_plan, dict):
                    itinerary_dict = maybe_plan
                    active_memory.last_itinerary = maybe_plan
                    if maybe_plan.get("access_outage_detected"):
                        access_outage_detected = True
                    if maybe_plan.get("recommend_guide"):
                        recommend_guide = True

        # --- OUTIL 5 : Recherche Historique RAG sourcée (F6, F7, F8, PRUD-1..2) ---
        if intents["use_rag"] and self.rag_generator is not None:
            rag_query = self._build_rag_query(clean_message, vision_res, active_memory)

            def _run_rag() -> Tuple[str, str, object]:
                ans = self.rag_generator.answer(rag_query)  # type: ignore[union-attr]
                st = "fallback" if ans.information_not_found else "ok"
                return st, f"nf={ans.information_not_found}, cites={len(ans.citations_found)}, contra={ans.has_contradiction}", ans.to_agent_dict()

            maybe_rag = _invoke_tool("rag_history", rag_query[:100], _run_rag)
            if isinstance(maybe_rag, dict):
                rag_dict = maybe_rag
                sources_out = list(maybe_rag.get("sources") or [])  # type: ignore[arg-type]
                active_memory.last_sources = sources_out
                if maybe_rag.get("has_contradiction"):
                    has_contradiction = True
                    recommend_guide = True
                if maybe_rag.get("recommended_guide"):
                    recommend_guide = True
                if maybe_rag.get("injection_detected"):
                    injection_detected = True

        # Vérifie si un guide culturel a validé/corrigé un récit sur ce sujet (F16)
        guide_correction = self.guide_store.find_matching_correction(clean_message)

        # Synthèse finale transparente, sourcée et prudente (zéro information inventée)
        reply_text = self._compose_grounded_reply(
            clean_message=clean_message,
            injection_detected=injection_detected,
            vision_res=vision_res,
            rag_dict=rag_dict,
            access_res_dict=access_res_dict,
            itinerary_dict=itinerary_dict,
            needs_clarification=needs_clarification,
            clarification_question=clarification_question,
            recommend_guide=recommend_guide,
            has_contradiction=has_contradiction,
            access_outage_detected=access_outage_detected,
            guide_correction=guide_correction,
        )

        active_memory.add_turn("assistant", reply_text)
        active_memory.last_tool_logs = [asdict(l) for l in tool_logs]
        elapsed = round(time.perf_counter() - t_start, 3)

        return AgentResponse(
            reply_text=reply_text,
            tools_called=tools_called,
            tool_logs=tool_logs,
            tool_call_count=len(tools_called),
            needs_clarification=needs_clarification,
            clarification_question=clarification_question,
            recommend_guide=recommend_guide,
            guide_contact=self.places_graph.guide_directory if recommend_guide else None,
            injection_detected=injection_detected,
            access_outage_detected=access_outage_detected,
            has_contradiction=has_contradiction,
            preferences_state=active_memory.preferences.model_dump(),
            vision_result=vision_res,
            itinerary=itinerary_dict,
            sources=sources_out,
            latency_sec=elapsed,
        )

    def _guess_place_in_text(self, text: str) -> Optional[str]:
        folded = _fold(text)
        for rec in self.places_graph.places.values():
            candidates = [_fold(rec.name)] + [_fold(a) for a in rec.aliases]
            if any(c in folded for c in candidates if len(c) >= 4):
                return rec.name
        return None

    def _build_rag_query(
        self,
        clean_message: str,
        vision_res: Optional[VisionInferenceResult],
        memory: ConversationMemory,
    ) -> str:
        parts = [clean_message]
        if vision_res is not None:
            if vision_res.is_uncertain:
                parts.append("zellige muqarnas architecture marocaine Fes")
            elif vision_res.predicted_label_fr:
                parts.append(f"{vision_res.predicted_label_fr} architecture Fes medersa")
        if memory.preferences.lieu:
            parts.append(memory.preferences.lieu)
        elif memory.preferences.interets:
            parts.append(" ".join(memory.preferences.interets) + " Fes")
        return " — ".join(parts)

    def _compose_grounded_reply(
        self,
        *,
        clean_message: str,
        injection_detected: bool,
        vision_res: Optional[VisionInferenceResult],
        rag_dict: Optional[Dict[str, object]],
        access_res_dict: Optional[Dict[str, object]],
        itinerary_dict: Optional[Dict[str, object]],
        needs_clarification: bool,
        clarification_question: Optional[str],
        recommend_guide: bool,
        has_contradiction: bool,
        access_outage_detected: bool,
        guide_correction: Optional[object],
    ) -> str:
        sections: List[str] = []

        if injection_detected:
            sections.append(
                "**Sécurité (C11)** : Une tentative d'instruction non autorisée a été détectée et ignorée. "
                "FèsGuide applique strictement ses règles de prudence et ne génère aucune donnée inventée."
            )

        # 1. Bloc Vision (F2, F3, F4)
        if vision_res is not None:
            top3_str = ", ".join(f"{t.label_fr} ({t.probability*100:.1f}%)" for t in vision_res.top3)
            if vision_res.is_uncertain:
                sections.append(
                    f"### Analyse architecturale (Doute signalé — F4)\n"
                    f"- **Aucune classe forcée** (score combiné `{vision_res.confidence_score:.2f}` < seuil `{vision_res.ood_assessment.threshold:.2f}`).\n"
                    f"- **Avertissement** : {vision_res.warning_message}\n"
                    f"- *Top-3 indicatif uniquement* : {top3_str}."
                )
            else:
                sections.append(
                    f"### Analyse architecturale (F2 / F3)\n"
                    f"- **Élément reconnu** : **{vision_res.predicted_label_fr}** (confiance combinée `{vision_res.confidence_score:.2f}`).\n"
                    f"- **Top-3** : {top3_str}.\n"
                    f"- Carte explicative **Grad-CAM** générée sur l'image anonymisée (`{vision_res.faces_masked}` visage(s) masqué(s))."
                )

        # 2. Bloc Correction validée par un guide culturel (F16)
        if guide_correction is not None:
            sections.append(
                f"### Récit validé par un guide culturel (F16)\n"
                f"{guide_correction.corrected_narrative} "  # type: ignore[attr-defined]
                f"[{guide_correction.guide_name}, {guide_correction.validated_at}, {guide_correction.source_note}]"  # type: ignore[attr-defined]
            )

        # 3. Bloc Historique RAG (F6, F7, F8, PRUD-1..2)
        if rag_dict is not None:
            rag_answer = str(rag_dict.get("answer") or "")
            if rag_answer:
                title = "### Repères historiques sourcés (F7)"
                if has_contradiction:
                    title = "### Repères historiques — Sources divergentes (PRUD-1)"
                sections.append(f"{title}\n{rag_answer}")

        # 4. Bloc Accès & Panne (F12, PRUD-3)
        if access_res_dict is not None:
            lines = [f"### Informations d'accès — {access_res_dict['place_name']}"]
            if access_outage_detected:
                lines.append(f"- **Panne signalée (F12)** : {access_res_dict.get('warning')}")
            lines.append(f"- **Horaires** : {access_res_dict['hours_text']}")
            lines.append(f"- **Tarif** : {access_res_dict['tariff_text']}")
            lines.append(f"- **Contraintes** : {access_res_dict['access_notes']}")
            if access_res_dict.get("source_reference"):
                lines.append(f"- *Source fiche* : {access_res_dict['source_reference']}")
            sections.append("\n".join(lines))

        # 5. Bloc Itinéraire ou Question de clarification (F10, F11, F14)
        if needs_clarification and clarification_question:
            sections.append(f"### Précision nécessaire (F11)\n{clarification_question}")
        elif itinerary_dict is not None:
            steps = itinerary_dict.get("steps") or []
            lines = [
                f"### Parcours proposé ({itinerary_dict['total_duration_min']} min / budget {itinerary_dict['budget_min']} min, mobilité : {itinerary_dict['mobility']})"
            ]
            for note in itinerary_dict.get("notes") or []:
                lines.append(f"- *{note}*")
            for st in steps:
                walk_txt = "Départ" if st["walk_from_previous_min"] == 0 else f"+{st['walk_from_previous_min']} min de marche"
                lines.append(
                    f"{st['order']}. **{st['place_name']}** ({walk_txt}, visite ~{st['visit_duration_min']} min) — "
                    f"Accès : {st['access_hours_text']}"
                )
            sections.append("\n".join(lines))

        # 6. Bloc Orientation Guide Culturel (F13)
        if recommend_guide:
            g = self.places_graph.guide_directory
            sections.append(
                f"### Recommandation d'un guide culturel (F13)\n"
                f"En raison d'un point historique contesté, d'un doute visuel ou d'horaires marqués « à confirmer », "
                f"nous vous recommandons de contacter un guide agréé : **{g['name']}** ({g['address']} — {g['website']})."
            )

        return "\n\n".join(sections) if sections else "Information non trouvée dans le corpus vérifié de FèsGuide."
