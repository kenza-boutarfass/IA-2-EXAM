"""Client LLM local 100 % gratuit via Ollama (Contrainte C1, C8, C11).

Fournit :
- Un protocole `LLMClient` minimal (`generate(system_prompt, user_prompt, temperature, max_tokens)`),
  facilitant l'injection de mocks déterministes dans les tests unitaires (`C10`).
- `OllamaClient` qui interroge l'API HTTP locale d'Ollama (`http://localhost:11434/api/chat`)
  sans clé API et avec timeout maîtrisé pour respecter la contrainte de performance `C8` (< 30 s).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Protocol

import requests


class LLMUnavailableError(RuntimeError):
    """Levée lorsque le serveur LLM local (Ollama) est arrêté ou injoignable."""


@dataclass(frozen=True)
class LLMResponse:
    """Réponse structurée retournée par un moteur LLM local."""

    text: str
    model: str
    latency_sec: float


class LLMClient(Protocol):
    """Interface commune à tout moteur de génération texte utilisé par le RAG et l'Agent."""

    model_name: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        ...


class OllamaClient:
    """Client HTTP synchrone pour Ollama local (gratuit, aucune donnée envoyée dans le cloud)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_seconds: float = 28.0,
        seed: int = 42,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        self.model_name = model_name or os.getenv("OLLAMA_MODEL") or "qwen2.5:3b"
        self.timeout_seconds = float(timeout_seconds)
        self.seed = int(seed)

    def list_local_models(self) -> List[str]:
        """Retourne la liste des modèles déjà téléchargés dans Ollama local."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3.0)
            resp.raise_for_status()
            models = resp.json().get("models") or []
            return [str(m.get("name", "")) for m in models if m.get("name")]
        except requests.RequestException:
            return []

    def is_available(self) -> bool:
        """Vérifie rapidement si le daemon Ollama répond en local."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        """Appelle `/api/chat` sur Ollama avec graine fixe (`C9`) et timeout borné (`C8`)."""
        import time

        payload = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
                "seed": self.seed,
            },
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMUnavailableError(
                f"Serveur Ollama local injoignable sur {self.base_url} (modèle={self.model_name}). "
                "Vérifiez qu'Ollama est installé et lancé (`ollama serve` puis `ollama pull qwen2.5:3b`)."
            ) from exc

        data = resp.json()
        text = ((data.get("message") or {}).get("content") or "").strip()
        elapsed = round(time.perf_counter() - t0, 3)
        return LLMResponse(text=text, model=self.model_name, latency_sec=elapsed)
