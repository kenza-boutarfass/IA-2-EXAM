"""Configuration QLoRA (1–3B) et formatage des prompts d'extraction F5 (Contraintes C2, C5, C9)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from src.nlp.schema import ALLOWED_INTERESTS, VisitDatasetExample

EXTRACTION_SYSTEM_PROMPT: str = (
    "Tu es le module d'extraction structurée de FèsGuide (F5). "
    "À partir d'un message de visiteur de Fès en français, retourne UNIQUEMENT un objet JSON valide "
    "avec exactement ces 4 clés : \"lieu\" (chaîne ou null), \"duree\" (entier en minutes ou null), "
    "\"interets\" (liste parmi : "
    + ", ".join(ALLOWED_INTERESTS)
    + "), \"mobilite\" (\"normale\", \"lente\", \"pmr\" ou null). "
    "N'invente aucune information absente : mets null si la durée, le lieu ou la mobilité n'est pas précisé. "
    "Ne renvoie aucun texte hors du JSON."
)

FEW_SHOT_DEMOS: Tuple[Tuple[str, str], ...] = (
    (
        "Bonjour, je voudrais visiter les médersas autour de Bab Boujloud pendant 2h, je marche normalement.",
        '{"lieu": "Bab Boujloud", "duree": 120, "interets": ["medersas"], "mobilite": "normale"}',
    ),
    (
        "J'ai une heure et demie et je suis en fauteuil roulant, j'aime les musées et les jardins.",
        '{"lieu": null, "duree": 90, "interets": ["jardins", "musees"], "mobilite": "pmr"}',
    ),
    (
        "Que me conseilles-tu de voir près d'Al Quaraouiyine pour l'histoire ?",
        '{"lieu": "Université Al Quaraouiyine", "duree": null, "interets": ["histoire"], "mobilite": null}',
    ),
)


@dataclass(frozen=True)
class QLoRAConfig:
    """Hyperparamètres QLoRA reproductibles pour GPU gratuit T4 (Contrainte C2 & C5 : 1–3B)."""

    base_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    param_count_billions: float = 1.5
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    num_train_epochs: int = 4
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 384
    seed: int = 42

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def build_few_shot_messages(user_message: str) -> List[Dict[str, str]]:
    """Construit la conversation Chat baseline Few-Shot (AVANT fine-tuning) pour évaluer un LLM de base."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": EXTRACTION_SYSTEM_PROMPT}]
    for demo_in, demo_out in FEW_SHOT_DEMOS:
        messages.append({"role": "user", "content": demo_in})
        messages.append({"role": "assistant", "content": demo_out})
    messages.append({"role": "user", "content": user_message})
    return messages


def build_zero_shot_extraction_messages(user_message: str) -> List[Dict[str, str]]:
    """Construit la conversation Chat compacte utilisée pour le modèle fine-tuné QLoRA (APRÈS)."""
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def format_sft_training_record(example: VisitDatasetExample) -> Dict[str, object]:
    """Formate un exemple `(message, target)` en structure Chat SFT pour `trl.SFTTrainer` / `transformers`."""
    if example.split == "test":
        raise ValueError("Interdiction méthodologique : un exemple split='test' ne doit jamais entrer dans le SFT.")
    return {
        "example_id": example.example_id,
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": example.message},
            {"role": "assistant", "content": example.target.to_canonical_json()},
        ],
    }
