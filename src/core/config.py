"""Chargement et validation stricte de la configuration FèsGuide (C1, C4, C7, C8, C9, C12)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "settings.yaml"


class ProjectSettings(BaseModel):
    name: str = "FesGuide"
    version: str = "0.1.0"
    seed: int = Field(default=42, ge=0)
    language: str = "fr"


class VisionSettings(BaseModel):
    classes: List[str]
    max_upload_mb: int = Field(default=10, ge=1, le=10)
    allowed_extensions: List[str] = Field(default_factory=lambda: [".jpg", ".jpeg", ".png"])
    image_size: int = Field(default=224, ge=64)
    top_k: int = Field(default=3, ge=1, le=8)
    default_confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    mask_faces: bool = True

    @field_validator("classes")
    @classmethod
    def validate_eight_classes(cls, value: List[str]) -> List[str]:
        if len(value) != 8 or len(set(value)) != 8:
            raise ValueError("Le cahier des charges impose exactement 8 classes architecturales distinctes.")
        return value


class RagSettings(BaseModel):
    embedding_model: str = "intfloat/multilingual-e5-small"
    chunk_size: int = Field(default=600, ge=100)
    chunk_overlap: int = Field(default=100, ge=0)
    top_k: int = Field(default=5, ge=1)
    min_documents: int = Field(default=20, ge=20, alias="min_Documents")

    model_config = {"populate_by_name": True}


class FinetuningSettings(BaseModel):
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    method: str = "qlora"
    train_size: int = 300
    val_size: int = 50
    test_manual_size: int = 50


class AgentSettings(BaseModel):
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    min_tools_available: int = Field(default=5, ge=4)
    max_tool_calls_per_request: int = Field(default=6, ge=1, le=6)
    target_latency_seconds: int = Field(default=30, ge=1, le=30)


class PrivacySettings(BaseModel):
    track_geolocation: bool = False
    blur_faces_on_upload: bool = True
    allow_session_purge: bool = True

    @field_validator("track_geolocation")
    @classmethod
    def forbid_geolocation(cls, value: bool) -> bool:
        if value is True:
            raise ValueError("Contrainte C12 violée : aucune position GPS ne doit être suivie.")
        return value


class AppConfig(BaseModel):
    project: ProjectSettings
    vision: VisionSettings
    rag: RagSettings
    finetuning: FinetuningSettings
    agent: AgentSettings
    privacy: PrivacySettings


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Charge `configs/settings.yaml` et applique les surcharges d'environnement `.env`."""
    load_dotenv(override=False)
    target_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {target_path}")

    with target_path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle) or {}

    if env_seed := os.getenv("FESGUIDE_SEED"):
        raw_data.setdefault("project", {})["seed"] = int(env_seed)
    if env_url := os.getenv("OLLAMA_BASE_URL"):
        raw_data.setdefault("agent", {})["ollama_base_url"] = env_url
    if env_model := os.getenv("OLLAMA_MODEL"):
        raw_data.setdefault("agent", {})["ollama_model"] = env_model

    return AppConfig.model_validate(raw_data)
