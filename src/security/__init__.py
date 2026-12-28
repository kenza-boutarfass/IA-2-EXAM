"""Contrôles de sécurité du dépôt et détection préventive de secrets (Contrainte C11)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI API Key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("HuggingFace Token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("Anthropic API Key", re.compile(r"sk-ant-[A-Za-z0-9\-_]{20,}")),
    ("Google API Key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("Private Key Block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

IGNORED_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", "models", "data"}
SCANNABLE_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".toml", ".txt", ".json", ".example"}


def scan_text_for_secrets(text: str) -> List[str]:
    """Retourne la liste des types de secrets détectés dans une chaîne de caractères."""
    findings: List[str] = []
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(label)
    return findings


def scan_repository_for_secrets(root_dir: Path) -> List[str]:
    """Parcourt les fichiers sources du dépôt pour garantir qu'aucune clé n'est commise (C11)."""
    violations: List[str] = []
    for path in root_dir.rglob("*"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in SCANNABLE_SUFFIXES and path.name != ".env.example":
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for secret_type in scan_text_for_secrets(content):
            rel = path.relative_to(root_dir)
            violations.append(f"{rel}: {secret_type}")
    return violations
