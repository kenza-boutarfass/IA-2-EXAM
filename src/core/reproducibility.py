"""Gestion déterministe des graines aléatoires (Contrainte C9).

Garantit que les tirages Python, NumPy et PyTorch (CPU & GPU) sont reproductibles
d'une exécution à l'autre.
"""

from __future__ import annotations

import os
import random
from typing import Dict

import numpy as np


def set_global_seed(seed: int = 42, deterministic_torch: bool = True) -> Dict[str, object]:
    """Fixe la graine globale sur tous les moteurs aléatoires utilisés par FèsGuide.

    Args:
        seed: Entier positif servant de graine unique.
        deterministic_torch: Active les algorithmes déterministes de cuDNN/PyTorch.

    Returns:
        Dictionnaire récapitulatif des moteurs initialisés (utile pour le journal d'audit).
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"La graine doit être un entier positif ou nul, reçu : {seed!r}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch_seeded = False
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        torch_seeded = True
    except ImportError:
        torch_seeded = False

    return {
        "seed": seed,
        "python_random": True,
        "numpy": True,
        "torch": torch_seeded,
        "deterministic_torch": deterministic_torch and torch_seeded,
    }
