# Comparaison Fine-tuning QLoRA (F5) — `Qwen/Qwen2.5-1.5B-Instruct` sur 50 tests manuels

| Configuration | JSON valide (obj. ≥ 95 %) | F1 `lieu` | F1 `duree` | F1 `interets` | F1 `mobilite` | **F1 macro (4 champs)** | Exact Match complet |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Avant — Base Few-Shot** | `96.0%` (48/50) | `0.5067` | `0.4494` | `0.8488` | `0.5185` | **`0.5808`** | `6.0%` |
| **Après — QLoRA fine-tuné** | `96.0%` (48/50) | `0.9412` | `0.9773` | `0.9068` | `0.9136` | **`0.9347`** | `72.0%` |
| **Gain (Après − Avant)** | `+0.0 pts` | `+0.4345` | `+0.5279` | `+0.0580` | `+0.3951` | **`+0.3539`** | `+66.0 pts` |

- **Modèle de base** : `Qwen/Qwen2.5-1.5B-Instruct` (1,56B paramètres, 18 464 768 paramètres LoRA entraînables = `1.1820%`, 4-bit NF4).
- **Durée d'entraînement QLoRA sur GPU gratuit Kaggle T4 (`C2`)** : **384.3 s** (4 époques : val_loss `0.3328 -> 0.1642 -> 0.1236 -> 0.1179`, mean token accuracy `96.35%`).
- **Isolement strict du test** : 300 `train.jsonl`, 50 `val.jsonl`, 50 `test_manual.jsonl` (0 doublon vérifié).
