# Évaluation comparative Vision — FèsGuide (C3 & Section 5)

| Modèle PyTorch | F1 macro AHE-test (8 cl.) | Objectif AHE | F1 macro Fès-50 (4 cl.) | Écart Europe -> Fès (ΔF1) | Doute OOD-20 (seuil `val`) | Objectif OOD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN from scratch** | `0.9190` (Acc `0.9255`) | ≥ 0,70 | `0.1272` (Acc `0.1200`) | `+0.7918` | `15/20` (75.0%) | ≥ 14/20 |
| **Modèle pré-entraîné (resnet50)** | `0.9720` (Acc `0.9747`) | ≥ 0,88 | `0.0785` (Acc `0.0800`) | `+0.8935` | `14/20` (70.0%) | ≥ 14/20 |

## Rappel méthodologique
- Calibration (`TemperatureScaler` + seuil `OODDetector`) effectuée **exclusivement sur `split='val'`**.
- Les jeux `AHE-test`, `Fes-50` et `OOD-20` ont été évalués en passe unique figée.
- Les planches d'erreurs Grad-CAM exportées pour le rapport se trouvent dans `docs/figures/vision_errors/`.
