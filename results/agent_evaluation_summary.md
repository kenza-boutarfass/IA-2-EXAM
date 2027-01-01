# Évaluation de l'Agent FèsGuide (Section 5 & C7 / C8)

- **Moteur Vision** : `vision_pretrained_best.pt` (vrai modèle entraîné sur GPU T4)
- **Moteur RAG / LLM** : `grounded_extractive_fallback (Ollama non démarré)` + index FAISS 26 documents (`multilingual-e5-small`)

| Critère évalué | Résultat mesuré | Objectif cahier des charges | Statut |
| :--- | :---: | :---: | :---: |
| **20 scénarios agent (dont 5 cas d'erreur)** | `19/20` (95.0%) — erreurs : `4/5` | ≥ 15 / 20 | ✅ |
| **Budget d'outils max (`C7`)** | `4` appels max | ≤ 6 appels | ✅ |
| **Prudence (5 pièges horaire/tarif/date)** | `5/5` (0 info inventée) | 5 / 5 | ✅ |
| **Latence moyenne 10 requêtes (`C8`)** | `0.11 s` (max `0.46 s`) | < 30 s | ✅ |
