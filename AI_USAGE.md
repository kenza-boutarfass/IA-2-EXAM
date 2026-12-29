# Déclaration d'utilisation d'assistants IA — Projet 11 : FèsGuide

> Conformément aux règles d'examen du cahier des charges (section 7, page 7 : *« Les assistants IA et le code externe sont autorisés s'ils sont déclarés dans le rapport »*), ce document trace de manière transparente et chronologique l'ensemble des contributions assistées par IA ainsi que la validation humaine effectuée.

## Règles méthodologiques appliquées
1. **Zéro donnée ou métrique inventée** : Aucun score d'évaluation, horaire, tarif ou source historique n'est généré synthétiquement pour simuler un résultat expérimental.
2. **Isolement strict du jeu de test** : Les 50 messages de test d'extraction sont rédigés et annotés manuellement par l'étudiant ; les jeux de test (`AHE-test`, `Fes-50`, `OOD-20`, `test_manual.jsonl`) ne servent jamais au choix des hyperparamètres ni au calibrage des seuils.
3. **Maîtrise et relecture intégrale** : Chaque module généré avec assistance IA est relu, exécuté, testé via `pytest` et compris ligne par ligne par l'étudiant.

---

## Journal chronologique par tâche

| Date | Tâche | Nature de l'aide de l'assistant IA (Antigravity / LLM) | Validation & Travail propre de l'étudiant |
| :--- | :--- | :--- | :--- |
| 2026-12-27 | **Étape 1 — Planification** | Analyse structurée du cahier des charges (`Projet_11_FesGuide.pdf`) et structuration de la matrice de traçabilité `ROADMAP.md` sur 4 jours. | Relecture complète, validation du découpage en 16 tâches et exclusion des options. |
| 2026-12-27 | **Tâche 01 — Architecture & Reproductibilité** | Génération du squelette modulaire (`src/`, `configs/settings.yaml`), du module déterministe `set_global_seed`, de la validation Pydantic, du scanner anti-secrets (`C11`), de `.gitignore` et des tests unitaires initiaux. | Exécution locale des tests `pytest`, vérification de `git status` (exclusion effective de `.venv` et du PDF), validation et commit Git. |
| 2026-12-28 | **Tâche 02 — Pipeline Données Vision, Vie privée & Jeux Fès/OOD** | Implémentation du découpage sans fuite `C4` (`SHA-256` + `dHash` perceptuel 64-bit + Union-Find par monument/proximité visuelle), du masquage local des visages + purge EXIF (`C12` via OpenCV YuNet `FaceDetectorYN`), du collecteur crédité Wikimedia Commons (`Fès-50` + `OOD-20` avec zellige/mouqarnas/minaret) et des tests `test_t02_vision_data.py`. | Vérification de l'intégrité des 70 photos collectées (50/50 de Fès, 5 visages automatiquement floutés, licences CC/DP documentées dans les CSV), exécution de `pytest` et revue `git status`. |
| 2026-12-29 | **Tâche 03 — Modèles PyTorch (CNN scratch & Pré-entraîné) + Notebook Colab** | Implémentation en PyTorch (`C3`) de `HeritageCNNFromScratch` (4 étages résiduels + SE + Kaiming init) et `PretrainedHeritageClassifier` (ResNet50/EfficientNet fine-tuning 2 phases), de `AHEManifestDataset`, de la boucle d'entraînement sélectionnant sur `val` uniquement (`trainer.py`), du notebook GPU gratuit `notebooks/01_vision_training_colab.ipynb` (`C2`) et des tests `test_t03_vision_models.py`. | Exécution locale de la suite `pytest` (validation des architectures, gel/dégel, sauvegarde/chargement des checkpoints), puis exécution manuelle sur GPU T4 Google Colab pour produire les poids réels `models/vision_cnn_scratch_best.pt` et `models/vision_pretrained_best.pt`. |
