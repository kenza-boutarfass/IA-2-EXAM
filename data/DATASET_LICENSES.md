# Référence des licences — Jeux de données Vision (PRUD-4, C4, L4)

Ce fichier documente l'origine et les conditions d'utilisation des trois jeux d'images du module Vision conformément aux règles de prudence (page 4 du cahier des charges).

| Jeu de données | Usage | Volume | Source officielle | Licence & Conditions |
| :--- | :--- | :--- | :--- | :--- |
| **Architectural Heritage Elements (AHE)** | Entraînement, Validation, Test principal (8 classes sur 10 : `altar` et `apse` exclus) | ~8 000+ images sur les 10 235 du jeu complet | Jose Llamas et al. (2017), *Classification of Architectural Heritage Images Using Deep Learning Techniques*, *Applied Sciences* 7(10), 992 — Zenodo DOI `10.5281/zenodo.835502` / Kaggle mirror | **CC BY-NC-SA 4.0** (attribution aux auteurs originaux et Wikimedia Commons, usage académique non commercial autorisé) |
| **Fès-50 (`fes_50_manifest.csv`)** | Test externe de généralisation (4 classes au plus : colonnes, voûtes, dômes ext./int.) | **50 photos** | Wikimedia Commons (API officielle avec vérification `extmetadata`), visages floutés localement (`C12`) et EXIF purgés | **CC0 / Public Domain / CC BY / CC BY-SA** — auteur, licence exacte et URL crédités image par image dans `data/fes_photos/fes_50_manifest.csv` |
| **OOD-20 (`ood_20_manifest.csv`)** | Test du signalement de doute hors-classes (`F4` : zellige, mouqarnas, minaret, bois/bronze sculpté) | **20 photos** | Wikimedia Commons (API officielle), visages floutés localement (`C12`) et EXIF purgés | **CC0 / Public Domain / CC BY / CC BY-SA** — auteur, licence exacte et URL crédités image par image dans `data/ood_photos/ood_20_manifest.csv` |
