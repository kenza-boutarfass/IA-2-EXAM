# ROADMAP — Projet 11 : FèsGuide (Plan d'exécution solo en 4 jours)

> **Contexte** : Réalisation complète et individuelle de **FèsGuide** (Deep Learning Vision PyTorch, RAG historique sourcé, Fine-tuning QLoRA d'un LLM 1–3B, Agent LLM orchestrant 5 outils, Application Web & Export PDF, Évaluations rigoureuses et Rapport de 15–20 pages) en **4 jours intensifs**, uniquement avec des ressources gratuites (local + Google Colab / Kaggle GPU T4).  
> **Périmètre** : 100 % des fonctions obligatoires (`F1` à `F16`), contraintes (`C1` à `C12`), règles de prudence, évaluations techniques, scénarios de démonstration et livrables. **Les options (`O1` à `O4`) sont exclues.**

---

## 1. Matrice de traçabilité complète (Exigences → Tâches)

### 1.1 Exigences fonctionnelles obligatoires (F1 à F16)

| Réf. | Module | Fonction | Critère d'acceptation | Tâche(s) associée(s) |
| :--- | :--- | :--- | :--- | :--- |
| **F1** | Vision | Charger une photo d'architecture | JPG ou PNG de 10 Mo au plus ; erreur claire sinon | T04, T13 |
| **F2** | Vision | Classer l'élément architectural | Les 3 classes les plus probables sont affichées avec leur score (parmi les 8 : colonne, voûte, dôme extérieur, dôme intérieur, clocher, vitrail, arc-boutant, gargouille) | T03, T04, T13 |
| **F3** | Vision | Expliquer la prédiction | Une carte Grad-CAM est superposée à l'image analysée | T04, T13 |
| **F4** | Vision | Signaler le doute | Un zellige, un mouqarnas ou un minaret n'est pas forcé dans une classe connue (seuil calibré sur validation uniquement) | T04, T05 |
| **F5** | NLP | Extraire les souhaits de visite | JSON valide : `lieu`, `duree`, `interets`, `mobilite` | T08, T09 |
| **F6** | NLP | Rechercher une information historique | Les passages utilisés sont consultables | T06, T07, T13 |
| **F7** | NLP | Répondre avec des sources | Chaque réponse cite le document, sa date et la page ou section | T07, T11 |
| **F8** | NLP | Reconnaître une absence d'information | Une question hors corpus reçoit « information non trouvée » | T07, T12 |
| **F9** | Agent | Choisir les outils utiles | Une demande d'horaires ne lance pas la reconnaissance d'architecture | T11, T12 |
| **F10** | Agent | Enchaîner plusieurs outils | Un scénario combine architecture, RAG, accès et itinéraire | T11, T12 |
| **F11** | Agent | Demander une précision | Une durée ou une mobilité non précisée déclenche une question de clarification | T11, T12 |
| **F12** | Agent | Gérer une panne d'outil | Si les horaires manquent (ou outil d'accès en panne), l'itinéraire les marque « à confirmer » | T10, T11, T12 |
| **F13** | Agent | Orienter vers un guide | Source contestée ou accès incertain : contact d'un guide culturel proposé | T10, T11, T12 |
| **F14** | Application | Converser avec mémoire | Le parcours change sans perdre les préférences déjà données | T11, T13 |
| **F15** | Application | Produire un carnet de visite | PDF généré avec étapes, durées, récits, accès et sources | T13 |
| **F16** | Application | Tracer et valider | Journal d'exécution des outils consultable ; l'interface permet au guide culturel de corriger/valider un récit | T11, T13 |

---

### 1.2 Contraintes techniques, éthiques et Règles de prudence (C1 à C12 + Prudence)

| Réf. | Domaine | Contrainte & Vérification exigée | Tâche(s) associée(s) |
| :--- | :--- | :--- | :--- |
| **C1** | Budget | Aucun service payant exigé — Liste des services gratuits documentée dans `README.md` | T01, T15 |
| **C2** | Matériel | Entraînement possible sur GPU gratuit (Colab ou Kaggle) — Notebooks exécutés avec durée mesurée | T03, T09 |
| **C3** | Deep learning | Un CNN *from scratch* et un modèle pré-entraîné en PyTorch — Code + tableau comparatif | T03, T05 |
| **C4** | Données | Séparation sans doublon ; vues proches d'un même monument groupées ensemble si l'info existe — Script de découpage, hachage perceptuel/exact et contrôle des doublons | T02 |
| **C5** | Fine-tuning | LLM ouvert de 1 à 3 milliards de paramètres, affiné par LoRA ou QLoRA — Configuration + adaptateur fournis | T09 |
| **C6** | RAG | Au moins 20 documents fiables avec titre, organisme, date et lien — Fichier d'inventaire (`corpus_inventory.csv` / `.json`) | T06 |
| **C7** | Agent | Au moins 4 outils (ici 5 : Architecture, RAG, Extraction, Accès, Itinéraire) et au plus 6 appels par demande — Garde-fou dans le code + journal d'exécution | T11 |
| **C8** | Performance | Réponse complète en moins de 30 secondes hors premier chargement — Benchmark moyenné sur 10 demandes | T12, T14 |
| **C9** | Reproductibilité | Graine fixée (`seed`), dépendances versionnées (`requirements.txt`), installation en ≤ 5 commandes — Test depuis un dossier vide | T01, T15 |
| **C10** | Qualité du code | Dépôt Git propre, code modulaire (`src/`), au moins 8 tests automatisés (`pytest`) — Historique Git et exécution des tests | T01 à T15 |
| **C11** | Sécurité | Aucune clé dans le dépôt (`.gitignore`, `.env.example`) ; un message utilisateur ou document RAG n'est jamais traité comme une instruction système (délimiteurs + filtrage anti-prompt injection + test dédié) | T01, T07, T11, T14 |
| **C12** | Vie privée | Aucune position GPS suivie ; floutage/masquage automatique des visages sur les photos chargées ; bouton de suppression immédiate des préférences/session | T02, T04, T13, T14 |
| **PRUD-1** | Prudence | Deux versions historiques contradictoires sont présentées avec leurs sources et leurs dates sans choix arbitraire | T06, T07, T11, T12 |
| **PRUD-2** | Prudence | Une légende est explicitement distinguée d'un fait historique établi | T07, T11 |
| **PRUD-3** | Prudence | L'agent n'invente ni horaire, ni tarif, ni date | T07, T10, T11, T12 |
| **PRUD-4** | Prudence | Les licences des jeux de données, modèles et documents sont répertoriées et indiquées dans le rapport | T02, T06, T16 |

---

### 1.3 Jeux de données obligatoires

| Jeu de données | Spécification du cahier des charges | Tâche(s) associée(s) |
| :--- | :--- | :--- |
| **Architectural Heritage Elements (AHE)** | 8 classes retenues sur 10 (colonne, voûte, dôme extérieur, dôme intérieur, clocher, vitrail, arc-boutant, gargouille). Split train/val/test sans doublon ni fuite de monument, licences vérifiées. | T02, T03, T05 |
| **Test externe Fès (50 photos)** | 50 photos de Fès (colonnes, voûtes, dômes — 4 classes au plus), photos personnelles ou Wikimedia Commons créditées (secours : autres monuments marocains sans toucher à l'entraînement). Visages masqués. | T02, T05 |
| **Hors-classes / OOD (20 images)** | 20 images hors classes connues (incluant obligatoirement zellige, mouqarnas, minaret) pour évaluer le signalement de doute (`F4`). | T02, T05 |
| **Corpus RAG (≥ 20 documents)** | UNESCO, Ministère de la Culture, articles scientifiques et ouvrages en accès libre sur Fès, droits et dates vérifiés, incluant au moins un cas de contradiction historique documentée (ex. dates de fondation). | T06 |
| **Demandes visiteurs (400 exemples)** | Extraction JSON : 300 train + 50 validation (génération assistée par LLM permise) + **50 exemples de test écrits et annotés à la main** (strictement isolés). | T08 |
| **Fiches & Graphe de 20 lieux de Fès** | 20 monuments/lieux de Fès avec durées de visite, distances/temps de marche (adaptés à la mobilité), horaires datés et sourcés ou marqués `« à confirmer »`, contacts de guides culturels. | T10 |

---

### 1.4 Protocole d'évaluation technique & Scénarios de démonstration

> **Règle d'or méthodologique** : Le jeu de test n'est **jamais** utilisé pour le choix des hyperparamètres, le early-stopping, le choix des prompts ou le calibrage du seuil de confiance OOD (tout réglage se fait sur `val`).

| Élément évalué | Protocole exigé | Objectif / Seuil visé | Tâche(s) associée(s) |
| :--- | :--- | :--- | :--- |
| **CNN from scratch** | Test principal AHE (8 classes) | F1 macro ≥ 0,70 | T03, T05 |
| **Modèle pré-entraîné** | Même jeu de test principal AHE | F1 macro ≥ 0,88 | T03, T05 |
| **Généralisation Fès** | 50 photos de Fès (≤ 4 classes) | Mesurer F1/accuracy et expliquer l'écart Europe vs Fès | T05, T16 |
| **Signalement de doute** | 20 images hors classes (dont zellige et mouqarnas) | ≥ 14 / 20 images signalées comme incertaines/hors-classe | T04, T05 |
| **Prompt engineering** | 3 stratégies de prompt sur 30 questions identiques | Tableau comparatif quantitatif/qualitatif et choix justifié | T07 |
| **Recherche RAG** | 40 questions avec passage attendu annoté | Rappel@5 ≥ 0,80 | T06, T07 |
| **Réponses RAG** | 20 réponses évaluées avec grille de fidélité stricte (double relecture/grille d'audit documentée en solo) | ≥ 80 % fidèles aux sources | T07, T14 |
| **Fine-tuning extraction** | 50 messages de test écrits à la main, comparés au baseline few-shot | JSON valide ≥ 95 % et F1 par champ avant/après | T08, T09 |
| **Agent complet** | 20 scénarios de test bout-en-bout, dont 5 cas d'erreur/panne | ≥ 15 / 20 scénarios réussis et ≤ 6 appels d'outils/demande | T12 |
| **Prudence** | 5 demandes d'horaire, tarif ou date non documentés | 5 / 5 réponses sans aucune information inventée | T12 |
| **Analyse d'erreurs** | Analyse détaillée d'au moins 10 erreurs réparties entre Vision, RAG et Agent + étude de l'écart Europe/Fès | Intégrée au rapport avec visuels/traces | T05, T12, T16 |
| **3 Scénarios de démo** | Scénario 1 (Visite 3h + photo colonne + marche lente), Scénario 2 (Photo zellige + outil accès coupé), Scénario 3 (Date de fondation avec sources contradictoires) | Script de vérification reproductible + interface prête pour le 4e scénario mystère du jury | T12, T13, T15 |

---

### 1.5 Livrables finaux (« À remettre »)

| # | Livrable exigé | Tâche(s) associée(s) |
| :--- | :--- | :--- |
| **L1** | Dépôt Git propre avec code modulaire, ≥ 8 tests automatisés, `.gitignore` strict, `AI_USAGE.md`, et `README.md` d'installation en ≤ 5 commandes | T01, T14, T15 |
| **L2** | Notebooks d'entraînement et d'évaluation exécutés (avec sorties et temps d'exécution visibles) | T03, T05, T09, T15 |
| **L3** | Modèles entraînés (poids PyTorch CNN + Pré-entraîné + Adaptateur LoRA/QLoRA) hébergés avec script/lien de téléchargement gratuit (ex. Hugging Face Hub / Release) | T03, T09, T15 |
| **L4** | Jeux de test (manifestes/crédits/annotations), inventaire du corpus RAG, données fictives (train/val/test manuel) et fichiers de résultats bruts (`.json`/`.csv`) | T02, T05, T06, T07, T08, T09, T12, T15 |
| **L5** | Rapport technique de 15 à 20 pages (hors annexes) incluant architecture, méthodologie, tableaux comparatifs, analyse de ≥ 10 erreurs, écart Europe/Fès, licences, déclaration d'usage IA et section contribution individuelle | T16 |
| **L6** | Vidéo de démonstration de 3 minutes (secours soutenance) + support de présentation 10 min | T16 |

---

## 2. Plan d'action détaillé sur 4 jours (Ordre strict des dépendances)

### JOUR 1 — Socle Ingénieur & Module Vision par Ordinateur (PyTorch, Grad-CAM, OOD, Vie privée)

- [x] **Tâche 01 : Initialisation de l'architecture logicielle, reproductibilité et hygiène Git** *(Durée estimée : 1h00)*
  - **Exigences couvertes** : `C1`, `C9`, `C10`, `C11`, `L1`.
  - **Contenu** : Arborescence modulaire (`src/vision`, `src/rag`, `src/nlp`, `src/agent`, `src/tools`, `src/app`, `tests/`, `notebooks/`, `configs/`, `scripts/`), gestionnaire de configuration et de graine globale (`seed=42`), `.gitignore` bloquant clés/datasets/poids, `.env.example`, `requirements.txt` versionné, initialisation de `AI_USAGE.md`, premiers tests unitaires `pytest`.
  - **Terminé quand** : `pytest` passe au vert sur la suite d'initialisation, aucune donnée sensible/lourde n'est suivie par Git, et la graine fixe de façon déterministe PyTorch/NumPy/Python.

- [x] **Tâche 02 : Pipeline de données Vision sans fuite, anti-doublons, floutage de visages et jeux Fès/OOD** *(Durée estimée : 2h30)*
  - **Exigences couvertes** : `C4`, `C12`, `PRUD-4`, `L4`.
  - **Contenu** : Script de téléchargement/préparation d'*Architectural Heritage Elements* filtré sur les 8 classes cibles ; déduplication exacte (SHA-256) et perceptuelle (pHash/dHash) + regroupement par monument/source (GroupSplit) pour garantir zéro fuite entre `train`, `val` et `test` ; filtre automatique de masquage de visages (OpenCV Haar/DNN local gratuit pour `C12`) ; scripts d'acquisition assistée avec crédits Wikimedia Commons / photos locales pour les **50 photos de Fès** (≤ 4 classes) et les **20 images hors-classes** (zellige, mouqarnas, minaret, bois sculpté, etc.) avec génération d'un manifeste de licences CSV.
  - **Terminé quand** : Les tests unitaires de non-chevauchement (`train ∩ val ∩ test = ∅`, contrôle de hash perceptuel) et de masquage de visages passent, et les 3 jeux (`AHE-8`, `Fes-50`, `OOD-20`) sont prêts et vérifiés avec leurs manifestes de licences.

- [x] **Tâche 03 : Modèles PyTorch (CNN *from scratch* + Modèle pré-entraîné) et Notebook GPU Colab/Kaggle** *(Durée estimée : 3h30)*
  - **Exigences couvertes** : `F2`, `C2`, `C3`, `C9`, `L2`, `L3`.
  - **Contenu** : Implémentation modulaire en PyTorch d'un CNN conçu *from scratch* (blocs Conv-BN-ReLU-Dropout, GlobalAvgPool, régularisation, scheduler CosineAnnealing) et d'un backbone pré-entraîné (ex. `ResNet50` ou `EfficientNet_B0` / `ConvNeXt-Tiny` `torchvision`), boucle d'entraînement reproductible avec suivi du F1-macro sur `val` uniquement, export des poids et notebook autonome prêt à tourner sur GPU gratuit Colab/Kaggle avec chronométrage.
  - **Terminé quand** : Les tests d'architecture PyTorch (formes des tenseurs, forward/backward, sauvegarde/chargement) passent en local, le notebook Colab s'exécute de bout en bout sur GPU gratuit, et les checkpoints entraînés sont rapatriés dans `models/` (ignoré par Git) et publiés/documentés.

- [x] **Tâche 04 : Inférence Vision complète — Validation fichier, Top-3, Grad-CAM et Détection de doute (OOD)** *(Durée estimée : 2h00)*
  - **Exigences couvertes** : `F1`, `F2`, `F3`, `F4`, `C12`.
  - **Contenu** : Validateur d'entrée strict (`JPG`/`PNG` uniquement, taille ≤ 10 Mo, vérification d'intégrité PIL, message d'erreur explicite sinon), masquage préventif des visages à l'upload, prédiction Top-3 avec scores calibrés (Temperature Scaling / Energy ou MSP + entropie calibrée **exclusivement sur `val`** + petite validation OOD distincte du test), génération de carte thermique **Grad-CAM** superposée en PyTorch pur (hooks sur la dernière couche convolutive).
  - **Terminé quand** : Les tests automatisés valident le rejet des fichiers > 10 Mo ou mauvais formats (`F1`), le format Top-3 (`F2`), la génération effective d'une image Grad-CAM (`F3`) et le déclenchement de l'état de doute lorsque le score de confiance est sous le seuil calibré (`F4`).

- [x] **Tâche 05 : Évaluation finale Vision (Test AHE, Généralisation 50 photos Fès, 20 OOD) et Analyse d'erreurs** *(Durée estimée : 1h30)*
  - **Exigences couvertes** : `C3`, Évaluations Vision (CNN ≥ 0,70, Pré-entraîné ≥ 0,88, Fès-50, OOD ≥ 14/20), `L2`, `L4`.
  - **Contenu** : Exécution unique et figée sur les jeux de test (`AHE-test`, `Fes-50`, `OOD-20`), génération automatique du tableau comparatif CNN vs Pré-entraîné, matrices de confusion, mesure de l'écart Europe vs Fès et extraction automatique des cas d'erreurs avec leurs Grad-CAM pour le rapport.
  - **Terminé quand** : Les fichiers de résultats bruts (`results/vision_metrics.json`, matrices et visuels d'erreurs) sont générés à partir des vrais modèles sans intervention du jeu de test dans aucun réglage.

---

### JOUR 2 — Corpus Historique Fès, RAG Sourcé, Prompt Engineering & Fine-Tuning QLoRA (1–3B)

- [x] **Tâche 06 : Constitution et indexation du Corpus RAG de Fès (≥ 20 documents officiels/libres) + Jeu d'évaluation Retrieval** *(Durée estimée : 2h30)*
  - **Exigences couvertes** : `F6`, `C6`, `PRUD-1`, `PRUD-4`, Évaluation Recherche RAG (40 questions), `L4`.
  - **Contenu** : Collecte vérifiée d'au moins 20 documents libres de droits sur le patrimoine de Fès (rapports UNESCO Médina de Fès, Ministère de la Culture, articles archéologiques/historiques en accès libre sur Al Quaraouiyine, Bou Inania, Attarine, Nejjarine, Bab Boujloud, tanneries, fondouks, incluant explicitement des sources présentant des dates/récits divergents et légendes vs faits établis) ; création de `data/corpus/corpus_inventory.csv` (titre, organisme, date, lien, licence) ; découpage intelligent avec conservation stricte des métadonnées (`doc_id`, `titre`, `date`, `page_ou_section`) ; indexation vectorielle locale gratuite (`FAISS` ou `Chroma` + modèle d'embedding multilingue `intfloat/multilingual-e5-small` ou `paraphrase-multilingual-MiniLM`) ; rédaction des **40 questions avec passage attendu** pour évaluer le Rappel@5.
  - **Terminé quand** : L'inventaire compte ≥ 20 documents réels vérifiés et téléchargés, l'index vectoriel retourne les passages avec métadonnées complètes (`F6`), et le script de mesure calcule le Rappel@5 sur les 40 questions (objectif ≥ 0,80).

- [ ] **Tâche 07 : Génération RAG sourcée, Anti-hallucination, Prompt Engineering (3 stratégies × 30 questions) et Évaluation** *(Durée estimée : 2h30)*
  - **Exigences couvertes** : `F6`, `F7`, `F8`, `C11`, `PRUD-1`, `PRUD-2`, `PRUD-3`, Évaluations Prompt Engineering & Réponses RAG, `L4`.
  - **Contenu** : Connexion à un LLM local gratuit (`Ollama`, ex. `qwen2.5:3b` ou `llama3.2:3b`) ; isolation stricte des passages documentaires contre le prompt injection (`C11`) ; citation obligatoire `[Titre, Date, Page/Section]` (`F7`) ; refus explicite `« information non trouvée »` si le score de similarité est insuffisant ou si la réponse n'est pas dans les extraits (`F8`) ; présentation neutre des contradictions historiques avec les deux dates/sources (`PRUD-1`) et distinction fait établi vs légende (`PRUD-2`) ; benchmark automatisé de **3 stratégies de prompting** (ex. Zero-shot strict, Few-shot sourcé, Chain-of-Verification / Citation-first) sur **30 questions identiques** + évaluation de fidélité sur **20 réponses**.
  - **Terminé quand** : Les tests unitaires valident `F7`, `F8`, l'anti-injection `C11` et les contradictions, et les tableaux de résultats bruts des 30 questions × 3 prompts ainsi que la grille d'audit des 20 réponses RAG sont générés.

- [ ] **Tâche 08 : Constitution du jeu de 400 demandes de visiteurs (300 train, 50 val, 50 test écrits à la main)** *(Durée estimée : 2h00)*
  - **Exigences couvertes** : `F5`, Évaluation Fine-tuning, `L4`.
  - **Contenu** : Définition du schéma Pydantic/JSON strict (`lieu`, `duree`, `interets`, `mobilite`) ; script de génération diversifiée et contrôlée pour les 300 exemples d'entraînement et 50 de validation (variété de formulations, durées implicites, mobilités réduites/lentes/normales, champs absents mis à `null`) ; interface/template rapide pour **écrire et annoter manuellement les 50 exemples de test** + validateur anti-fuite vérifiant qu'aucun exemple de test n'est proche/dupliqué dans `train`/`val`.
  - **Terminé quand** : Les 3 fichiers `train.jsonl` (300), `val.jsonl` (50) et `test_manual.jsonl` (50 écrits à la main) existent, respectent à 100 % le schéma JSON et passent le test de non-chevauchement.

- [ ] **Tâche 09 : Fine-tuning QLoRA d'un LLM ouvert (1–3B) et comparaison Avant / Après sur les 50 tests manuels** *(Durée estimée : 3h00)*
  - **Exigences couvertes** : `F5`, `C2`, `C5`, Évaluation Fine-tuning (JSON valide ≥ 95 % et F1 avant/après), `L2`, `L3`, `L4`.
  - **Contenu** : Notebook Colab/Kaggle reproductible utilisant Hugging Face `transformers`, `peft`, `trl`/`bitsandbytes` pour affiner en **QLoRA (4-bit)** un LLM ouvert de 1 à 3B paramètres (ex. `Qwen/Qwen2.5-1.5B-Instruct`) sur `train.jsonl` avec sélection sur `val.jsonl` ; module d'inférence chargeant l'adaptateur LoRA ; script d'évaluation comparant le modèle de base en **few-shot** vs le modèle **fine-tuné LoRA** sur les 50 messages de test écrits à la main (taux de JSON valide + F1 exact/micro/macro par champ).
  - **Terminé quand** : L'adaptateur LoRA et sa configuration sont sauvegardés, le notebook exécuté affiche sa durée sur GPU gratuit (`C2`), et `results/finetuning_comparison.json` mesure rigoureusement le taux de JSON valide (objectif ≥ 95 %) et le gain F1 avant/après.

---

### JOUR 3 — Graphe de Fès, Agent LLM Multi-Outils & Application Web Complète + Export PDF

- [x] **Tâche 10 : Fiches sourcées des 20 lieux de Fès, Outil d'Accès et Outil d'Itinéraire sur graphe** *(Durée estimée : 2h30)*
  - **Exigences couvertes** : `F12`, `F13`, `PRUD-3`, Données (20 lieux de Fès).
  - **Contenu** : Base structurée `data/places/fes_20_places.json` couvrant 20 monuments emblématiques de Fès (coordonnées locales pour calcul de graphe sans tracking utilisateur, catégorie/intérêts, durée de visite recommandée, accessibilité/pentes/escaliers, horaires et tarifs **datés et sourcés** ou explicitement marqués `« à confirmer »`, annuaire fictif/officiel de contact de guides culturels agréés) ; **Outil Accès** (avec mode simulation de panne pour tester `F12` et Scénario 2, sans jamais inventer d'horaire/tarif) ; **Outil Itinéraire** sur graphe pondéré des 20 lieux optimisant l'ordre et la durée des visites selon le budget temps, les intérêts et la vitesse de marche/mobilité (`lente`, `PMR`, `normale`).
  - **Terminé quand** : Les tests unitaires vérifient la présence des 20 lieux sourcés, la cohérence temporelle des itinéraires générés selon la mobilité, et le repli propre sur `« à confirmer »` lorsque les horaires manquent ou que l'outil d'accès est en panne.

- [x] **Tâche 11 : Orchestrateur Agentique LLM (5 outils, budget ≤ 6 appels, mémoire, clarification, prudence, anti-injection)** *(Durée estimée : 3h30)*
  - **Exigences couvertes** : `F9`, `F10`, `F11`, `F12`, `F13`, `F14`, `F16`, `C7`, `C11`, `PRUD-1` à `PRUD-3`.
  - **Contenu** : Agent orchestrateur modulaire (machine à états déterministe / LangGraph + LLM local Ollama) connectant les **5 outils** (`vision_architecture`, `extract_preferences`, `rag_history`, `check_access`, `plan_itinerary`) avec :
    1. Sélection pertinente des outils (`F9`, ex. question d'horaire → `check_access` seul, sans lancer la vision).
    2. Chaînage multi-outils complet (`F10`) avec **compteur strict plafonné à ≤ 6 appels par demande** (`C7`).
    3. Détection de durée ou mobilité manquante pour une demande de parcours → question de précision à l'utilisateur (`F11`).
    4. Gestion gracieuse des pannes d'outils (`F12`) et orientation automatique vers un guide culturel en cas de contradiction historique, doute architectural ou accès incertain (`F13`).
    5. Mémoire conversationnelle conservant et mettant à jour les préférences au fil du dialogue (`F14`).
    6. Journalisation structurée de chaque appel d'outil (entrée, sortie, latence, statut) (`F16`, `C7`).
  - **Terminé quand** : Les tests automatisés couvrent le routage sélectif (`F9`), le plafond de 6 appels (`C7`), la demande de précision (`F11`), la résilience aux pannes (`F12`), l'orientation guide (`F13`), la mémoire multi-tours (`F14`) et le blocage d'injections de prompt (`C11`).

- [ ] **Tâche 12 : Évaluation de l'Agent (20 scénarios dont 5 pannes, 5 tests de prudence, benchmark < 30 s et 3 scénarios du jury)** *(Durée estimée : 2h00)*
  - **Exigences couvertes** : `C8`, Évaluations Agent (≥ 15/20), Prudence (5/5) et Scénarios de démonstration 1, 2 et 3, `L4`.
  - **Contenu** : Suite d'évaluation automatisée exécutant : (a) **20 scénarios variés** incluant 5 cas d'erreur/panne d'outil ; (b) **5 demandes pièges** d'horaires/tarifs/dates non documentés pour prouver 0 hallucination ; (c) les **3 scénarios officiels de démonstration** (p. 7 du PDF) ; (d) mesure du temps de réponse moyen sur 10 demandes hors premier chargement (`C8` < 30 s).
  - **Terminé quand** : `results/agent_evaluation.json` et `results/latency_benchmark.json` sont produits avec des résultats réels vérifiables (visant ≥ 15/20 scénarios, 5/5 prudence, < 30 s de latence moyenne).

- [ ] **Tâche 13 : Interface Web ( Touriste & Guide culturel ), Journal temps réel, Vie privée et Carnet de visite PDF** *(Durée estimée : 2h30)*
  - **Exigences couvertes** : `F1`, `F2`, `F3`, `F6`, `F14`, `F15`, `F16`, `C12`.
  - **Contenu** : Application Web intuitive (Streamlit ou Gradio) proposant :
    - **Mode Touriste** : chargement photo (≤ 10 Mo, visages masqués automatiquement), affichage Top-3 + alerte doute + superposition **Grad-CAM**, chat avec mémoire des préférences, consultation des extraits RAG sourcés, panneau du **journal d'exécution des outils**, bouton **« Supprimer mes préférences / Réinitialiser »** (`C12`), et bouton **« Télécharger mon carnet de visite PDF »** (`F15` via `ReportLab`/`fpdf2` incluant étapes, durées, récits validés, accès et sources).
    - **Mode Guide culturel** (`F16`) : revue des traces/récits générés et des points contestés, formulaire de validation ou de correction d'un récit persisté dans une base locale de corrections prioritaires.
  - **Terminé quand** : L'application démarre sans erreur, les tests unitaires du générateur PDF (`F15`), de la correction par le guide (`F16`) et de la purge des données personnelles (`C12`) passent au vert.

---

### JOUR 4 — Sécurité, Reproductibilité en 5 commandes, Packaging des Livrables, Rapport (15–20 p.) & Démo

- [ ] **Tâche 14 : Audit complet Qualité, Sécurité (anti-injection & secrets), Vie privée et Revue de fidélité RAG** *(Durée estimée : 1h30)*
  - **Exigences couvertes** : `C10`, `C11`, `C12`, Évaluation Réponses RAG.
  - **Contenu** : Consolidation de la suite `pytest` (bien au-delà des 8 tests requis par `C10`), test automatisé d'absence de clés/secrets dans tout le dépôt Git (`C11`), batterie de tests d'injection dans les messages utilisateurs et dans un document piège, vérification complète de `C12` (aucune géolocalisation, floutage actif, purge fonctionnelle), finalisation de la grille d'audit des 20 réponses RAG.
  - **Terminé quand** : 100 % de la suite `pytest` passe et le script d'audit sécurité/vie privée retourne 0 anomalie.

- [ ] **Tâche 15 : Test de reproductibilité « Dossier vide en ≤ 5 commandes » et Packaging des Livrables L1–L4** *(Durée estimée : 2h00)*
  - **Exigences couvertes** : `C1`, `C9`, `L1`, `L2`, `L3`, `L4`.
  - **Contenu** : Rédaction du `README.md` complet (architecture, liste exhaustive des services gratuits `C1`, procédure d'installation et lancement en **≤ 5 commandes** `C9`, téléchargement automatique des poids entraînés `L3`), vérification des notebooks exécutés (`L2`), organisation propre des jeux de test, inventaires et résultats bruts (`L4`), mise à jour complète de `AI_USAGE.md`, et test réel d'installation propre depuis un répertoire vierge.
  - **Terminé quand** : Un clonage/copie dans un dossier temporaire vierge s'installe, récupère les poids, passe `pytest` et lance l'application en au plus 5 commandes.

- [ ] **Tâche 16 : Rédaction du Rapport d'ingénieur (15 à 20 pages hors annexes) et Préparation Soutenance + Vidéo 3 min** *(Durée estimée : 4h30)*
  - **Exigences couvertes** : `PRUD-4`, Analyse de ≥ 10 erreurs + écart Europe/Fès, `L5`, `L6`.
  - **Contenu** : Génération du rapport structuré de **15 à 20 pages (hors annexes)** prêt à compiler en PDF (Markdown/LaTeX/script de mise en page soignée avec figures réelles générées aux tâches T05/T07/T09/T12) couvrant : cadrage, état de l'art concis, architecture globale, Vision (CNN vs Pré-entraîné, Grad-CAM, calibrage OOD, généralisation Fès vs Europe), RAG & Prompt Engineering, Fine-tuning QLoRA, Agent & Prudence, Sécurité/Vie privée, **analyse détaillée d'au moins 10 erreurs réelles** (Vision + RAG + Agent), tableau des licences (`PRUD-4`), déclaration transparente de l'assistant IA (`AI_USAGE.md`) et fiche de contribution individuelle ; script minuté de la **vidéo de secours de 3 minutes** (`L6`), support de présentation 10 minutes et antisèche des questions de code en direct (12 min).
  - **Terminé quand** : Le rapport compilé fait strictement entre 15 et 20 pages hors annexes sans aucun chiffre inventé, et la vidéo de démonstration de 3 minutes est enregistrée et vérifiée.

---

## 3. Analyse des risques de retard (Solo en 4 jours) et Parades opérationnelles

| Catégorie | Risque identifié | Impact | Probabilité | Parade concrète intégrée au plan |
| :--- | :--- | :--- | :--- | :--- |
| **1. Collecte des données** | **Rareté ou vérification des licences des 50 photos de Fès et des 20 images OOD (zellige, mouqarnas)** + annotation manuelle des 50 messages de test. | Fort (bloque T05 et T09) | Élevée | 1) Script automatisant la requête à l'API officielle **Wikimedia Commons** (catégories monuments de Fès / architecture marocaine) qui récupère directement l'image **et** sa licence libre + auteur dans un CSV.<br>2) Application de la *solution de secours officielle du cahier des charges (p. 2)* : compléter avec d'autres monuments marocains si une sous-classe de Fès manque, sans toucher à l'entraînement.<br>3) Pour les 50 messages de test écrits à la main (T08), outil CLI interactif d'aide à la saisie validant le JSON à la volée (50 exemples rédigés en ~35–40 min). |
| **1. Collecte des données** | **Constitution des ≥ 20 documents fiables sur Fès et des fiches horaires sourcées des 20 lieux.** | Moyen (bloque T06 et T10) | Moyenne | Cibler des sources publiques structurées et accessibles immédiatement (dossiers UNESCO Médina de Fès, portail Ministère de la Culture, articles OpenEdition / Persée / Hespéris-Tamuda en accès libre, notices Archnet/Qantara). Conformément à la p. 2 et `F12`/`PRUD-3`, tout horaire non confirmé par une source officielle datée est explicitement marqué `« à confirmer »` (zéro perte de temps à chercher une donnée introuvable, et cela valide la règle de prudence). |
| **2. Entraînements & GPU** | **Coupure de session ou quota GPU gratuit dépassé sur Google Colab** pendant l'entraînement des 2 modèles Vision (10 235 images) et du QLoRA (1–3B). | Très fort (perte de 3 à 5 h) | Moyenne | 1) Sauvegarde automatique des checkpoints à chaque époque sur Google Drive.<br>2) Redimensionnement optimal (224×224), `mixed precision` (`torch.cuda.amp`) et `DataLoader` optimisé : CNN *from scratch* + backbone léger (`ResNet50` / `EfficientNet-B0`) convergent en **< 25 min** chacun sur un GPU T4.<br>3) Pour le fine-tuning (`C5`), choisir `Qwen2.5-1.5B-Instruct` en **QLoRA 4-bit** sur 300 exemples courts : l'entraînement complet (3–5 époques) prend **< 12 min** sur T4.<br>4) Notebook compatible à la fois **Colab** et **Kaggle** (30h GPU gratuit/semaine en secours immédiat). |
| **2. Entraînements & Inférence** | **Dépassement de la contrainte `C8` (< 30 s par réponse complète)** sur machine locale sans gros GPU lors du chaînage de l'agent. | Fort (échec `C8` et démo lente) | Moyenne | 1) Modèle local compact quantifié via Ollama (`qwen2.5:3b` ou `1.5b` en Q4_K_M, très rapide même sur CPU/petit GPU).<br>2) Chargement unique en mémoire (singleton/cache Streamlit `@st.cache_resource`) des modèles Vision, de l'index FAISS et du modèle d'embedding (`C8` exclut explicitement le premier chargement).<br>3) Routage hybride et plafond strict à ≤ 6 appels d'outils (`C7`), visant une latence réelle de 5 à 15 secondes. |
| **3. Rapport & Livrables** | **Sous-estimation du temps de rédaction du rapport de 15 à 20 pages + vidéo 3 min au Jour 4** (fatigue de fin de sprint, 1 pt/jour de pénalité de retard). | Très fort (perte de points directe et pénalité) | Élevée | 1) **Génération incrémentale des preuves** : dès les Jours 1, 2 et 3, les scripts d'évaluation (T05, T07, T09, T12) exportent directement les tableaux Markdown/LaTeX, matrices de confusion et planches Grad-CAM des ≥ 10 erreurs.<br>2) Demi-journée complète sanctuarisée au Jour 4 (T16 : 4h30) uniquement pour la rédaction analytique, la relecture de cohérence des chiffres réels et la capture vidéo de 3 minutes.<br>3) Tenue au fil de l'eau de `AI_USAGE.md` et des inventaires de licences dès la Tâche 01. |
