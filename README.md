# FèsGuide — Guide Architectural, Historique & Agentique de Fès

Projet d'ingénierie IA combinant **Vision par ordinateur (PyTorch + Grad-CAM + détection de doute OOD)**, **RAG historique sourcé**, **Fine-tuning QLoRA (LLM 1.5B)** et **Agent LLM multi-outils** pour l'exploration patrimoniale de la médina de Fès.

## Services utilisés (Contrainte C1 : 100 % gratuits)

| Composant | Outil / Service | Coût |
| :--- | :--- | :--- |
| Framework Deep Learning Vision | PyTorch & Torchvision (local / Colab T4 gratuit) | Gratuit (Open-source) |
| Entraînement GPU | Google Colab (GPU T4 gratuit) / Kaggle (secours) | Gratuit |
| Fine-tuning Extraction | Hugging Face `transformers` + `peft` (QLoRA) sur `Qwen2.5-1.5B-Instruct` | Gratuit (Open-source) |
| Recherche Vectorielle & Embeddings | `FAISS` local + `intfloat/multilingual-e5-small` | Gratuit (Open-source) |
| Serveur LLM Agent & RAG | `Ollama` local (`qwen2.5:3b`) | Gratuit (Local) |
| Protection Vie Privée (Visages) | OpenCV Haar Cascade local (aucun appel cloud, zéro GPS) | Gratuit (Local) |
| Interface Web & Export PDF | `Gradio` + `fpdf2` | Gratuit (Open-source) |

## Installation rapide en ≤ 5 commandes (Contrainte C9)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```
*(La 5e commande `python -m src.app.main` lancera l'interface Web Gradio à la Tâche 13.)*
