# 🛡️ Thumalien v2 — Détection de Fake News sur Bluesky

> **Mastère Big Data & IA — SUP DE VINCI 2025/2026**
> Pipeline NLP & IA multilingue (FR/EN) pour détecter la désinformation sur Bluesky.

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)](https://streamlit.io)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-blue)](https://postgresql.org)
[![CI](https://github.com/votre-org/thumalien/actions/workflows/ci.yml/badge.svg)](https://github.com/votre-org/thumalien/actions)

---

## 🚀 Démarrage rapide

```bash
# 1. Cloner
git clone https://github.com/votre-org/thumalien.git
cd thumalien

# 2. Configurer
cp .env.example .env
# Éditer .env avec vos credentials Bluesky et PostgreSQL

# 3. Installer
make setup

# 4. Démarrer PostgreSQL
docker-compose up postgres -d

# 5. Initialiser la DB
make db

# 6. Entraîner le modèle
make train

# 7. Lancer le pipeline
make run

# 8. Dashboard
make dashboard
# → http://localhost:8501
```

---

## 🏗️ Architecture

```
Pipeline Thumalien v2
─────────────────────
Collecte Bluesky (ATProto)
    ↓
Prétraitement NLP (spaCy FR/EN)
    ↓
Classification (DistilBERT multilingual)
    ↓  Score crédibilité [0,1] + label (fiable/douteux/fake)
Analyse émotionnelle (Transformer + VADER)
    ↓  7 émotions + vader_compound
Explicabilité (Attention + Signaux linguistiques)
    ↓  Top tokens + signaux suspects + résumé
PostgreSQL (persistance)
    ↓
Dashboard Streamlit (5 pages premium)
```

---

## 📁 Structure

```
thumalien/
├── config.py                    ← Configuration pydantic-settings
├── requirements.txt
├── Makefile
├── docker-compose.yml
├── src/
│   ├── collector/               ← API Bluesky (retry tenacity)
│   ├── preprocessing/           ← Pipeline NLP FR/EN
│   ├── models/
│   │   ├── fake_news_detector.py ← DistilBERT 3 labels + score continu
│   │   └── emotion_analyzer.py  ← Transformer + VADER
│   ├── explainability/          ← Attention weights + signaux
│   ├── monitoring/              ← CodeCarbon Green IT
│   ├── database/                ← SQLAlchemy ORM + repositories
│   ├── training/                ← Fine-tuning HuggingFace Trainer
│   ├── dashboard/               ← Streamlit premium dark theme
│   └── cli.py                   ← CLI Typer + Rich
└── tests/                       ← 40+ tests pytest
```

---

## 💻 CLI

```bash
# Pipeline complet
python -m src.cli run "fake news" --lang fr --limit 50

# Analyse unique
python -m src.cli analyze "URGENT !!! Le gouvernement cache la vérité !!!"

# Fine-tuning
python -m src.cli train --example          # Dataset d'exemple
python -m src.cli train --data data/labeled.json  # Vos données

# Évaluation
python -m src.cli evaluate data/test.json --output data/eval_report.json

# DB
python -m src.cli db-init

# Dashboard
python -m src.cli dashboard --port 8501
```

---

## 📊 Améliorations v2 vs v1

| Fonctionnalité | v1 | v2 |
|---|---|---|
| Labels classification | 2 (fake/réel) | **3 (fiable/douteux/fake)** |
| Score crédibilité | Binaire | **Continu [0,1]** |
| Retry API | Manuel | **Tenacity (backoff expo)** |
| Config | .env brut | **Pydantic-settings validé** |
| ORM | psycopg2 direct | **SQLAlchemy + Repository pattern** |
| CLI | argparse basique | **Typer + Rich (auto-complétion)** |
| Tests | ~20 | **40+** |
| Dashboard | Pages séparées | **Single-file + radio sidebar** |
| VADER | Non | **Intégré dans EmotionAnalyzer** |
| Explicabilité | Basique | **Attention + signaux linguistiques** |

---

## ⚡ Green IT

Choix éco-responsables :
- **DistilBERT** (2× moins énergivore que BERT)
- **Inférence CPU** (mix énergétique français)
- **Cache PostgreSQL** (zéro recalcul)
- **CodeCarbon** sur chaque opération du pipeline

---

## 👥 Équipe — SUP DE VINCI 2025/2026

| Rôle | Responsabilités |
|------|-----------------|
| Data Engineer | Collecte ATProto, ETL, PostgreSQL |
| Data Scientist | Modèles NLP, classification, métriques |
| Analyste IA | Émotions, explicabilité, dashboard |
| Green IT / QA | CodeCarbon, tests, qualité code |
