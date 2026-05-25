.PHONY: help install setup db train dashboard test lint clean

help:
	@echo ""
	@echo "Thumalien v2 — Commandes disponibles :"
	@echo "  make install     Installer les dépendances"
	@echo "  make setup       Installation + modèles spaCy + DB"
	@echo "  make db          Initialiser PostgreSQL"
	@echo "  make train       Entraîner le modèle (dataset exemple)"
	@echo "  make run         Lancer le pipeline"
	@echo "  make dashboard   Démarrer le dashboard"
	@echo "  make test        Lancer les tests"
	@echo "  make lint        Vérifier le code"
	@echo "  make clean       Nettoyer les fichiers temporaires"
	@echo ""

install:
	pip install -r requirements.txt

setup: install
	python -m spacy download fr_core_news_sm
	python -m spacy download en_core_web_sm
	python -c "import nltk; [nltk.download(r, quiet=True) for r in ['stopwords','punkt']]"
	cp -n .env.example .env || true
	python -m src.cli db-init

db:
	python -m src.cli db-init

train:
	python -m src.cli train --example

run:
	python -m src.cli run "fake news" --lang fr --limit 50

dashboard:
	streamlit run src/dashboard/app.py

test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=src --cov-report=html

lint:
	ruff check src/ tests/

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
