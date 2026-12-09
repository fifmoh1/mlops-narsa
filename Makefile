.DEFAULT_GOAL := help
SHELL := /bin/bash

UV      ?= uv
BREW_LIB ?= /opt/homebrew/lib
COMPOSE ?= docker compose

.PHONY: help setup env data soutenance figures rapport eda repro train train-dry test lint format ci up down logs mlflow clean

help: ## Affiche cette aide
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup: env data ## Installation complete (env + donnees)

env: ## Cree l'environnement Python et installe les dependances
	$(UV) sync --all-groups
	$(UV) run pre-commit install --install-hooks

data: ## Ingestion + nettoyage + validation des donnees
	$(UV) run dvc pull
	$(UV) run dvc repro data/curated/panel.parquet

repro: ## Pipeline complet (dvc repro)
	$(UV) run dvc repro

soutenance: ## Regenere le support de soutenance depuis les artefacts mesures
	$(UV) run python tools/build_soutenance.py

figures: ## Regenere les figures SVG du rapport
	$(UV) run python tools/build_rapport_figures.py

rapport: figures ## Regenere le rapport PDF (figures + mise en page A4)
	DYLD_FALLBACK_LIBRARY_PATH=$(BREW_LIB) $(UV) run python tools/build_rapport_pdf.py

eda: ## Analyse exploratoire (figures + synthese FR dans reports/)
	$(UV) run python -m narsa.eda

train: ## Entrainement + evaluation (MLflow)
	$(UV) run python -m narsa.train

train-dry: ## Entrainement sans journalisation MLflow (verification rapide)
	$(UV) run python -m narsa.train --dry-run

test: ## Tests unitaires
	$(UV) run pytest tests -q

lint: ## Analyse statique (ruff + mypy)
	$(UV) run ruff check src tests dags
	$(UV) run ruff format --check src tests dags
	$(UV) run mypy src

format: ## Auto-correction du style
	$(UV) run ruff check --fix src tests dags
	$(UV) run ruff format src tests dags

ci: lint test ## Gate CI locale : lint + tests + verification DVC + build Docker
	@$(UV) run dvc status > /tmp/narsa_dvc_status.txt 2>&1 || true
	@grep -q "up to date" /tmp/narsa_dvc_status.txt || \
		(echo "Pipeline DVC non a jour -> lancez 'make repro'" && cat /tmp/narsa_dvc_status.txt && exit 1)
	@echo "Pipeline DVC a jour."
	$(COMPOSE) build api

up: ## Demarre MLflow + Airflow + API
	$(COMPOSE) up -d --build
	@echo "MLflow   -> http://localhost:5000"
	@echo "Airflow  -> http://localhost:8080 (admin/admin)"
	@echo "API      -> http://localhost:8000/docs"

down: ## Arrete la stack
	$(COMPOSE) down

logs: ## Logs de la stack
	$(COMPOSE) logs -f --tail=100

mlflow: ## Serveur MLflow seul (sans Docker)
	$(UV) run mlflow server --backend-store-uri sqlite:///mlflow.db \
		--default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000

clean: ## Nettoie les artefacts locaux (ne touche pas aux donnees DVC)
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
