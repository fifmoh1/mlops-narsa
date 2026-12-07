"""Configuration centrale du projet (chemins, constantes, identifiants MLflow)."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_INTERIM = DATA_DIR / "interim"
DATA_CURATED = DATA_DIR / "curated"

CONFIG_DIR = PROJECT_ROOT / "config"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Fichiers attendus par le pipeline
PANEL_PATH = DATA_CURATED / "panel.parquet"
RAW_MANIFEST_PATH = DATA_INTERIM / "ingest_manifest.json"

# ---------------------------------------------------------------------------
# Sources de donnees (data.gov.ma / CKAN)
# ---------------------------------------------------------------------------
CKAN_BASE = "https://data.gov.ma/data/api/3/action"

#: Datasets NARSA utilises par le projet (nom CKAN -> nom de fichier local)
NARSA_DATASETS: dict[str, str] = {
    "statistiques-des-immatriculations-et-permis-de-conduire-delivres-2021": "narsa_2021.xlsx",
    "statistiques-des-immatriculations-et-permis-de-conduire-delivres-2022": "narsa_2022.xlsx",
    "statistiques-des-immatriculations-et-permis-de-conduire-delivres-2023": "narsa_2023.xlsx",
}

#: Annees couvertes par le panel
YEARS: tuple[int, ...] = (2021, 2022, 2023)

# ---------------------------------------------------------------------------
# ML
# ---------------------------------------------------------------------------
EXPERIMENT_NAME = "narsa-registrations"
MODEL_NAME = "narsa-registrations"

TRAIN_MAX_YEAR = 2021
VALID_YEAR = 2022
TEST_YEAR = 2023

TARGET_COL = "registrations"
RANDOM_STATE = 42

#: Categories de vehicules publiees par la NARSA (libelles francais d'origine)
VEHICLE_CATEGORIES: tuple[str, ...] = (
    "Voitures de tourisme",
    "Vehicules utilitaires",
    "Motocyclettes",
)


def mlflow_tracking_uri() -> str:
    """URI de tracking MLflow.

    Par defaut un backend SQLite local : c'est le minimum requis pour que le **registre
    de modeles** fonctionne (le store fichier ne le supporte pas). En Docker, la variable
    d'environnement pointe vers le serveur MLflow.
    """
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
