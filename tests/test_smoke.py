"""Tests de fumee : l'environnement et le squelette sont-ils sains ?"""

from __future__ import annotations

import narsa
from narsa import config


def test_version_present() -> None:
    assert narsa.__version__


def test_chemins_configures() -> None:
    assert config.PANEL_PATH.name == "panel.parquet"
    assert config.CKAN_BASE.startswith("https://")


def test_datasets_narsa_attendus() -> None:
    assert len(config.NARSA_DATASETS) == 3
    assert set(config.NARSA_DATASETS.values()) == {
        "narsa_2021.xlsx",
        "narsa_2022.xlsx",
        "narsa_2023.xlsx",
    }


def test_split_temporel_coherent() -> None:
    assert config.TRAIN_MAX_YEAR < config.VALID_YEAR < config.TEST_YEAR


def test_api_health() -> None:
    from fastapi.testclient import TestClient

    from narsa.serve import app

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
