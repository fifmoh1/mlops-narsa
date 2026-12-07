"""Tests de structure du DAG Airflow.

Airflow n'est pas installe dans l'environnement de developpement (il vit dans son image
Docker) : on verifie donc la structure du fichier sans l'importer.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

DAG_PATH = Path(__file__).resolve().parents[1] / "dags" / "narsa_pipeline.py"
EXPECTED_TASKS = ["ingest", "clean", "validate", "eda", "train"]


@pytest.fixture(scope="module")
def source() -> str:
    return DAG_PATH.read_text()


def test_le_fichier_est_un_python_valide(source: str) -> None:
    ast.parse(source)


def test_dag_id_present(source: str) -> None:
    assert 'dag_id="narsa_pipeline"' in source


def test_toutes_les_etapes_sont_declarees(source: str) -> None:
    for task in EXPECTED_TASKS:
        assert f'"{task}"' in source, f"tache manquante : {task}"


def test_chaine_de_dependances_complete(source: str) -> None:
    assert "ingest >> clean >> validate >> eda >> train" in source


def test_les_modules_appeles_existent() -> None:
    """Chaque tache doit appeler un module reellement present dans src/narsa."""
    src_dir = DAG_PATH.parents[1] / "src" / "narsa"
    for task in EXPECTED_TASKS:
        assert (src_dir / f"{task}.py").exists(), f"module manquant : narsa/{task}.py"


def test_planification_et_pas_de_backfill(source: str) -> None:
    assert 'schedule="@monthly"' in source
    assert "catchup=False" in source
