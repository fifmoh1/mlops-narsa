"""DAG Airflow : pipeline MLOps NARSA.

Enchaine les etapes du projet, chacune etant le meme module Python que celui utilise par
DVC (`dvc.yaml`). Airflow apporte la **planification** et la **tracabilite d'execution**
(historique des runs, relances, alertes) ; DVC garantit que chaque etape est reproductible
et mise en cache.

Planification mensuelle : la NARSA publie ses classeurs une fois par an, mais une
verification mensuelle detecte une nouvelle publication sans intervention manuelle.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

#: Racine du projet dans le conteneur Airflow (voir docker-compose.yml).
PROJECT_DIR = "/opt/project"

default_args = {
    "owner": "mlops-narsa",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

dag_env = {
    "PYTHONPATH": f"{PROJECT_DIR}/src",
    "PROJECT_ROOT": PROJECT_DIR,
    "MLFLOW_TRACKING_URI": "http://mlflow:5000",
}


def bash(task_id: str, module: str, doc: str) -> BashOperator:
    """Fabrique une tache qui execute un module du projet."""
    return BashOperator(
        task_id=task_id,
        bash_command=f"cd {PROJECT_DIR} && python -m narsa.{module}",
        env=dag_env,
        append_env=True,
        doc_md=doc,
    )


with DAG(
    dag_id="narsa_pipeline",
    description="Ingestion, nettoyage, validation, EDA et entrainement (NARSA / data.gov.ma)",
    schedule="@monthly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["narsa", "mlops", "data.gov.ma"],
    doc_md=__doc__,
) as dag:
    ingest = bash(
        "ingest",
        "ingest",
        """
        ### Ingestion
        Interroge l'API CKAN de data.gov.ma, telecharge les classeurs NARSA et extrait
        chaque feuille utile en parquet brut.

        *Echec typique :* portail indisponible -> la tache est relancee 2 fois.
        """,
    )

    clean = bash(
        "clean",
        "clean",
        """
        ### Nettoyage
        Decode les en-tetes bilingues, herite la region des centres et produit le panel
        `centre x categorie x annee`.
        """,
    )

    validate = bash(
        "validate",
        "validate",
        """
        ### Validation
        Schemas Pandera + controles metier. **Barriere de qualite** : si un controle
        echoue, le DAG s'arrete et aucun modele n'est reentraine.
        """,
    )

    eda = bash(
        "eda",
        "eda",
        """
        ### Analyse exploratoire
        Regenere les figures et la note de synthese a partir des donnees curees.
        """,
    )

    train = bash(
        "train",
        "train",
        """
        ### Entrainement
        Compare baselines et modeles, journalise dans MLflow et enregistre le champion.
        """,
    )

    ingest >> clean >> validate >> eda >> train
