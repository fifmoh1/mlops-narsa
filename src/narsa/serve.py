"""API de service (FastAPI).

Jour 1 : squelette + endpoint de sante.
Jour 9 : chargement du modele promu en "Production" dans le registre MLflow
         et endpoint /predict.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI

from narsa import __version__
from narsa.config import MODEL_NAME

logger = logging.getLogger(__name__)

app = FastAPI(
    title="narsa-registrations API",
    version=__version__,
    description=(
        "Prevision des immatriculations de vehicules par province et par categorie "
        "(donnees ouvertes NARSA / data.gov.ma)."
    ),
)

_state: dict[str, Any] = {"model": None, "model_version": None}


@app.get("/health")
def health() -> dict[str, Any]:
    """Sonde de sante (utilisee par Docker / Airflow)."""
    return {
        "status": "ok",
        "version": __version__,
        "model_name": MODEL_NAME,
        "model_loaded": _state["model"] is not None,
        "model_version": _state["model_version"],
    }


@app.get("/")
def root() -> dict[str, str]:
    """Point d'entree : renvoie la documentation interactive."""
    return {"message": "Voir /docs pour la documentation de l'API."}
