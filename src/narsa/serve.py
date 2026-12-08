"""API de service + interface web responsive.

Trois responsabilites dans un seul artefact deployable :

1. **Servir le modele** : chargement du champion depuis le registre MLflow (alias
   ``champion``), prevision avec intervalle calibration et detection d'anomalies.
2. **Servir l'interface** : une SPA mobile-first (`templates/`, `static/`) qui consomme
   les memes endpoints que n'importe quel client — elle prouve donc que le modele est
   reellement servi, et non code en dur.
3. **Rester degradeable** : si le registre est injoignable, l'API bascule sur le modele
   de persistance et le signale explicitement (`model_source`).
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from narsa import __version__
from narsa.calibration import load_calibration
from narsa.clean import CATEGORIES
from narsa.config import DATA_CURATED, MODEL_NAME, PROJECT_ROOT, mlflow_tracking_uri
from narsa.features import design_matrix
from narsa.inference import build_inference_rows

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
REPORTS_DIR = PROJECT_ROOT / "reports"

CATEGORY_LABELS = {
    "voitures_tourisme": "Voitures de tourisme",
    "vehicules_utilitaires": "Véhicules utilitaires",
    "motocyclettes": "Motocyclettes",
}

_state: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Chargement des ressources
# ---------------------------------------------------------------------------
def _load_tables() -> dict[str, pd.DataFrame]:
    return {
        "panel": pd.read_parquet(DATA_CURATED / "panel.parquet"),
        "licenses": pd.read_parquet(DATA_CURATED / "licenses.parquet"),
        "fleet": pd.read_parquet(DATA_CURATED / "fleet_national.parquet"),
    }


def _load_champion() -> dict[str, Any]:
    """Charge le modele promu. Repli explicite sur la persistance si echec."""
    try:
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri(mlflow_tracking_uri())
        client = mlflow.tracking.MlflowClient()
        version = client.get_model_version_by_alias(MODEL_NAME, "champion")
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
        logger.info("champion charge : %s v%s", MODEL_NAME, version.version)
        return {
            "model": model,
            "source": "registry",
            "version": str(version.version),
            "alias": "champion",
        }
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        logger.warning("registre indisponible (%s) : repli sur la persistance", exc)
        return {"model": None, "source": "fallback-persistence", "version": None, "alias": None}


def _load_training_report() -> dict[str, Any]:
    path = REPORTS_DIR / "training_report.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _load_anomalies() -> list[dict[str, Any]]:
    path = REPORTS_DIR / "anomalies_2023.csv"
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    return json.loads(frame.to_json(orient="records"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Charge les donnees et le modele une seule fois au demarrage."""
    _state["tables"] = _load_tables()
    _state["champion"] = _load_champion()
    _state["calibration"] = load_calibration()
    _state["report"] = _load_training_report()
    _state["anomalies"] = _load_anomalies()
    _state["years"] = sorted(int(y) for y in _state["tables"]["panel"]["year"].unique())
    _state["forecast_years"] = sorted({y + 1 for y in _state["years"]})
    logger.info("API prete : annees observees %s", _state["years"])
    yield
    _state.clear()


app = FastAPI(
    title="narsa-registrations API",
    version=__version__,
    description=(
        "Prevision des immatriculations de vehicules par centre et par categorie, "
        "avec intervalle de prediction et detection d'anomalies. "
        "Donnees ouvertes NARSA / data.gov.ma."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    """Sonde de sante (Docker, Airflow)."""
    champion = _state.get("champion", {})
    return {
        "status": "ok",
        "version": __version__,
        "model_name": MODEL_NAME,
        "model_loaded": champion.get("model") is not None,
        "model_source": champion.get("source"),
        "model_version": champion.get("version"),
    }


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    """Referentiels necessaires a l'interface (centres, regions, categories, annees)."""
    panel = _state["tables"]["panel"]
    centers = (
        panel.drop_duplicates(subset=["center_key"])[["center_key", "center", "region"]]
        .sort_values("center")
        .to_dict(orient="records")
    )
    return {
        "years": _state["years"],
        "forecast_years": _state["forecast_years"],
        "centers": centers,
        "regions": sorted(panel["region"].unique().tolist()),
        "categories": [
            {"key": key, "label": CATEGORY_LABELS.get(key, key)} for key in sorted(CATEGORIES)
        ],
    }


@app.get("/api/model")
def model_info() -> dict[str, Any]:
    """Informations de service : version chargee, metriques, calibration."""
    champion = _state["champion"]
    report = _state["report"]
    calibration = _state["calibration"]
    return {
        "registered_name": MODEL_NAME,
        "loaded_version": champion.get("version"),
        "source": champion.get("source"),
        "alias": champion.get("alias"),
        "champion": report.get("champion"),
        "champion_is_baseline": report.get("champion_is_baseline"),
        "test_year": report.get("test_year"),
        "wmape": report.get("champion_wmape"),
        "baseline_wmape": report.get("best_baseline_wmape")
        or report.get("baselines", {}).get("baseline_persistence", {}).get("wmape"),
        "median_relative_error_pct": calibration.get("median_relative_error_pct"),
        "coverage": calibration.get("empirical_coverage"),
        "calibration_n": calibration.get("n_calibration") or calibration.get("n"),
        "calibration_source": calibration.get("calibration_source"),
        "method": calibration.get("method"),
    }


def _forecast_frame(year: int) -> pd.DataFrame:
    """Construit les predictions (avec intervalle) pour une annee cible."""
    tables = _state["tables"]
    frame = build_inference_rows(tables["panel"], tables["licenses"], tables["fleet"], year)
    matrix = design_matrix(frame)

    model = _state["champion"].get("model")
    if model is None:
        ratio = np.ones(len(frame))
    else:
        # Aligner les colonnes sur celles vues a l'entrainement
        expected = getattr(model, "feature_names_in_", None)
        if expected is not None:
            matrix = matrix.reindex(columns=list(expected), fill_value=0.0)
        ratio = np.asarray(model.predict(matrix), dtype="float64")

    lam = float(_state["report"].get("champion_lambda", 1.0) or 1.0)
    ratio = 1.0 + lam * (ratio - 1.0)

    frame["prediction"] = np.clip(frame["registrations_lag1"].to_numpy() * ratio, 0, None)
    intervals = _state["calibration"].get("intervals", {})
    reference = frame["registrations_lag1"].abs().clip(lower=1)
    for level, bounds in intervals.items():
        half_width = float(bounds.get("half_width_ratio", 0.5)) * reference
        frame[f"low_{level}"] = np.clip(frame["prediction"] - half_width, 0, None)
        frame[f"high_{level}"] = frame["prediction"] + half_width
    return frame


@app.get("/api/forecast")
def forecast(
    year: int = Query(..., description="Annee cible (ex. 2024)"),
    region: str | None = None,
    center: str | None = None,
) -> dict[str, Any]:
    """Previsions par centre et categorie pour une annee cible."""
    if year not in _state["forecast_years"] and year not in _state["years"]:
        available = _state["forecast_years"] + _state["years"]
        raise HTTPException(
            status_code=400,
            detail=f"Annee non couverte. Disponibles : {available}",
        )

    frame = _forecast_frame(year)
    if region:
        frame = frame[frame["region"] == region]
    if center:
        frame = frame[frame["center_key"] == center]

    columns = [
        "center",
        "center_key",
        "region",
        "category",
        "prediction",
        "low_80",
        "high_80",
        "low_95",
        "high_95",
        "registrations_lag1",
    ]
    available = [column for column in columns if column in frame.columns]
    return {
        "year": year,
        "count": int(len(frame)),
        "total_prediction": float(frame["prediction"].sum()),
        "rows": json.loads(frame[available].to_json(orient="records")),
    }


@app.get("/api/series")
def series() -> dict[str, Any]:
    """Serie annuelle observee par categorie + prevision pour l'annee suivante."""
    panel = _state["tables"]["panel"]
    observed = (
        panel.pivot_table(index="year", columns="category", values="registrations", aggfunc="sum")
        .fillna(0)
        .astype(int)
    )
    next_year = max(_state["forecast_years"])
    predicted = _forecast_frame(next_year).groupby("category")["prediction"].sum()

    return {
        "years": [int(year) for year in observed.index],
        "observed": {
            str(column): [int(v) for v in observed[column]] for column in observed.columns
        },
        "forecast_year": next_year,
        "forecast": {str(key): float(value) for key, value in predicted.items()},
        "categories": CATEGORY_LABELS,
    }


def _evaluated_count() -> int | None:
    """Nombre d'observations sur lesquelles la calibration a ete mesuree."""
    calibration = _state.get("calibration", {})
    value = calibration.get("n_calibration") or calibration.get("n")
    return int(value) if value is not None else None


@app.get("/api/anomalies")
def anomalies(limit: int = 50) -> dict[str, Any]:
    """Centres dont la valeur observee sort de l'intervalle calibre (annee de test)."""
    items = _state.get("anomalies", [])
    return {
        "count": len(items),
        "evaluated": _evaluated_count(),
        "items": items[:limit],
    }


@app.get("/api/top-centers")
def top_centers(year: int | None = None, limit: int = 8) -> dict[str, Any]:
    """Principaux centres (immatriculations observees ou prevues)."""
    panel = _state["tables"]["panel"]
    target_year = year or max(_state["years"])
    if target_year in _state["years"]:
        frame = panel[panel["year"] == target_year]
        grouped = frame.groupby(["center", "region"])["registrations"].sum()
    else:
        frame = _forecast_frame(target_year)
        grouped = frame.groupby(["center", "region"])["prediction"].sum()

    top = grouped.sort_values(ascending=False).head(limit)
    return {
        "year": target_year,
        "items": [
            {"center": center, "region": region, "value": float(value)}
            for (center, region), value in top.items()
        ],
    }


# ---------------------------------------------------------------------------
# Interface web
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(TEMPLATES_DIR / "index.html")


@app.get("/favicon.svg", include_in_schema=False)
def favicon() -> JSONResponse:
    return JSONResponse({"detail": "not found"}, status_code=404)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
