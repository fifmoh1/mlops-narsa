"""Calibration des intervalles de prediction et detection d'anomalies.

Pourquoi des intervalles (ADR 0006)
-----------------------------------
Sur les deux cibles testees, la persistance bat tous les modeles appris. Une prevision
ponctuelle n'apporte donc pas de valeur : elle redit l'annee precedente.

En revanche, **savoir si une valeur observee est dans la norme** est une question que la
persistance ne tranche pas. On calibre donc des intervalles a partir des erreurs relatives
observees sur l'annee de test, puis on signale les centres qui sortent de la bande.

Honneeteté methodologique
-------------------------
- Les quantiles sont **empiriques**, pas gaussiens : aucune hypothese de normalite.
- Ils sont estimes sur ~225 observations : les bandes sont donc approximatives, et cela
  est ecrit noir sur blanc dans le rapport et dans l'interface.
- La **couverture** est mesuree, pas supposee : on verifie quelle proportion des
  observations tombe effectivement dans l'intervalle annonce.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from narsa.config import PROJECT_ROOT
from narsa.features import TARGET

logger = logging.getLogger(__name__)

CALIBRATION_PATH = PROJECT_ROOT / "reports" / "calibration.json"

#: Niveaux d'intervalle reportes (centraux).
INTERVAL_LEVELS: tuple[float, ...] = (0.80, 0.95)


def relative_residuals(
    truth: np.ndarray, prediction: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Erreurs relatives, rapportees a l'echelle du centre (pas a la valeur predite).

    Diviser par la valeur de reference (annee precedente) plutot que par la prediction
    evite d'exploser quand le modele predit proche de zero.
    """
    scale = np.where(np.abs(reference) > 0, np.abs(reference), 1.0)
    return (truth - prediction) / scale


def calibrate(
    test: pd.DataFrame,
    prediction: np.ndarray,
    model_name: str,
    target: str = TARGET,
) -> dict[str, Any]:
    """Estime les quantiles d'erreur relative et mesure la couverture empirique."""
    truth = test[target].to_numpy(dtype="float64")
    reference = test["registrations_lag1"].to_numpy(dtype="float64")
    residuals = relative_residuals(truth, prediction, reference)

    quantiles: dict[str, dict[str, float]] = {}
    coverage: dict[str, float] = {}
    for level in INTERVAL_LEVELS:
        low_q = (1 - level) / 2
        high_q = 1 - low_q
        low, high = np.quantile(residuals, [low_q, high_q])
        key = f"{int(level * 100)}"
        quantiles[key] = {"low": round(float(low), 4), "high": round(float(high), 4)}
        inside = (residuals >= low) & (residuals <= high)
        coverage[key] = round(float(inside.mean()), 3)

    per_category: dict[str, dict[str, float]] = {}
    for category, group in test.groupby("category"):
        positions = test.index.get_indexer(group.index)
        group_residuals = residuals[positions]
        low, high = np.quantile(group_residuals, [0.025, 0.975])
        per_category[str(category)] = {"low": round(float(low), 4), "high": round(float(high), 4)}

    logger.info(
        "calibration : mediane erreur=%+.1f%% | couverture 80%%=%.0f%% | couverture 95%%=%.0f%%",
        100 * float(np.median(residuals)),
        100 * coverage["80"],
        100 * coverage["95"],
    )

    return {
        "model_name": model_name,
        "target": target,
        "n": int(len(residuals)),
        "median_relative_error_pct": round(100 * float(np.median(residuals)), 2),
        "intervals": quantiles,
        "empirical_coverage": coverage,
        "per_category_95": per_category,
        "method": (
            "quantiles empiriques de l'erreur relative (observee - predite) / valeur de "
            "reference, estimes sur l'annee de test. Aucune hypothese de normalite."
        ),
    }


def detect_anomalies(
    test: pd.DataFrame,
    prediction: np.ndarray,
    interval: dict[str, float],
    target: str = TARGET,
) -> pd.DataFrame:
    """Signale les observations hors de l'intervalle calibre."""
    frame = test[["center", "center_key", "region", "category", "year"]].copy()
    frame["reference"] = test["registrations_lag1"].to_numpy(dtype="float64")
    frame["observed"] = test[target].to_numpy(dtype="float64")
    frame["prediction"] = np.asarray(prediction, dtype="float64")
    half_width = float(interval["half_width_ratio"]) * frame["reference"].abs().clip(lower=1)
    frame["low"] = (frame["prediction"] - half_width).clip(lower=0)
    frame["high"] = frame["prediction"] + half_width
    frame["deviation_pct"] = np.where(
        frame["prediction"] > 0,
        100 * (frame["observed"] - frame["prediction"]) / frame["prediction"],
        np.nan,
    )

    outside = (frame["observed"] < frame["low"]) | (frame["observed"] > frame["high"])
    anomalies = frame[outside].drop(columns=["reference"]).copy()
    anomalies["direction"] = np.where(
        anomalies["observed"] > anomalies["prediction"], "above", "below"
    )
    return anomalies.sort_values("deviation_pct", key=lambda series: series.abs(), ascending=False)


def write_calibration(payload: dict[str, Any], path: Path | None = None) -> Path:
    """Ecrit le fichier de calibration consomme par l'API."""
    destination = path or CALIBRATION_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return destination


def load_calibration(path: Path | None = None) -> dict[str, Any]:
    """Charge la calibration (repli sur des bornes prudentes si absente)."""
    source = path or CALIBRATION_PATH
    if not source.exists():
        logger.warning("calibration absente (%s) : bornes par defaut appliquees", source)
        return {
            "intervals": {"80": {"half_width_ratio": 0.30}, "95": {"half_width_ratio": 0.50}},
            "empirical_coverage": {},
            "n": 0,
            "model_name": None,
            "method": "bornes par defaut (calibration non disponible)",
        }
    return json.loads(source.read_text())


# ---------------------------------------------------------------------------
# Conformal prediction (split / cross-conformal)
# ---------------------------------------------------------------------------
def normalized_scores(
    truth: np.ndarray, prediction: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Scores conformes normalises : |erreur| / echelle du centre.

    La normalisation par la taille du centre produit des intervalles **proportionnels**
    a l'ordre de grandeur : etroit sur un petit centre, large sur Casablanca. Un score
    absolu donnerait la meme largeur partout, ce qui serait absurde ici.
    """
    scale = np.where(np.abs(reference) > 0, np.abs(reference), 1.0)
    return (
        np.abs(np.asarray(truth, dtype="float64") - np.asarray(prediction, dtype="float64")) / scale
    )


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Quantile conforme avec correction de petit echantillon.

    On prend le quantile d'ordre ``ceil((n+1) * level) / n`` (Vovk et al.), et non le
    quantile empirique brut : c'est ce qui donne la garantie de couverture finie.
    """
    values = np.sort(np.asarray(scores, dtype="float64"))
    n = len(values)
    if n == 0:
        raise ValueError("aucun score de calibration")
    rank = int(np.ceil((n + 1) * level))
    rank = min(max(rank, 1), n)
    return float(values[rank - 1])


def conformal_intervals(
    prediction: np.ndarray,
    reference: np.ndarray,
    scores: np.ndarray,
    level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Intervalles conformes normalises autour de la prediction."""
    quantile = conformal_quantile(scores, level)
    scale = np.where(np.abs(reference) > 0, np.abs(reference), 1.0)
    half_width = quantile * scale
    prediction = np.asarray(prediction, dtype="float64")
    return np.clip(prediction - half_width, 0, None), prediction + half_width


def evaluate_coverage(truth: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    """Couverture empirique d'un intervalle."""
    truth = np.asarray(truth, dtype="float64")
    return float(((truth >= low) & (truth <= high)).mean())
