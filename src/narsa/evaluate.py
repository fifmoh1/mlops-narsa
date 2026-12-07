"""Metriques d'evaluation et baselines de reference.

Regles de fond :

- **Split temporel uniquement.** Aucune validation croisee aleatoire : les annees sont
  des blocs, melanger reviendrait a entrainer sur le futur.
- **Toute metrique est comparee a une baseline.** Un modele qui ne bat pas la
  persistance ("reconduire la valeur de l'annee precedente") n'apporte rien.
- **WMAPE** (erreur absolue ponderee) est la metrique principale : elle est exprimee en
  pourcentage du volume total, insensible aux petites series et robuste aux zeros.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from narsa.features import TARGET

PREDICTION_COLUMN = "prediction"


def regression_metrics(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    """Calcule MAE, RMSE, MAPE et WMAPE."""
    truth = np.asarray(y_true, dtype="float64")
    prediction = np.asarray(y_pred, dtype="float64")
    if truth.shape != prediction.shape:
        raise ValueError("y_true et y_pred n'ont pas la meme forme")

    residuals = truth - prediction
    absolute = np.abs(residuals)

    denominator = np.where(np.abs(truth) > 0, np.abs(truth), 1.0)

    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt((residuals**2).mean())),
        "mape": float((absolute / denominator).mean() * 100),
        "wmape": float(absolute.sum() / np.where(truth.sum() == 0, 1.0, np.abs(truth).sum()) * 100),
        "n": float(truth.size),
        "sum_abs_error": float(absolute.sum()),
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def baseline_persistence(test: pd.DataFrame) -> np.ndarray:
    """Reconduit la valeur de l'annee precedente (le concurrent a battre)."""
    return test["registrations_lag1"].to_numpy(dtype="float64")


def baseline_growth_adjusted(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Persistence corrigee par la croissance moyenne observee en apprentissage.

    Constitue la baseline la plus exigeante : si un modele ne la bat pas, il n'apprend
    rien au-dela d'un taux de croissance global constant.
    """
    growth = (train[TARGET] / train["registrations_lag1"].clip(lower=1) - 1).mean()
    return test["registrations_lag1"].to_numpy(dtype="float64") * (1 + growth)


def baseline_category_mean(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Moyenne d'entrainement par categorie de vehicule."""
    means = train.groupby("category")[TARGET].mean()
    fallback = float(train[TARGET].mean())
    return test["category"].map(means).fillna(fallback).to_numpy(dtype="float64")


def baseline_group_mean(
    train: pd.DataFrame, test: pd.DataFrame, keys: tuple[str, ...] = ("region", "category")
) -> np.ndarray:
    """Moyenne d'entrainement par groupe (region x categorie par defaut)."""
    means = train.groupby(list(keys))[TARGET].mean()
    fallback = float(train[TARGET].mean())
    return (
        test.set_index(list(keys))
        .index.map(means)
        .to_series(index=test.index)
        .fillna(fallback)
        .to_numpy(dtype="float64")
    )


BASELINES: dict[str, Callable[..., np.ndarray]] = {
    "baseline_persistence": baseline_persistence,
    "baseline_growth_adjusted": baseline_growth_adjusted,
    "baseline_category_mean": baseline_category_mean,
    "baseline_region_category_mean": baseline_group_mean,
}


# ---------------------------------------------------------------------------
# Analyse d'erreur
# ---------------------------------------------------------------------------
def error_breakdown(test: pd.DataFrame, prediction: np.ndarray, by: str) -> pd.DataFrame:
    """Agrege l'erreur par groupe (region, categorie, ...) pour l'analyse d'erreur."""
    frame = test[["year", by]].copy()
    frame["truth"] = test[TARGET].to_numpy()
    frame["prediction"] = prediction
    frame["abs_error"] = (frame["truth"] - frame["prediction"]).abs()

    grouped = frame.groupby(by)
    breakdown = pd.DataFrame(
        {
            "n": grouped.size(),
            "truth": grouped["truth"].sum(),
            "prediction": grouped["prediction"].sum(),
            "abs_error": grouped["abs_error"].sum(),
            "mae": grouped["abs_error"].mean(),
        }
    )
    breakdown["bias"] = breakdown["prediction"] - breakdown["truth"]
    breakdown["wmape"] = (
        100 * breakdown["abs_error"] / breakdown["truth"].where(breakdown["truth"] != 0, 1)
    )

    return breakdown.drop(columns=["abs_error"]).sort_values("truth", ascending=False)


def center_level_comparison(
    test: pd.DataFrame, prediction: np.ndarray, baseline: np.ndarray
) -> dict[str, float]:
    """Compare modele et baseline centre par centre.

    WMAPE est dominee par les gros centres. Un modele peut donc perdre en WMAPE global
    tout en etant meilleur sur la majorite des centres : c'est une information
    decisionnelle utile, on la reporte separement.
    """
    frame = test[["center_key"]].copy()
    frame["truth"] = test[TARGET].to_numpy(dtype="float64")
    frame["model"] = np.asarray(prediction, dtype="float64")
    frame["baseline"] = np.asarray(baseline, dtype="float64")
    frame["model_abs_error"] = (frame["truth"] - frame["model"]).abs()
    frame["baseline_abs_error"] = (frame["truth"] - frame["baseline"]).abs()

    grouped = frame.groupby("center_key")
    totals = pd.DataFrame(
        {
            "truth": grouped["truth"].sum(),
            "model_error": grouped["model_abs_error"].sum(),
            "baseline_error": grouped["baseline_abs_error"].sum(),
        }
    )
    totals = totals[totals["truth"] > 0]
    model_wmape = 100 * totals["model_error"] / totals["truth"]
    baseline_wmape = 100 * totals["baseline_error"] / totals["truth"]

    return {
        "centers_evaluated": float(len(totals)),
        "median_center_wmape_model": float(model_wmape.median()),
        "median_center_wmape_baseline": float(baseline_wmape.median()),
        "share_centers_beaten": float((model_wmape < baseline_wmape).mean()),
    }
