"""Entrainement du modele secondaire : permis de conduire delivres par centre d'examen.

Pourquoi une deuxieme cible (ADR 0006)
-------------------------------------
Sur les immatriculations, une seule annee d'apprentissage (2022) ne permet a aucun modele
de battre la persistance. Les permis de conduire beneficient d'un historique plus long
(2020-2023, grace aux colonnes-annees superposees des classeurs) : trois annees
predictibles, et un ``lag2`` reellement renseigne pendant l'entrainement.

La methodologie est identique a `narsa.train` : cible en **ratio**, retrecissement vers la
persistance, hyperparametres choisis par validation croisee groupee par region, et la
persistance elle-meme figure parmi les candidats.

Usage :
    python -m narsa.train_licenses
"""

from __future__ import annotations

import logging
from typing import Any

import mlflow
import mlflow.sklearn
import mlflow.tracking
import numpy as np
import pandas as pd

from narsa.config import DATA_CURATED, mlflow_tracking_uri
from narsa.evaluate import regression_metrics
from narsa.train import (
    RATIO_TARGET,
    build_lightgbm,
    build_persistence_ratio,
    build_ridge,
    select_alpha_and_lambda,
)

logger = logging.getLogger(__name__)

TARGET = "licenses"
MODEL_NAME = "narsa-licenses"
TEST_YEAR = 2023

NUMERIC = (
    "licenses_lag1",
    "licenses_lag2",
    "licenses_growth_lag1",
    "center_total_lag1",
)


def build_license_features(licenses: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Construit les variables du modele permis, sans fuite temporelle."""
    frame = licenses.sort_values(["center_key", "year"]).copy()
    grouped = frame.groupby("center_key")["licenses"]

    frame["licenses_lag1"] = grouped.shift(1)
    frame["licenses_lag2"] = grouped.shift(2)
    frame["licenses_growth_lag1"] = frame["licenses_lag1"] / frame["licenses_lag2"] - 1
    frame["center_total_lag1"] = frame["licenses_lag1"]

    region_map = (
        panel.drop_duplicates(subset=["center_key"])[["center_key", "center", "region"]]
        .set_index("center_key")["region"]
        .to_dict()
    )
    frame["region"] = frame["center_key"].map(region_map).fillna("Inconnue")

    frame = frame.dropna(subset=["licenses_lag1"]).reset_index(drop=True)
    for column in NUMERIC:
        frame[column] = frame[column].astype("float64")
    return frame


def _design(frame: pd.DataFrame) -> pd.DataFrame:
    """Matrice de conception : numeriques + region one-hot."""
    numeric = frame[list(NUMERIC)].reset_index(drop=True)
    region = pd.get_dummies(frame["region"], prefix="region", dtype=float).reset_index(drop=True)
    return pd.concat([numeric, region], axis=1)


def run(params: dict[str, Any] | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Entraine, evalue et enregistre le modele permis."""
    panel = pd.read_parquet(DATA_CURATED / "panel.parquet")
    licenses = pd.read_parquet(DATA_CURATED / "licenses.parquet")

    features = build_license_features(licenses, panel)
    features[RATIO_TARGET] = features[TARGET] / features["licenses_lag1"].clip(lower=1)

    train = features[features["year"] < TEST_YEAR]
    test = features[features["year"] == TEST_YEAR]
    if train.empty or test.empty:
        raise ValueError("split impossibles : historique insuffisant")

    logger.info(
        "permis : train=%d lignes (annees %s) | test=%d lignes (%d)",
        len(train),
        sorted(train["year"].unique().tolist()),
        len(test),
        TEST_YEAR,
    )

    # Baseline de persistance, pour comparaison directe
    baseline = test["licenses_lag1"].to_numpy(dtype="float64")
    baseline_metrics = regression_metrics(test[TARGET].to_numpy(), baseline)
    logger.info("baseline persistance : WMAPE=%.2f%%", baseline_metrics["wmape"])

    alphas = [0.1, 1.0, 10.0, 100.0]
    lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
    selection = select_alpha_and_lambda(
        train, alphas, lambdas, design_fn=_design, lag_column="licenses_lag1", target_column=TARGET
    )
    if params is None:
        from narsa.train import load_params

        params = load_params()

    candidates: list[tuple[str, Any, float]] = [
        ("persistence_ratio", build_persistence_ratio(), 1.0),
        ("ridge_ratio", build_ridge(selection["best_alpha"]), selection["best_lambda"]),
        ("lightgbm_ratio", build_lightgbm(params["models"]["lightgbm"]), selection["best_lambda"]),
    ]

    results: list[dict[str, Any]] = []
    if not dry_run:
        mlflow.set_tracking_uri(mlflow_tracking_uri())
        mlflow.set_experiment("narsa-licenses")

    for name, model, lam in candidates:
        train_matrix = _design(train)
        test_matrix = _design(test).reindex(columns=train_matrix.columns, fill_value=0.0)

        model.fit(train_matrix, train[RATIO_TARGET].to_numpy())
        ratio_prediction = 1.0 + lam * (model.predict(test_matrix) - 1.0)
        prediction = np.clip(
            test["licenses_lag1"].to_numpy(dtype="float64") * ratio_prediction, 0, None
        )
        metrics = regression_metrics(test[TARGET].to_numpy(), prediction)
        logger.info("  %-18s WMAPE=%6.2f%%  MAE=%8.2f", name, metrics["wmape"], metrics["mae"])

        run_id = None
        if not dry_run:
            with mlflow.start_run(run_name=f"{name}-{TEST_YEAR}"):
                mlflow.log_params(
                    {
                        "model_family": name,
                        "target": TARGET,
                        "target_mode": "ratio",
                        "lambda_shrinkage": lam,
                        "alpha": selection["best_alpha"],
                        "test_year": TEST_YEAR,
                        "train_rows": len(train),
                        "test_rows": len(test),
                    }
                )
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(model, artifact_path="model")
                active = mlflow.active_run()
                run_id = active.info.run_id if active is not None else None

        results.append({"name": name, "metrics": metrics, "run_id": run_id})

    best = min(results, key=lambda item: item["metrics"]["wmape"])
    report = {
        "target": TARGET,
        "test_year": TEST_YEAR,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "alpha_lambda_selection": selection,
        "baseline_persistence_wmape": round(baseline_metrics["wmape"], 4),
        "models": {item["name"]: item["metrics"] for item in results},
        "champion": best["name"],
        "champion_wmape": round(best["metrics"]["wmape"], 4),
        "champion_beats_persistence": bool(best["metrics"]["wmape"] < baseline_metrics["wmape"]),
        "registered": False,
    }

    if not dry_run and best.get("run_id"):
        registered = mlflow.register_model(f"runs:/{best['run_id']}/model", MODEL_NAME)
        report["registered"] = True
        report["registered_version"] = registered.version
        # Alias stable utilise par l'API : elle resout "champion" et non un numero de version.
        mlflow.tracking.MlflowClient().set_registered_model_alias(
            MODEL_NAME, "champion", registered.version
        )
        logger.info(
            "champion permis enregistre : %s v%s (%s)", MODEL_NAME, registered.version, best["name"]
        )

    logger.info(
        "champion permis : %s (WMAPE=%.2f%% vs persistance %.2f%%)",
        best["name"],
        best["metrics"]["wmape"],
        baseline_metrics["wmape"],
    )
    return report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
