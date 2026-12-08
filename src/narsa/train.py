"""Entrainement, evaluation et enregistrement des modeles dans MLflow.

Choix de modelisation
---------------------
Avec une seule annee d'apprentissage (2022) et 225 observations, predire **le niveau**
des immatriculations est une impasse : les modeles se comportent moins bien qu'une simple
reconduction de l'annee precedente.

La strategie retenue consiste donc a predire un **ratio de correction** :

    ratio = registrations(t) / registrations(t-1)

puis a reconstruire la prevision par ``registrations(t-1) * ratio_pred``. Le modele part
ainsi *de* la baseline de persistance et n'apprend qu'un ecart. Un ratio predit proche
de 1 redonne exactement la persistance : le modele ne peut pas faire beaucoup plus mal.

Le taux de regularisation du Ridge est choisi par **validation croisee groupee par
region** (`GroupKFold`) a l'interieur de l'annee d'apprentissage : aucune information de
l'annee de test n'est utilisee, y compris pour le reglage.

Usage :
    python -m narsa.train              # run complet avec MLflow
    python -m narsa.train --dry-run    # evaluation seule, sans journalisation
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import mlflow.tracking
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from narsa.calibration import (
    conformal_intervals,
    detect_anomalies,
    evaluate_coverage,
    normalized_scores,
    write_calibration,
)
from narsa.config import DATA_CURATED, PROJECT_ROOT, RANDOM_STATE, mlflow_tracking_uri
from narsa.evaluate import BASELINES, center_level_comparison, error_breakdown, regression_metrics
from narsa.features import TARGET, build_features, design_matrix, split_by_year

logger = logging.getLogger(__name__)

PARAMS_PATH = PROJECT_ROOT / "params.yaml"
RATIO_TARGET = "ratio"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def load_params(path: Path | None = None) -> dict[str, Any]:
    """Charge les hyperparametres depuis ``params.yaml``."""
    params_path = path or PARAMS_PATH
    if not params_path.exists():
        raise FileNotFoundError(f"Parametres absents : {params_path}")
    return yaml.safe_load(params_path.read_text())


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge les trois tables curees."""
    return (
        pd.read_parquet(DATA_CURATED / "panel.parquet"),
        pd.read_parquet(DATA_CURATED / "licenses.parquet"),
        pd.read_parquet(DATA_CURATED / "fleet_national.parquet"),
    )


def add_ratio_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la cible ratio ``registrations / registrations(t-1)``."""
    data = frame.copy()
    data[RATIO_TARGET] = data[TARGET] / data["registrations_lag1"].clip(lower=1)
    return data


def to_level(frame: pd.DataFrame, ratio_prediction: np.ndarray) -> np.ndarray:
    """Reconstruit un niveau d'immatriculations a partir d'un ratio predit."""
    return np.clip(
        frame["registrations_lag1"].to_numpy(dtype="float64") * ratio_prediction, 0, None
    )


# ---------------------------------------------------------------------------
# Modeles
# ---------------------------------------------------------------------------
def build_ridge(alpha: float) -> Pipeline:
    """Ridge regularise : imputation mediane + standardisation + regression."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha, random_state=RANDOM_STATE)),
        ]
    )


def build_persistence_ratio() -> Pipeline:
    """Modele "ne rien faire" : ratio constant egal a 1 (donc persistance exacte).

    C'est un candidat legitime, et souvent le champion sur des series annuelles lisses.
    Il est enregistre comme n'importe quel autre modele dans le registre.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyRegressor(strategy="constant", constant=1.0)),
        ]
    )


def shrink(ratio_prediction: np.ndarray, lam: float) -> np.ndarray:
    """Retrecit la correction apprise vers la persistance (ratio = 1).

    ``lam = 0`` redonne exactement la persistance, ``lam = 1`` fait entierement confiance
    au modele. Ce dosage est choisi par validation croisee : c'est un estimateur de
    retrecissement (de type James-Stein), adapte quand l'apprentissage est tres petit.
    """
    return 1.0 + lam * (np.asarray(ratio_prediction, dtype="float64") - 1.0)


def build_lightgbm(params: dict[str, Any]) -> LGBMRegressor:
    """LightGBM fortement regularise (225 observations d'apprentissage)."""
    return LGBMRegressor(random_state=RANDOM_STATE, verbose=-1, **params)


# ---------------------------------------------------------------------------
# Selection d'hyperparametre sans fuite
# ---------------------------------------------------------------------------
def select_alpha_and_lambda(
    train: pd.DataFrame,
    alphas: list[float],
    lambdas: list[float],
    n_splits: int = 4,
    design_fn: Any = None,
    lag_column: str = "registrations_lag1",
    target_column: str = TARGET,
) -> dict[str, Any]:
    """Choisit (alpha, lambda) par validation croisee **groupee par region**.

    Deux hyperparametres sont regles ici :

    - ``alpha`` : force de regularisation du Ridge ;
    - ``lambda`` : degre de confiance accorde a la correction apprise (voir `shrink`).

    Les regions forment des blocs geographiques : `GroupKFold` garantit qu'une region
    n'est jamais simultanement en apprentissage et en validation. Aucune information de
    l'annee de test n'est utilisee, y compris pour ce reglage.
    """
    design = design_fn or design_matrix
    groups = train["region"].to_numpy()
    splitter = GroupKFold(n_splits=n_splits)
    folds = list(splitter.split(train, groups=groups))

    scores: dict[tuple[float, float], float] = {}
    for alpha in alphas:
        for lam in lambdas:
            fold_scores: list[float] = []
            for train_index, valid_index in folds:
                fold_train = train.iloc[train_index]
                fold_valid = train.iloc[valid_index]

                train_matrix = design(fold_train)
                valid_matrix = design(fold_valid).reindex(
                    columns=train_matrix.columns, fill_value=0.0
                )

                model = build_ridge(alpha)
                model.fit(train_matrix, fold_train[RATIO_TARGET].to_numpy())
                ratio_prediction = shrink(model.predict(valid_matrix), lam)
                levels = fold_valid[lag_column].to_numpy(dtype="float64")
                prediction = np.clip(levels * ratio_prediction, 0, None)
                fold_scores.append(
                    regression_metrics(fold_valid[target_column].to_numpy(), prediction)["wmape"]
                )
            scores[(alpha, lam)] = float(np.mean(fold_scores))

    best_alpha, best_lambda = min(scores, key=lambda key: scores[key])
    best_score = scores[(best_alpha, best_lambda)]

    # Detail lisible : meilleur score par valeur de lambda (a alpha optimal)
    by_lambda = {
        str(lam): round(min(value for (_alpha, _lam), value in scores.items() if _lam == lam), 3)
        for lam in lambdas
    }
    logger.info("CV (GroupKFold par region) : %s", by_lambda)
    logger.info(
        "retenu : alpha=%s, lambda=%s (WMAPE CV=%.2f%%)", best_alpha, best_lambda, best_score
    )

    return {
        "best_alpha": best_alpha,
        "best_lambda": best_lambda,
        "best_cv_wmape": round(best_score, 3),
        "cv_wmape_by_lambda": by_lambda,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def out_of_fold_scores(
    train: pd.DataFrame,
    alpha: float,
    lam: float,
    n_splits: int = 4,
) -> tuple[np.ndarray, int]:
    """Scores conformes calcules hors-pli (cross-conformal).

    Chaque observation de l'annee d'apprentissage est predite par un modele qui ne l'a
    pas vue (folds groupes par region). Les scores obtenus servent a calibrer les
    intervalles : ils ne proviennent donc **jamais** de l'annee de test, ce qui evite la
    couverture optimiste obtenue en calibrant et evaluant sur les memes donnees.
    """
    groups = train["region"].to_numpy()
    splitter = GroupKFold(n_splits=n_splits)
    scores: list[np.ndarray] = []

    for fold_train_index, fold_valid_index in splitter.split(train, groups=groups):
        fold_train = train.iloc[fold_train_index]
        fold_valid = train.iloc[fold_valid_index]

        train_matrix = design_matrix(fold_train)
        valid_matrix = design_matrix(fold_valid).reindex(
            columns=train_matrix.columns, fill_value=0.0
        )

        model = build_ridge(alpha)
        model.fit(train_matrix, fold_train[RATIO_TARGET].to_numpy())

        ratio_prediction = shrink(model.predict(valid_matrix), lam)
        levels = fold_valid["registrations_lag1"].to_numpy(dtype="float64")
        prediction = np.clip(levels * ratio_prediction, 0, None)
        scores.append(
            normalized_scores(
                fold_valid[TARGET].to_numpy(),
                prediction,
                fold_valid["registrations_lag1"].to_numpy(),
            )
        )

    return np.concatenate(scores), len(train)


def evaluate_baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Evalue toutes les baselines sur l'annee de test."""
    truth = test[TARGET].to_numpy()
    results: dict[str, dict[str, float]] = {}

    for name, function in BASELINES.items():
        prediction = function(test) if name == "baseline_persistence" else function(train, test)
        results[name] = regression_metrics(truth, prediction)
        logger.info(
            "  %-32s WMAPE=%6.2f%%  MAE=%8.2f", name, results[name]["wmape"], results[name]["mae"]
        )
    return results


def _feature_matrix(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construit les matrices en alignant les colonnes sur celles de l'apprentissage."""
    train_matrix = design_matrix(train)
    test_matrix = design_matrix(test).reindex(columns=train_matrix.columns, fill_value=0.0)
    return train_matrix, test_matrix


def fit_and_evaluate(
    name: str,
    model: Any,
    train: pd.DataFrame,
    test: pd.DataFrame,
    run_params: dict[str, Any],
    lam: float = 1.0,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    """Entraine un modele sur la cible ratio, l'evalue en niveau et journalise le run."""
    train_matrix, test_matrix = _feature_matrix(train, test)

    model.fit(train_matrix, train[RATIO_TARGET].to_numpy())
    ratio_prediction = model.predict(test_matrix)
    prediction = to_level(test, shrink(ratio_prediction, lam))
    metrics = regression_metrics(test[TARGET].to_numpy(), prediction)

    baseline_prediction = BASELINES["baseline_persistence"](test)
    center_metrics = center_level_comparison(test, prediction, baseline_prediction)
    metrics.update(center_metrics)

    breakdown_region = error_breakdown(test, prediction, "region")
    breakdown_category = error_breakdown(test, prediction, "category")

    logger.info(
        "  %-18s WMAPE=%6.2f%%  MAE=%8.2f  RMSE=%8.2f  centres battus=%5.1f%%",
        name,
        metrics["wmape"],
        metrics["mae"],
        metrics["rmse"],
        100 * center_metrics["share_centers_beaten"],
    )

    run_id: str | None = None
    if log_to_mlflow:
        mlflow.log_params({**run_params, "target_mode": "ratio", "lambda_shrinkage": lam})
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            predictions = test[
                ["year", "region", "center", "category", TARGET, "registrations_lag1"]
            ].copy()
            predictions["prediction"] = prediction
            predictions["residual"] = predictions[TARGET] - predictions["prediction"]
            predictions.to_csv(tmp / "predictions.csv", index=False)
            breakdown_region.to_csv(tmp / "error_by_region.csv")
            breakdown_category.to_csv(tmp / "error_by_category.csv")
            mlflow.log_artifacts(str(tmp), artifact_path="evaluation")

        mlflow.sklearn.log_model(model, artifact_path="model")
        active_run = mlflow.active_run()
        if active_run is not None:
            run_id = active_run.info.run_id

    return {
        "name": name,
        "model": model,
        "metrics": metrics,
        "prediction": prediction,
        "run_id": run_id,
        "lambda": lam,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(params: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    """Execute l'entrainement complet et renvoie un rapport."""
    test_year = int(params["split"]["test_year"])
    alphas = [float(value) for value in params["models"]["ridge"]["alphas"]]

    panel, licenses, fleet = load_datasets()
    features = add_ratio_target(build_features(panel, licenses, fleet))
    train, test = split_by_year(features, test_year=test_year)

    logger.info(
        "split temporel : train=%d lignes (annees %s) | test=%d lignes (%d)",
        len(train),
        sorted(train["year"].unique().tolist()),
        len(test),
        test_year,
    )

    logger.info("baselines :")
    baseline_results = evaluate_baselines(train, test)
    best_baseline_name = min(baseline_results, key=lambda key: baseline_results[key]["wmape"])
    best_baseline_wmape = baseline_results[best_baseline_name]["wmape"]
    logger.info("meilleure baseline : %s (WMAPE=%.2f%%)", best_baseline_name, best_baseline_wmape)

    lambdas = [float(value) for value in params["models"]["ridge"]["lambdas"]]
    selection = select_alpha_and_lambda(train, alphas, lambdas)

    common_params = {
        "test_year": test_year,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "best_baseline": best_baseline_name,
        "best_baseline_wmape": round(best_baseline_wmape, 4),
    }

    # Candidats : la persistance est candidate au meme titre que les modeles appris.
    candidates: list[tuple[str, Any, dict[str, Any], float]] = [
        (
            "persistence_ratio",
            build_persistence_ratio(),
            {**common_params, "note": "ratio constant = 1 (baseline deguisee en modele)"},
            1.0,
        ),
        (
            "ridge_ratio",
            build_ridge(selection["best_alpha"]),
            {
                **common_params,
                "alpha": selection["best_alpha"],
                "alpha_selection": selection["cv_wmape_by_lambda"],
            },
            selection["best_lambda"],
        ),
        (
            "lightgbm_ratio",
            build_lightgbm(params["models"]["lightgbm"]),
            {**common_params, **{f"lgbm_{k}": v for k, v in params["models"]["lightgbm"].items()}},
            selection["best_lambda"],
        ),
    ]

    results: list[dict[str, Any]] = []
    if dry_run:
        for name, model, run_params, lam in candidates:
            results.append(
                fit_and_evaluate(name, model, train, test, run_params, lam=lam, log_to_mlflow=False)
            )
    else:
        mlflow.set_tracking_uri(mlflow_tracking_uri())
        mlflow.set_experiment(params["mlflow"]["experiment_name"])
        for name, model, run_params, lam in candidates:
            with mlflow.start_run(run_name=f"{name}-{test_year}"):
                results.append(fit_and_evaluate(name, model, train, test, run_params, lam=lam))

    best = min(results, key=lambda item: item["metrics"]["wmape"])

    champion_is_baseline = best["name"] == "persistence_ratio"

    report: dict[str, Any] = {
        "test_year": test_year,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "target_mode": "ratio",
        "alpha_lambda_selection": selection,
        "baselines": baseline_results,
        "best_baseline": best_baseline_name,
        "models": {item["name"]: item["metrics"] for item in results},
        "champion": best["name"],
        "champion_lambda": best.get("lambda", 1.0),
        "champion_wmape": best["metrics"]["wmape"],
        "champion_is_baseline": champion_is_baseline,
        "learned_model_beats_persistence": bool(
            not champion_is_baseline and best["metrics"]["wmape"] < best_baseline_wmape
        ),
        "gain_vs_persistence_pct": round(
            100
            * (baseline_results["baseline_persistence"]["wmape"] - best["metrics"]["wmape"])
            / baseline_results["baseline_persistence"]["wmape"],
            2,
        ),
        "registered": False,
    }

    # Le champion est TOUJOURS enregistre : le registre doit refleter le meilleur modele
    # mesure, meme lorsque ce meilleur modele est la persistance. Le rapport precise
    # explicitement s'il s'agit d'un modele appris ou de la baseline.
    if not dry_run and best.get("run_id"):
        registered = mlflow.register_model(
            f"runs:/{best['run_id']}/model", params["mlflow"]["registered_model_name"]
        )
        report["registered"] = True
        report["registered_version"] = registered.version
        # Alias stable utilise par l'API : elle resout "champion" et non un numero de version.
        mlflow.tracking.MlflowClient().set_registered_model_alias(
            params["mlflow"]["registered_model_name"], "champion", registered.version
        )
        logger.info(
            "champion enregistre : %s v%s (%s)",
            params["mlflow"]["registered_model_name"],
            registered.version,
            best["name"],
        )

    if champion_is_baseline:
        logger.warning(
            "aucun modele appris ne bat la persistance (meilleur appris : %.2f%% vs %.2f%%)",
            min(
                item["metrics"]["wmape"] for item in results if item["name"] != "persistence_ratio"
            ),
            best_baseline_wmape,
        )

    # --- Calibration conforme hors-pli + anomalies ------------------------------
    # Les scores proviennent de l'annee d'apprentissage (folds groupes par region) :
    # l'annee de test n'est utilisee que pour MESURER la couverture, jamais pour la regler.
    if champion_is_baseline:
        # Le champion est la persistance : ses scores sont ceux de la persistance elle-meme.
        reference = train["registrations_lag1"].to_numpy(dtype="float64")
        oof_prediction = reference.copy()
        oof_scores = normalized_scores(train[TARGET].to_numpy(), oof_prediction, reference)
    else:
        oof_scores = np.array([1.0])
        oof_scores, _ = out_of_fold_scores(train, selection["best_alpha"], selection["best_lambda"])

    reference_test = test["registrations_lag1"].to_numpy(dtype="float64")
    truth_test = test[TARGET].to_numpy(dtype="float64")
    intervals: dict[str, dict[str, float]] = {}
    coverage: dict[str, float] = {}
    for level in (0.80, 0.95):
        low, high = conformal_intervals(best["prediction"], reference_test, oof_scores, level)
        key = f"{int(level * 100)}"
        coverage[key] = round(evaluate_coverage(truth_test, low, high), 3)
        # Demi-largeur conforme, exprimee en fraction de la valeur de reference :
        # intervalle = prediction +/- half_width_ratio * valeur_reference.
        quantile = float(
            np.median(
                (high - best["prediction"]) / np.where(reference_test > 0, reference_test, 1.0)
            )
        )
        intervals[key] = {"half_width_ratio": round(quantile, 4)}

    calibration_report = {
        "model_name": best["name"],
        "target": TARGET,
        "n_calibration": int(len(oof_scores)),
        "calibration_source": "scores hors-pli sur l'annee d'apprentissage (cross-conformal)",
        "method": (
            "conformal normalise par la taille du centre : score = |observe - predit| / reference, "
            "quantile avec correction finie ceil((n+1)*niveau)/n. L'annee de test ne sert qu'a "
            "mesurer la couverture."
        ),
        "intervals": intervals,
        "empirical_coverage": coverage,
        "median_relative_error_pct": round(
            100
            * float(
                np.median(
                    (truth_test - best["prediction"])
                    / np.where(reference_test > 0, reference_test, 1.0)
                )
            ),
            2,
        ),
    }
    anomalies = detect_anomalies(test, best["prediction"], calibration_report["intervals"]["95"])
    write_calibration(calibration_report)
    anomalies.to_csv(PROJECT_ROOT / "reports" / "anomalies_2023.csv", index=False)

    report["calibration"] = {
        "source": calibration_report["calibration_source"],
        "n_calibration": calibration_report["n_calibration"],
        "empirical_coverage": coverage,
        "anomalies_detected": int(len(anomalies)),
        "anomalies_expected_pct": 5.0,
    }
    logger.info(
        "conformal hors-pli : couverture 80%%=%.0f%% | 95%%=%.0f%% | anomalies=%d/%d",
        100 * coverage["80"],
        100 * coverage["95"],
        len(anomalies),
        len(test),
    )

    output = PROJECT_ROOT / "reports" / "training_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("rapport : %s", output)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entrainement du modele d'immatriculations")
    parser.add_argument("--params", type=Path, default=None, help="chemin de params.yaml")
    parser.add_argument(
        "--dry-run", action="store_true", help="evalue sans journaliser dans MLflow"
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-7s %(message)s",
    )

    report = run(load_params(args.params), dry_run=args.dry_run)
    logger.info("champion : %s (WMAPE=%.2f%%)", report["champion"], report["champion_wmape"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
