"""Construction des variables explicatives (feature engineering).

Principe directeur : **aucune fuite temporelle**. Pour predire les immatriculations de
l'annee ``t``, on n'utilise que des informations disponibles a la fin de ``t-1`` :

- immatriculations ``t-1`` et ``t-2`` du meme centre et de la meme categorie ;
- total du centre a ``t-1`` (toutes categories) et part de la categorie ;
- permis delivres au centre a ``t-1`` et ``t-2`` (publies avec l'exercice ``t-1``) ;
- parc national de la categorie a la fin de ``t-1``.

Contrainte assumee : le panel ne couvre que 2021-2023 pour les immatriculations. On ne
dispose donc que de deux annees predicibles (2022 et 2023), soit 450 observations.
C'est peu : les modeles sont volontairement simples et regularises, et l'evaluation se
fait systematiquement face a une baseline de persistance.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from narsa.clean import CATEGORIES

logger = logging.getLogger(__name__)

TARGET = "registrations"

#: Variables numeriques utilisables par les modeles.
NUMERIC_FEATURES: tuple[str, ...] = (
    "registrations_lag1",
    "registrations_lag2",
    "growth_lag1",
    "center_total_lag1",
    "category_share_lag1",
    "licenses_lag1",
    "licenses_lag2",
    "licenses_growth_lag1",
    "licenses_per_registration_lag1",
    "fleet_lag1",
    "fleet_growth_lag1",
)

#: Variables categorielle one-hot encodees a la main (jeu de donnees trop petit pour
#: justifier un encodeur cible ou un embedding).
CATEGORICAL_FEATURES: tuple[str, ...] = ("region", "category")


def _wide_registrations(panel: pd.DataFrame) -> pd.DataFrame:
    """Pivote le panel en large : une ligne par (centre, annee), une colonne par categorie."""
    wide = panel.pivot_table(
        index=["center_key", "year"],
        columns="category",
        values=TARGET,
        aggfunc="sum",
    )
    # Securise : toutes les categories doivent exister comme colonnes
    for category in CATEGORIES:
        if category not in wide.columns:
            wide[category] = np.nan
    return wide[sorted(CATEGORIES)]


def build_features(
    panel: pd.DataFrame, licenses: pd.DataFrame, fleet: pd.DataFrame
) -> pd.DataFrame:
    """Construit la matrice d'apprentissage (une ligne par centre x categorie x annee)."""
    wide = _wide_registrations(panel)

    # --- Lags par centre : decalage chronologique ------------------------------
    lag1 = wide.groupby(level="center_key").shift(1)
    lag2 = wide.groupby(level="center_key").shift(2)
    lag1.columns = [f"{column}_lag1" for column in lag1.columns]
    lag2.columns = [f"{column}_lag2" for column in lag2.columns]
    center_total_lag1 = lag1.sum(axis=1)

    wide_reset = wide.reset_index()
    lag1_reset = lag1.reset_index(drop=True)
    lag2_reset = lag2.reset_index(drop=True)

    # --- Passage en format long : une ligne par (centre, categorie, annee) -----
    parts: list[pd.DataFrame] = []
    for category in CATEGORIES:
        parts.append(
            pd.DataFrame(
                {
                    "center_key": wide_reset["center_key"],
                    "year": wide_reset["year"].astype(int),
                    "category": category,
                    TARGET: wide_reset[category],
                    "registrations_lag1": lag1_reset[f"{category}_lag1"],
                    "registrations_lag2": lag2_reset[f"{category}_lag2"],
                    "center_total_lag1": center_total_lag1.to_numpy(),
                }
            )
        )
    long = pd.concat(parts, ignore_index=True)

    # --- Permis de conduire (decalage de 1 et 2 ans) ---------------------------
    license_series = licenses.set_index(["center_key", "year"])["licenses"].sort_index()
    license_lags = pd.concat(
        [
            license_series.groupby(level="center_key").shift(offset).rename(f"licenses_lag{offset}")
            for offset in (1, 2)
        ],
        axis=1,
    ).reset_index()
    long = long.merge(license_lags, on=["center_key", "year"], how="left")

    # --- Parc national (connu en fin d'annee t-1) ------------------------------
    fleet_frame = fleet[fleet["category"] != "total"]
    fleet_map: dict[tuple[str, int], float] = {
        (str(row.category), int(row.year)): float(row.fleet)
        for row in fleet_frame.itertuples(index=False)
    }

    def _fleet(category: str, year: int) -> float:
        return fleet_map.get((category, year), np.nan)

    long["fleet_lag1"] = [
        _fleet(category, year - 1)
        for category, year in zip(long["category"], long["year"], strict=True)
    ]
    fleet_growth: list[float] = []
    for category, year in zip(long["category"], long["year"], strict=True):
        previous = _fleet(category, year - 2)
        current = _fleet(category, year - 1)
        if np.isnan(previous) or np.isnan(current) or previous == 0:
            fleet_growth.append(np.nan)
        else:
            fleet_growth.append(current / previous - 1)
    long["fleet_growth_lag1"] = fleet_growth

    # --- Variables derivees ----------------------------------------------------
    long["growth_lag1"] = long["registrations_lag1"] / long["registrations_lag2"] - 1
    long["category_share_lag1"] = long["registrations_lag1"] / long["center_total_lag1"]
    long["licenses_growth_lag1"] = long["licenses_lag1"] / long["licenses_lag2"] - 1
    long["licenses_per_registration_lag1"] = long["licenses_lag1"] / long["center_total_lag1"]

    # --- Rattachement de la region ---------------------------------------------
    reference = panel.drop_duplicates(subset=["center_key"])[["center_key", "center", "region"]]
    region_map = reference.set_index("center_key")["region"].to_dict()
    center_map = reference.set_index("center_key")["center"].to_dict()
    long["region"] = long["center_key"].map(region_map)
    long["center"] = long["center_key"].map(center_map)

    # --- Nettoyage final -------------------------------------------------------
    for column in NUMERIC_FEATURES:
        long[column] = long[column].astype("float64")

    # Les lignes sans observation passee (premiere annee) sont inutilisables
    long = long.dropna(subset=["registrations_lag1"]).reset_index(drop=True)
    long[TARGET] = long[TARGET].astype(int)

    long = long.sort_values(["year", "center_key", "category"]).reset_index(drop=True)
    logger.info(
        "features : %s lignes | annees %s", long.shape, sorted(long["year"].unique().tolist())
    )
    return long


def feature_columns() -> list[str]:
    """Liste ordonnee des variables a passer aux modeles (numeriques + indicatrices)."""
    return list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)


def design_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Encode les variables categorielles en indicatrices, sans fuite d'information."""
    encoded = pd.get_dummies(features[list(CATEGORICAL_FEATURES)], dtype=float)
    numeric = features[list(NUMERIC_FEATURES)].astype("float64")
    return pd.concat([numeric.reset_index(drop=True), encoded.reset_index(drop=True)], axis=1)


def split_by_year(features: pd.DataFrame, test_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separe apprentissage / test selon l'annee cible (split temporel strict)."""
    train = features[features["year"] < test_year]
    test = features[features["year"] == test_year]
    if train.empty or test.empty:
        raise ValueError(f"split impossible pour test_year={test_year}")
    return train, test
