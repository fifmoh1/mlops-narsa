"""Construction des variables pour une annee cible arbitraire (chemin d'inference).

`narsa.features.build_features` construit la matrice d'apprentissage a partir des
recouvrements temporels disponibles. En production, il faut savoir predire une annee qui
n'existe pas encore (2024, 2025, ...) : ce module reconstruit exactement les memes
variables, mais en interrogeant les valeurs observees ``t-1`` et ``t-2``.

Un test verifie que, pour l'annee 2023, ce chemin reproduit a l'identique la matrice
d'apprentissage — c'est la garantie qu'il n'y a pas deux definitions divergentes des
variables (le classique "training-serving skew").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from narsa.clean import CATEGORIES
from narsa.features import NUMERIC_FEATURES, TARGET

PROXY_TARGET = "expected"


def _normalize_key(raw_key: object) -> tuple[object, ...]:
    """Normalise une cle d'index : texte pour les libelles, entier pour les annees."""
    parts = raw_key if isinstance(raw_key, tuple) else (raw_key,)
    normalized: list[object] = []
    for part in parts:
        if isinstance(part, str):
            normalized.append(part)
        elif isinstance(part, (int, float)) and float(part).is_integer():
            normalized.append(int(part))
        else:
            normalized.append(part)
    return tuple(normalized)


def _lookup(series: pd.Series) -> dict[tuple[object, ...], float]:
    """Transforme une serie indexee en dictionnaire cle -> valeur."""
    return {_normalize_key(key): float(value) for key, value in series.items()}


def build_inference_rows(
    panel: pd.DataFrame,
    licenses: pd.DataFrame,
    fleet: pd.DataFrame,
    target_year: int,
) -> pd.DataFrame:
    """Construit une ligne de variables par (centre, categorie) pour ``target_year``."""
    registrations = _lookup(panel.set_index(["center_key", "year", "category"])[TARGET])
    license_lookup = _lookup(licenses.set_index(["center_key", "year"])["licenses"])

    fleet_frame = fleet[fleet["category"] != "total"]
    fleet_lookup = _lookup(fleet_frame.set_index(["category", "year"])["fleet"])

    region_map = (
        panel.drop_duplicates(subset=["center_key"]).set_index("center_key")["region"].to_dict()
    )
    center_map = (
        panel.drop_duplicates(subset=["center_key"]).set_index("center_key")["center"].to_dict()
    )
    centers = sorted(region_map)
    categories = sorted(CATEGORIES)

    rows: list[dict[str, object]] = []
    for center in centers:
        total_lag1 = sum(
            registrations.get((center, target_year - 1, category), np.nan)
            for category in categories
        )
        license_lag1 = license_lookup.get((center, target_year - 1), np.nan)
        license_lag2 = license_lookup.get((center, target_year - 2), np.nan)

        for category in categories:
            lag1 = registrations.get((center, target_year - 1, category), np.nan)
            lag2 = registrations.get((center, target_year - 2, category), np.nan)
            fleet_lag1 = fleet_lookup.get((category, target_year - 1), np.nan)
            fleet_lag2 = fleet_lookup.get((category, target_year - 2), np.nan)

            with np.errstate(divide="ignore", invalid="ignore"):
                growth = lag1 / lag2 - 1 if lag2 and not np.isnan(lag2) else np.nan
                license_growth = (
                    license_lag1 / license_lag2 - 1
                    if license_lag2 and not np.isnan(license_lag2)
                    else np.nan
                )
                fleet_growth = (
                    fleet_lag1 / fleet_lag2 - 1
                    if fleet_lag2 and not np.isnan(fleet_lag2)
                    else np.nan
                )
                share = lag1 / total_lag1 if total_lag1 else np.nan
                licenses_per_registration = license_lag1 / total_lag1 if total_lag1 else np.nan

            rows.append(
                {
                    "center_key": center,
                    "center": center_map.get(center, center),
                    "region": region_map.get(center),
                    "category": category,
                    "year": target_year,
                    "registrations_lag1": lag1,
                    "registrations_lag2": lag2,
                    "growth_lag1": growth,
                    "center_total_lag1": total_lag1,
                    "category_share_lag1": share,
                    "licenses_lag1": license_lag1,
                    "licenses_lag2": license_lag2,
                    "licenses_growth_lag1": license_growth,
                    "licenses_per_registration_lag1": licenses_per_registration,
                    "fleet_lag1": fleet_lag1,
                    "fleet_growth_lag1": fleet_growth,
                }
            )

    frame = pd.DataFrame(rows)
    for column in NUMERIC_FEATURES:
        frame[column] = frame[column].astype("float64")
    return frame


def available_years(panel: pd.DataFrame) -> list[int]:
    """Annees observees dans le panel (pour l'interface)."""
    return sorted(int(year) for year in panel["year"].unique())


def latest_observed_year(panel: pd.DataFrame) -> int:
    """Derniere annee observee : l'annee que l'on sait le mieux prevoir."""
    return max(available_years(panel))
