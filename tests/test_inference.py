"""Tests du chemin d'inference : absence de divergence entrainement/service."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from narsa.features import NUMERIC_FEATURES, build_features
from narsa.inference import build_inference_rows, latest_observed_year


@pytest.fixture(scope="module")
def tables():
    from narsa.config import DATA_CURATED

    return (
        pd.read_parquet(DATA_CURATED / "panel.parquet"),
        pd.read_parquet(DATA_CURATED / "licenses.parquet"),
        pd.read_parquet(DATA_CURATED / "fleet_national.parquet"),
    )


def test_inference_reproduit_l_entrainement(tables) -> None:
    """Point critique : pas de "training-serving skew".

    Les variables construites pour 2023 par le chemin d'inference doivent etre
    identiques a celles produites par le chemin d'apprentissage.
    """
    panel, licenses, fleet = tables
    inference = build_inference_rows(panel, licenses, fleet, 2023)
    reference = build_features(panel, licenses, fleet)
    reference = reference[reference["year"] == 2023]

    merged = inference.merge(
        reference, on=["center_key", "category"], suffixes=("_inf", "_ref"), how="inner"
    )
    assert len(merged) == len(reference) == len(inference)

    for column in NUMERIC_FEATURES:
        left = merged[f"{column}_inf"].to_numpy(dtype="float64")
        right = merged[f"{column}_ref"].to_numpy(dtype="float64")
        mask = ~(np.isnan(left) & np.isnan(right))
        np.testing.assert_allclose(left[mask], right[mask], rtol=1e-9, atol=1e-9, err_msg=column)


def test_inference_produit_les_lignes_attendues(tables) -> None:
    panel, licenses, fleet = tables
    frame = build_inference_rows(panel, licenses, fleet, 2024)
    assert len(frame) == panel["center_key"].nunique() * panel["category"].nunique()
    assert frame["year"].eq(2024).all()


def test_annee_suivante_reutilise_la_derniere_observation(tables) -> None:
    panel, licenses, fleet = tables
    frame = build_inference_rows(panel, licenses, fleet, 2024)
    last = panel[panel["year"] == 2023][["center_key", "category", "registrations"]]
    merged = frame.merge(last, on=["center_key", "category"])
    np.testing.assert_allclose(
        merged["registrations_lag1"].to_numpy(), merged["registrations"].to_numpy()
    )


def test_latest_observed_year(tables) -> None:
    panel, _, _ = tables
    assert latest_observed_year(panel) == 2023
