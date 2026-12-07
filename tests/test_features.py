"""Tests du feature engineering : absence de fuite temporelle et coherence des lags."""

from __future__ import annotations

import pandas as pd
import pytest

from narsa.features import NUMERIC_FEATURES, build_features, design_matrix, split_by_year


@pytest.fixture
def tiny_panel() -> pd.DataFrame:
    """Deux centres, deux categories, trois annees."""
    rows = []
    for center, region in (("centre a", "Oriental"), ("centre b", "Souss - Massa")):
        for year, base in ((2021, 100), (2022, 110), (2023, 121)):
            for offset, category in enumerate(("voitures_tourisme", "motocyclettes")):
                rows.append(
                    {
                        "year": year,
                        "region": region,
                        "center": center.title(),
                        "center_key": center,
                        "category": category,
                        "registrations": base + offset * 10,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture
def tiny_licenses(tiny_panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "year": [2020, 2021, 2022, 2023] * 2,
            "center": ["Centre A"] * 4 + ["Centre B"] * 4,
            "center_key": ["centre a"] * 4 + ["centre b"] * 4,
            "licenses": [50, 55, 60, 66, 70, 71, 72, 73],
        }
    )


@pytest.fixture
def tiny_fleet() -> pd.DataFrame:
    rows = []
    for year in (2019, 2020, 2021, 2022, 2023):
        rows += [
            {"year": year, "category": "voitures_tourisme", "fleet": 1000 + year},
            {"year": year, "category": "motocyclettes", "fleet": 500 + year},
            {"year": year, "category": "total", "fleet": 1500 + 2 * year},
        ]
    return pd.DataFrame(rows)


def test_premiere_annee_exclue(tiny_panel, tiny_licenses, tiny_fleet) -> None:
    """L'annee 2021 n'a pas d'historique : elle ne peut pas servir d'observation."""
    features = build_features(tiny_panel, tiny_licenses, tiny_fleet)
    assert 2021 not in set(features["year"])
    assert set(features["year"]) == {2022, 2023}


def test_lag_utilise_l_annee_precedente(tiny_panel, tiny_licenses, tiny_fleet) -> None:
    """Pour l'annee t, registrations_lag1 doit valoir la valeur de t-1 (pas de fuite)."""
    features = build_features(tiny_panel, tiny_licenses, tiny_fleet)

    row_2023 = features[
        (features["year"] == 2023)
        & (features["center_key"] == "centre a")
        & (features["category"] == "voitures_tourisme")
    ].iloc[0]
    row_2022 = features[
        (features["year"] == 2022)
        & (features["center_key"] == "centre a")
        & (features["category"] == "voitures_tourisme")
    ].iloc[0]

    assert row_2023["registrations_lag1"] == row_2022["registrations"]


def test_lag2_disponible_seulement_en_2023(tiny_panel, tiny_licenses, tiny_fleet) -> None:
    features = build_features(tiny_panel, tiny_licenses, tiny_fleet)
    assert features[features["year"] == 2022]["registrations_lag2"].isna().all()
    assert features[features["year"] == 2023]["registrations_lag2"].notna().all()


def test_part_de_categorie_coherente(tiny_panel, tiny_licenses, tiny_fleet) -> None:
    features = build_features(tiny_panel, tiny_licenses, tiny_fleet)
    shares = features[features["year"] == 2023].groupby("center_key")["category_share_lag1"].sum()
    assert shares.round(6).eq(1.0).all()


def test_split_by_year_est_strictement_temporel(tiny_panel, tiny_licenses, tiny_fleet) -> None:
    features = build_features(tiny_panel, tiny_licenses, tiny_fleet)
    train, test = split_by_year(features, test_year=2023)
    assert set(train["year"]) == {2022}
    assert set(test["year"]) == {2023}


def test_design_matrix_ne_contient_que_des_nombres(tiny_panel, tiny_licenses, tiny_fleet) -> None:
    features = build_features(tiny_panel, tiny_licenses, tiny_fleet)
    matrix = design_matrix(features)
    assert matrix.shape[0] == len(features)
    assert all(str(dtype) == "float64" for dtype in matrix.dtypes)
    assert set(NUMERIC_FEATURES).issubset(set(matrix.columns))
