"""Tests des metriques, des baselines et du retrecissement."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from narsa.evaluate import (
    BASELINES,
    baseline_growth_adjusted,
    baseline_persistence,
    center_level_comparison,
    regression_metrics,
)
from narsa.features import TARGET
from narsa.train import add_ratio_target, build_persistence_ratio, shrink, to_level


class TestMetrics:
    def test_metriques_exactes(self) -> None:
        metrics = regression_metrics([100, 200], [110, 190])
        assert metrics["mae"] == pytest.approx(10.0)
        assert metrics["rmse"] == pytest.approx(10.0)
        assert metrics["wmape"] == pytest.approx(100 * 20 / 300)

    def test_prediction_parfaite(self) -> None:
        metrics = regression_metrics([1, 2, 3], [1, 2, 3])
        assert metrics["mae"] == 0
        assert metrics["wmape"] == 0

    def test_mape_ne_divise_pas_par_zero(self) -> None:
        metrics = regression_metrics([0, 10], [0, 12])
        assert np.isfinite(metrics["mape"])

    def test_formes_incompatibles(self) -> None:
        with pytest.raises(ValueError, match="meme forme"):
            regression_metrics([1, 2], [1, 2, 3])


@pytest.fixture
def sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            "center_key": ["a", "b"],
            "center": ["A", "B"],
            "region": ["A", "A"],
            "category": ["x", "x"],
            TARGET: [110, 220],
            "registrations_lag1": [100, 200],
        }
    )
    test = pd.DataFrame(
        {
            "center_key": ["a", "b"],
            "center": ["A", "B"],
            "region": ["A", "B"],
            "category": ["x", "x"],
            TARGET: [120, 90],
            "registrations_lag1": [100, 100],
        }
    )
    return train, test


class TestBaselines:
    def test_persistence_reconduit_le_lag(self, sample) -> None:
        _, test = sample
        assert list(baseline_persistence(test)) == [100.0, 100.0]

    def test_croissance_moyenne_appliquee(self, sample) -> None:
        train, test = sample
        # croissance moyenne = ((110/100 - 1) + (220/200 - 1)) / 2 = 0.1
        prediction = baseline_growth_adjusted(train, test)
        assert prediction == pytest.approx([110.0, 110.0])

    def test_toutes_les_baselines_produisent_une_prediction(self, sample) -> None:
        train, test = sample
        for name, function in BASELINES.items():
            prediction = function(test) if name == "baseline_persistence" else function(train, test)
            assert len(prediction) == len(test), name


class TestRatioTarget:
    def test_ratio_calcule(self, sample) -> None:
        train, _ = sample
        assert list(add_ratio_target(train)["ratio"]) == [1.1, 1.1]

    def test_lag_nul_ne_divise_pas_par_zero(self) -> None:
        frame = pd.DataFrame({TARGET: [5], "registrations_lag1": [0]})
        assert add_ratio_target(frame)["ratio"].iloc[0] == 5.0

    def test_reconstruction_du_niveau(self, sample) -> None:
        _, test = sample
        assert list(to_level(test, np.array([1.2, 0.5]))) == pytest.approx([120.0, 50.0])

    def test_niveau_toujours_positif(self, sample) -> None:
        _, test = sample
        assert all(to_level(test, np.array([-5.0, 2.0])) >= 0)


class TestShrinkage:
    def test_lambda_zero_redonne_la_persistance(self) -> None:
        assert shrink(np.array([1.5, 0.7]), 0.0) == pytest.approx([1.0, 1.0])

    def test_lambda_un_conserve_le_modele(self) -> None:
        assert shrink(np.array([1.5, 0.7]), 1.0) == pytest.approx([1.5, 0.7])

    def test_lambda_intermediaire(self) -> None:
        assert shrink(np.array([2.0]), 0.5) == pytest.approx([1.5])


def test_modele_de_persistance_predit_un_ratio_de_un(sample) -> None:
    """Le modele de persistance doit reproduire exactement la baseline."""
    train, test = sample
    model = build_persistence_ratio()
    matrix = pd.DataFrame({"f": [1.0, 2.0]})
    model.fit(matrix, train["ratio"].to_numpy() if "ratio" in train else np.array([1.0, 1.0]))
    assert model.predict(matrix) == pytest.approx([1.0, 1.0])


def test_comparaison_centre_a_centre(sample) -> None:
    _, test = sample
    baseline = baseline_persistence(test)
    # un modele parfait pour le 1er centre, mauvais pour le 2e
    prediction = np.array([120.0, 100.0])
    metrics = center_level_comparison(test, prediction, baseline)
    assert metrics["centers_evaluated"] == 2
    assert 0 <= metrics["share_centers_beaten"] <= 1
