"""Tests de l'API et de l'interface servie."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from narsa.serve import app


@pytest.fixture(scope="module")
def client():
    # `with` declenche le cycle de vie (chargement donnees + modele)
    with TestClient(app) as test_client:
        yield test_client


def test_health(client) -> None:
    payload = client.get("/health").json()
    assert payload["status"] == "ok"
    assert payload["model_source"] in {"registry", "fallback-persistence"}


def test_meta_expose_les_referentiels(client) -> None:
    payload = client.get("/api/meta").json()
    assert payload["years"] == [2021, 2022, 2023]
    assert 2024 in payload["forecast_years"]
    assert len(payload["centers"]) == 75
    assert len(payload["regions"]) == 12
    assert {c["key"] for c in payload["categories"]} == {
        "voitures_tourisme",
        "vehicules_utilitaires",
        "motocyclettes",
    }


def test_model_info_expose_la_calibration(client) -> None:
    payload = client.get("/api/model").json()
    assert payload["registered_name"] == "narsa-registrations"
    assert payload["coverage"]["95"] > 0.8


def test_forecast_renvoie_un_intervalle_coherent(client) -> None:
    payload = client.get("/api/forecast", params={"year": 2024, "center": "agadir"}).json()
    assert payload["count"] == 3
    for row in payload["rows"]:
        assert row["low_95"] <= row["prediction"] <= row["high_95"]
        assert row["prediction"] >= 0


def test_forecast_annee_inconnue_rejetee(client) -> None:
    response = client.get("/api/forecast", params={"year": 1999})
    assert response.status_code == 400


def test_series_contient_observe_et_prevision(client) -> None:
    payload = client.get("/api/series").json()
    assert payload["years"] == [2021, 2022, 2023]
    assert payload["forecast_year"] == 2024
    assert len(payload["forecast"]) == 3


def test_anomalies_coherentes_avec_la_couverture(client) -> None:
    payload = client.get("/api/anomalies").json()
    # intervalle 95 % -> environ 5 % d'observations hors bande
    ratio = payload["count"] / payload["evaluated"]
    assert 0.0 <= ratio <= 0.15


def test_interface_est_servie(client) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Immatriculations" in page.text
    assert 'name="viewport"' in page.text  # indispensable au responsive mobile


def test_assets_statiques_servis(client) -> None:
    assert client.get("/static/app.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
