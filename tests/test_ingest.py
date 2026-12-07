"""Tests de l'ingestion (logique pure, sans reseau)."""

from __future__ import annotations

import pytest

from narsa.ingest import _normalize_sheet, _resolve_sheet_name


def test_normalize_sheet_retire_espaces_et_casse() -> None:
    assert _normalize_sheet("  5(1)5(2)") == "5(1)5(2)"
    assert _normalize_sheet("Graph") == _normalize_sheet(" graph ")


@pytest.mark.parametrize(
    ("available", "target", "expected"),
    [
        # cas nominal
        (["3-4", "  5(1)5(2)", "6", "7"], "5", "  5(1)5(2)"),
        # renommage observe en 2023
        (["3-4", "5", "6", "7"], "5", "5"),
        # feuille introuvable
        (["3-4", "6"], "7", None),
        # prefixe accepte
        (["5bis", "6"], "5", "5bis"),
    ],
)
def test_resolve_sheet_name(available: list[str], target: str, expected: str | None) -> None:
    assert _resolve_sheet_name(available, target) == expected


def test_resolve_sheet_gere_les_deux_variantes_du_meme_fichier() -> None:
    """La feuille 5 de 2021/2022 et celle de 2023 doivent toutes deux etre resolues."""
    old_layout = ["3-4", "  5(1)5(2)", "6", "7"]
    new_layout = ["3-4", "5", "6", "7"]
    assert _resolve_sheet_name(old_layout, "5") == "  5(1)5(2)"
    assert _resolve_sheet_name(new_layout, "5") == "5"
