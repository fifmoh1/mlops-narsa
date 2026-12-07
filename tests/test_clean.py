"""Tests du nettoyage : normalisation, parsing et coherence du panel."""

from __future__ import annotations

import pandas as pd
import pytest

from narsa.clean import (
    REGION_NAMES,
    clean_label,
    find_year_header_row,
    is_region_row,
    parse_national_fleet,
    parse_registrations,
    slugify,
    to_number,
)


class TestSlugify:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Tanger - Tétouan - Al Hoceima", "tanger tetouan al hoceima"),
            ("  Béni  Mellal - Khénifra ", "beni mellal khenifra"),
            ("Casa Nord", "casa nord"),
            (None, ""),
        ],
    )
    def test_slugify_stabilise_les_libelles(self, raw: str | None, expected: str) -> None:
        assert slugify(raw) == expected


class TestCleanLabel:
    def test_reduit_les_espaces_multiples(self) -> None:
        assert clean_label("Rabat - Salé -  Kénitra") == "Rabat - Salé - Kénitra"

    def test_renvoie_none_sur_vide(self) -> None:
        assert clean_label("   ") is None


class TestToNumber:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("20911", 20911.0),
            ("2950056.333333335", 2950056.333333335),
            ("1 234", 1234.0),
            ("abc", None),
            (None, None),
        ],
    )
    def test_conversion_tolerante(self, raw: str | None, expected: float | None) -> None:
        assert to_number(raw) == expected


class TestRegionDetection:
    @pytest.mark.parametrize("name", REGION_NAMES)
    def test_toutes_les_regions_sont_reconnues(self, name: str) -> None:
        assert is_region_row(name)

    def test_variante_de_mise_en_page_reconnue(self) -> None:
        # libelle tel que publie (tiret colle) vs nom canonique
        assert is_region_row("Casablanca- Settat")

    def test_un_centre_n_est_pas_une_region(self) -> None:
        assert not is_region_row("Casa Nord")


def test_find_year_header_row_detecte_le_decalage_des_colonnes() -> None:
    """La colonne de l'annee se deplace d'un fichier a l'autre.

    Fichier 2021 : les annees occupent les colonnes 1 et 2.
    Fichier 2023 : les memes annees occupent les colonnes 2 et 3.
    """
    grid_2021 = pd.DataFrame(
        {
            0: [None, None, None, None],
            1: [None, None, "2021", "Al Hoceima"],
            2: [None, None, "2020", "1640"],
        }
    )
    grid_2023 = pd.DataFrame(
        {
            0: [None, None, None, None],
            1: [None, None, None, None],
            2: [None, None, "2023", "Al Hoceima"],
            3: [None, None, "2022", "1716"],
        }
    )

    _, years_2021 = find_year_header_row(grid_2021)
    _, years_2023 = find_year_header_row(grid_2023)

    assert years_2021 == {1: 2021, 2: 2020}
    assert years_2023 == {2: 2023, 3: 2022}


def test_find_year_header_row_echoue_sans_annee() -> None:
    with pytest.raises(ValueError, match="Aucune ligne"):
        find_year_header_row(pd.DataFrame({0: ["a", "b"], 1: ["c", "d"]}))


def test_parse_registrations_ignore_regions_et_totaux() -> None:
    """Les lignes de region et de total ne doivent pas etre comptees comme des centres."""
    # Reproduit la structure reelle : ligne d'en-tete "Total / Véhicules ...",
    # puis une region, ses centres, puis le total general.
    grid = pd.DataFrame(
        {
            0: [None, None, REGION_NAMES[0], "Centre A", "Centre B", "Total général"],
            1: [None, "Total", "300", "200", "100", "300"],
            2: [None, "Véhicules", "60", "40", "20", "60"],
            3: [None, "Voitures", "200", "150", "50", "200"],
            4: [None, "Motocy-", "40", "10", "30", "40"],
        }
    )

    panel, report = parse_registrations(grid, 2021)

    assert set(panel["center"]) == {"Centre A", "Centre B"}
    assert report["centers"] == 2
    assert report["regions"] == 1
    # Centre A = 40+150+10 = 200 ; Centre B = 20+50+30 = 100
    assert report["sum_centers"] == 300
    assert report["declared_total"] == 300
    assert set(panel["category"]) == {"voitures_tourisme", "vehicules_utilitaires", "motocyclettes"}


def test_parse_national_fleet_utilise_la_nomenclature_partagee() -> None:
    grid = pd.DataFrame(
        {
            0: [None, "Motocyclettes", "Voitures de tourisme", "Véhicules utilitaires", "Total"],
            1: [None, "10", "100", "50", "160"],
            2: [None, "20", "200", "100", "320"],
        }
    )
    grid.iloc[0, 1] = "2022"
    grid.iloc[0, 2] = "2023"

    fleet = parse_national_fleet(grid)

    assert set(fleet["category"]) == {
        "motocyclettes",
        "voitures_tourisme",
        "vehicules_utilitaires",
        "total",
    }
    assert fleet[fleet.category == "total"]["fleet"].sum() == 480
