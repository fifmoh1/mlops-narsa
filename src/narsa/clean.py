"""Nettoyage des feuilles brutes NARSA vers un panel tabulaire exploitable.

Ce module decode les trois difficultes structurelles des classeurs NARSA :

1. **En-tetes multi-lignes et bilingues FR/AR** : la ligne d'en-tete utile n'est pas
   la premiere ; il faut la localiser.
2. **Lignes de regions intercalees** : dans la feuille des immatriculations par centre,
   chaque region precede ses centres. La region d'un centre est donc heritee du contexte.
3. **Colonnes d'annees qui se decalent** : dans la feuille des permis, l'annee occupe une
   colonne differente selon le fichier (B en 2021, C en 2022, C en 2023...). On detecte
   donc l'annee depuis la ligne d'en-tete au lieu de coder la position en dur.

Sorties (`data/curated/`) :
    panel.parquet           # year x centre x categorie -> immatriculations  (cible principale)
    licenses.parquet        # year x centre -> permis delivres               (cible secondaire)
    fleet_national.parquet  # year x categorie -> parc national              (variable auxiliaire)
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from narsa.config import DATA_CURATED, DATA_INTERIM, YEARS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Referentiels
# ---------------------------------------------------------------------------
#: Les 12 regions du Royaume (noms canoniques, espaces normalises).
REGION_NAMES: tuple[str, ...] = (
    "Tanger - Tétouan - Al Hoceima",
    "Oriental",
    "Fès - Meknès",
    "Rabat - Salé - Kénitra",
    "Béni Mellal - Khénifra",
    "Casablanca - Settat",
    "Marrakech - Safi",
    "Drâa - Tafilalet",
    "Souss - Massa",
    "Guelmim - Oued Noun",
    "Laâyoune - Sakia El Hamra",
    "Dakhla - Oued Ed-Dahab",
)

#: Categories de vehicules retenues comme cible (on exclut la colonne "Total").
CATEGORIES: dict[str, str] = {
    "voitures_tourisme": "Voitures de tourisme",
    "vehicules_utilitaires": "Véhicules utilitaires",
    "motocyclettes": "Motocyclettes",
}

#: Colonne (0-indexee) -> nom de categorie, dans la feuille "immatriculations par centre".
#: Col 1 = total, 2 = utilitaires, 3 = tourisme, 4 = motocyclettes (cf. ligne d'en-tete).
CENTER_CATEGORY_COLUMNS: dict[int, str] = {
    2: "vehicules_utilitaires",
    3: "voitures_tourisme",
    4: "motocyclettes",
}

#: Libelles a exclure de la liste des centres.
EXCLUDED_ROW_PREFIXES: tuple[str, ...] = ("total", "service central")

SHEET_FILES: dict[str, str] = {
    "registrations": "registrations_by_center.parquet",
    "licenses": "driving_licenses_by_center.parquet",
    "fleet": "fleet_registrations_by_category.parquet",
}


# ---------------------------------------------------------------------------
# Utilitaires de normalisation
# ---------------------------------------------------------------------------
def slugify(value: Any) -> str:
    """Normalise un libelle : sans accents, sans ponctuation, minuscules.

    Utilise comme cle de jointure stable entre les fichiers annuels.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


#: Libelles de parc -> cle de categorie (nomenclature alignee sur `CATEGORIES`).
FLEET_LABELS: dict[str, str] = {
    "motocyclettes": "motocyclettes",
    "voitures de tourisme": "voitures_tourisme",
    "vehicules utilitaires": "vehicules_utilitaires",
    "total": "total",
}

_REGION_KEYS = {slugify(name) for name in REGION_NAMES}


def clean_label(value: Any) -> str | None:
    """Nettoie un libelle d'affichage (espaces multiples, ponctuation isolee)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text or None


def to_number(value: Any) -> float | None:
    """Convertit une cellule texte en nombre, en tolerant les artefacts de la NARSA.

    Les classeurs contiennent des valeurs comme ``2950056.333333335`` ou des espaces
    insecables : on nettoie avant conversion, et on renvoie ``None`` si impossible.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    text = text.replace(",", ".") if text.count(",") == 1 and "." not in text else text
    try:
        return float(text)
    except ValueError:
        return None


REGION_BY_KEY: dict[str, str] = {slugify(name): name for name in REGION_NAMES}


def is_region_row(label: str) -> bool:
    """Indique si la ligne est un en-tete de region (et non un centre)."""
    return slugify(label) in _REGION_KEYS


def _is_excluded_row(label: str) -> bool:
    key = slugify(label)
    return any(key.startswith(prefix) for prefix in EXCLUDED_ROW_PREFIXES)


# ---------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------
def load_grid(year: int, sheet: str) -> pd.DataFrame:
    """Charge une grille brute produite par ``narsa.ingest``."""
    path = DATA_INTERIM / str(year) / SHEET_FILES[sheet]
    if not path.exists():
        raise FileNotFoundError(f"Grille absente : {path} (lancer `python -m narsa.ingest`)")
    return pd.read_parquet(path)


def find_year_header_row(grid: pd.DataFrame) -> tuple[int, dict[int, int]]:
    """Localise la ligne d'en-tete contenant les annees et la correspondance colonne->annee.

    Retourne ``(index_ligne, {index_colonne: annee})``.

    Exemple : dans ``Trans.NARSA2021.xlsx`` (feuille 7) la ligne 3 porte
    ``{1: 2021, 2: 2020}``, alors que dans le fichier 2023 la meme information se
    trouve aux colonnes 2, 3 et 4.
    """
    for row_index in range(min(len(grid), 12)):
        years: dict[int, int] = {}
        for col_index, value in enumerate(grid.iloc[row_index]):
            number = to_number(value)
            if number is not None and 1990 <= number <= 2100 and float(number).is_integer():
                years[col_index] = int(number)
        if len(years) >= 2:
            return row_index, years
    raise ValueError("Aucune ligne d'en-tete contenant des annees n'a ete trouvee")


def _find_data_start_row(grid: pd.DataFrame) -> int:
    """Trouve la premiere ligne de donnees de la feuille des immatriculations.

    On se cale sur la derniere ligne d'en-tete : celle qui contient ``Total`` puis
    ``Véhicules`` dans les colonnes de valeurs.
    """
    for row_index in range(len(grid)):
        row = grid.iloc[row_index]
        if len(row) < 5:
            continue
        if slugify(row.iloc[1]) == "total" and slugify(row.iloc[2]).startswith("vehicules"):
            return row_index + 1
    raise ValueError("Ligne d'en-tete 'Total / Véhicules ...' introuvable")


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------
def parse_registrations(grid: pd.DataFrame, year: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Feuille 5 -> panel long ``region x centre x categorie`` pour une annee.

    Retourne le panel et un rapport de controle (sommes de coherence).
    """
    start = _find_data_start_row(grid)
    rows: list[dict[str, Any]] = []
    current_region: str | None = None
    totals: dict[str, float | None] = {}

    for row_index in range(start, len(grid)):
        row = grid.iloc[row_index]
        label = clean_label(row.iloc[0])
        if label is None:
            continue

        key = slugify(label)

        # Ligne de region : elle ouvre un bloc, ses valeurs sont un sous-total.
        if is_region_row(label):
            current_region = REGION_BY_KEY[slugify(label)]
            continue

        # Lignes de total / service central : conservees pour le controle, pas dans le panel.
        if _is_excluded_row(label):
            totals[key] = to_number(row.iloc[1])
            continue

        for col_index, category in CENTER_CATEGORY_COLUMNS.items():
            value = to_number(row.iloc[col_index])
            if value is None:
                continue
            rows.append(
                {
                    "year": year,
                    "region": current_region,
                    "center": label,
                    "center_key": slugify(label),
                    "category": category,
                    "registrations": int(round(value)),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"Feuille des immatriculations {year} : aucune donnee extraite")

    report = {
        "year": year,
        "centers": int(frame["center"].nunique()),
        "regions": int(frame["region"].nunique()),
        "rows": int(len(frame)),
        "declared_total": totals.get("total general"),
        "sum_centers": int(frame["registrations"].sum()),
    }
    return frame, report


def parse_driving_licenses(grid: pd.DataFrame) -> pd.DataFrame:
    """Feuille 7 -> série longue ``centre x annee`` des permis delivres.

    La feuille contient plusieurs annees : on detecte l'en-tete des annees et on fond
    toutes les colonnes-annees disponibles, ce qui allonge l'historique (2020-2023).
    """
    header_row, year_columns = find_year_header_row(grid)

    rows: list[dict[str, Any]] = []
    for row_index in range(header_row + 1, len(grid)):
        row = grid.iloc[row_index]
        label = clean_label(row.iloc[0])
        if label is None or _is_excluded_row(label) or is_region_row(label):
            continue

        for col_index, year in year_columns.items():
            if col_index >= len(row):
                continue
            value = to_number(row.iloc[col_index])
            if value is None:
                continue
            rows.append(
                {
                    "year": year,
                    "center": label,
                    "center_key": slugify(label),
                    "licenses": int(round(value)),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("Feuille des permis : aucune donnee extraite")

    # Un centre peut apparaitre deux fois pour une meme annee (region + centre) ;
    # on ne garde que la valeur maximale pour eviter les doublons de sous-totaux.
    return frame.drop_duplicates(subset=["year", "center_key"], keep="last")


def parse_national_fleet(grid: pd.DataFrame) -> pd.DataFrame:
    """Feuille 3-4 -> parc national par categorie et par annee."""
    header_row, year_columns = find_year_header_row(grid)

    rows: list[dict[str, Any]] = []
    for row_index in range(header_row + 1, len(grid)):
        row = grid.iloc[row_index]
        label = clean_label(row.iloc[0])
        if label is None:
            continue
        key = slugify(label)

        if key not in FLEET_LABELS:
            continue

        for col_index, year in year_columns.items():
            if col_index >= len(row):
                continue
            value = to_number(row.iloc[col_index])
            if value is None:
                continue
            rows.append(
                {
                    "year": year,
                    "category": FLEET_LABELS[key],
                    "fleet": int(round(value)),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("Feuille du parc : aucune donnee extraite")
    return frame.sort_values(["category", "year"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build() -> dict[str, Path]:
    """Construit les trois tables curees et les ecrit dans ``data/curated/``."""
    DATA_CURATED.mkdir(parents=True, exist_ok=True)

    panels: list[pd.DataFrame] = []
    licenses: list[pd.DataFrame] = []
    fleets: list[pd.DataFrame] = []
    reports: list[dict[str, Any]] = []

    for year in YEARS:
        logger.info("annee %d", year)

        panel_year, report = parse_registrations(load_grid(year, "registrations"), year)
        logger.info(
            "  immatriculations : %d lignes, %d centres, %d regions (somme=%d, total declare=%s)",
            report["rows"],
            report["centers"],
            report["regions"],
            report["sum_centers"],
            report["declared_total"],
        )
        panels.append(panel_year)
        reports.append(report)

        licenses.append(parse_driving_licenses(load_grid(year, "licenses")))
        fleets.append(parse_national_fleet(load_grid(year, "fleet")))

    panel = pd.concat(panels, ignore_index=True).sort_values(
        ["year", "region", "center", "category"]
    )
    licenses_frame = (
        pd.concat(licenses, ignore_index=True)
        .drop_duplicates(subset=["year", "center_key"])
        .sort_values(["year", "center"])
    )
    fleet_frame = (
        pd.concat(fleets, ignore_index=True)
        .drop_duplicates(subset=["year", "category"])
        .sort_values(["category", "year"])
    )

    outputs = {
        "panel": DATA_CURATED / "panel.parquet",
        "licenses": DATA_CURATED / "licenses.parquet",
        "fleet": DATA_CURATED / "fleet_national.parquet",
    }
    panel.to_parquet(outputs["panel"], index=False)
    licenses_frame.to_parquet(outputs["licenses"], index=False)
    fleet_frame.to_parquet(outputs["fleet"], index=False)

    # Rapport de nettoyage : sert de reference aux controles de `narsa.validate`.
    report_path = DATA_CURATED / "clean_report.json"
    report_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False))
    logger.info("rapport de nettoyage : %s", report_path)

    logger.info("panel : %s", panel.shape)
    logger.info(
        "permis : %s (annees %s)", licenses_frame.shape, sorted(licenses_frame.year.unique())
    )
    logger.info("parc  : %s", fleet_frame.shape)
    return outputs


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
