"""Validation des tables curees (Pandera + controles metier).

Deux niveaux :

1. **Schema** (Pandera) : types, valeurs autorisees, unicite, completude.
2. **Controles metier** : coherence comptable entre les tables et le total declare
   par la NARSA, egalite ``total = somme des categories`` pour le parc, et detection
   des ruptures de serie (revisions d'une publication a l'autre).

Ces controles sont volontairement stricts : ils doivent *echouer* si la NARSA change
la structure de ses fichiers. C'est ce qui rend le pipeline digne de confiance.

Usage :
    python -m narsa.validate
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

from narsa.clean import CATEGORIES, REGION_NAMES
from narsa.config import DATA_CURATED, PROJECT_ROOT, YEARS

logger = logging.getLogger(__name__)

REPORT_PATH = PROJECT_ROOT / "reports" / "validation_report.json"

#: Tolerance sur les ecarts d'arrondi (les classeurs publient des flottants).
ROUNDING_TOLERANCE = 5

CENTERS_PER_YEAR = 75
LICENSE_YEARS = (2020, 2021, 2022, 2023)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
PANEL_SCHEMA = DataFrameSchema(
    columns={
        "year": Column(int, Check.isin(list(YEARS)), nullable=False),
        "region": Column(str, Check.isin(list(REGION_NAMES)), nullable=False),
        "center": Column(str, Check.str_length(min_value=1), nullable=False),
        "center_key": Column(str, Check.str_length(min_value=1), nullable=False),
        "category": Column(str, Check.isin(list(CATEGORIES)), nullable=False),
        "registrations": Column(int, Check.ge(0), nullable=False),
    },
    checks=[
        Check(
            lambda df: not df.duplicated(subset=["year", "center_key", "category"]).any(),
            error="cle (year, center_key, category) non unique",
        ),
        Check(
            lambda df: (df.groupby("year")["center_key"].nunique() == CENTERS_PER_YEAR).all(),
            error=f"chaque annee doit contenir {CENTERS_PER_YEAR} centres",
        ),
        Check(
            lambda df: (df.groupby("center_key")["region"].nunique() == 1).all(),
            error="un centre est rattache a plusieurs regions",
        ),
    ],
    strict=True,
    coerce=True,
)

LICENSES_SCHEMA = DataFrameSchema(
    columns={
        "year": Column(int, Check.isin(list(LICENSE_YEARS)), nullable=False),
        "center": Column(str, Check.str_length(min_value=1), nullable=False),
        "center_key": Column(str, Check.str_length(min_value=1), nullable=False),
        "licenses": Column(int, Check.ge(0), nullable=False),
    },
    checks=[
        Check(
            lambda df: not df.duplicated(subset=["year", "center_key"]).any(),
            error="cle (year, center_key) non unique",
        )
    ],
    strict=True,
    coerce=True,
)

FLEET_SCHEMA = DataFrameSchema(
    columns={
        "year": Column(int, checks=[Check.ge(2000), Check.le(2100)], nullable=False),
        "category": Column(
            str,
            Check.isin(["motocyclettes", "vehicules_utilitaires", "voitures_tourisme", "total"]),
        ),
        "fleet": Column(int, Check.ge(0), nullable=False),
    },
    checks=[
        Check(
            lambda df: not df.duplicated(subset=["year", "category"]).any(),
            error="cle (year, category) non unique",
        )
    ],
    strict=True,
    coerce=True,
)


# ---------------------------------------------------------------------------
# Controles metier
# ---------------------------------------------------------------------------
def check_totals_consistency(panel: pd.DataFrame, clean_report: list[dict[str, Any]]) -> list[str]:
    """Verifie que ``somme(centres) + service central == total declare``.

    Les fichiers NARSA publient un "Total general" qui inclut une ligne
    "Service central" absente du detail par centre. On verifie donc l'egalite a
    l'ecart residuel pres.
    """
    problems: list[str] = []
    sums = panel.groupby("year")["registrations"].sum().to_dict()

    for entry in clean_report:
        year = int(entry["year"])
        declared = entry.get("declared_total")
        if declared is None:
            problems.append(f"{year}: total declare absent du rapport de nettoyage")
            continue
        residual = declared - sums.get(year, 0)
        if residual < 0 or residual > 2000:
            problems.append(
                f"{year}: ecart inattendu entre total declare ({declared:.0f}) "
                f"et somme des centres ({sums.get(year, 0)}) -> residu {residual:.0f}"
            )
    return problems


def check_fleet_additivity(fleet: pd.DataFrame) -> list[str]:
    """Verifie que le parc total est (a l'arrondi pres) la somme des categories."""
    problems: list[str] = []
    wide = fleet.pivot_table(index="year", columns="category", values="fleet", aggfunc="sum")
    if "total" not in wide.columns:
        return ["colonne 'total' absente du parc national"]

    categories = [c for c in wide.columns if c != "total"]
    for year, row in wide.iterrows():
        expected = row[categories].sum()
        gap = abs(expected - row["total"])
        if gap > ROUNDING_TOLERANCE:
            problems.append(
                f"{year}: parc total {row['total']:.0f} != somme categories {expected:.0f}"
            )
    return problems


def detect_series_breaks(fleet: pd.DataFrame, threshold: float = 0.10) -> list[dict[str, Any]]:
    """Signale les variations annuelles du parc superieures au seuil.

    Ces ruptures ne sont pas forcement des erreurs : la NARSA a revu sa definition du
    parc entre les publications 2021 et 2022. On les *documente* plutot que de les rejeter.
    """
    breaks: list[dict[str, Any]] = []
    total = fleet[fleet["category"] == "total"].sort_values("year")
    if total.empty:
        return breaks

    values = total.set_index("year")["fleet"].to_dict()
    years = sorted(values)
    for previous, current in zip(years, years[1:], strict=False):
        if values[previous] == 0:
            continue
        change = (values[current] - values[previous]) / values[previous]
        gap_years = current - previous
        if gap_years > 1:
            breaks.append(
                {
                    "from": previous,
                    "to": current,
                    "change_pct": round(change * 100, 2),
                    "reason": f"annees {previous + 1}-{current - 1} absentes de la publication",
                }
            )
        elif abs(change) >= threshold:
            breaks.append(
                {
                    "from": previous,
                    "to": current,
                    "change_pct": round(change * 100, 2),
                    "reason": "revision possible de la definition du parc entre publications",
                }
            )
    return breaks


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run() -> dict[str, Any]:
    """Valide les trois tables et ecrit un rapport JSON."""
    panel = pd.read_parquet(DATA_CURATED / "panel.parquet")
    licenses = pd.read_parquet(DATA_CURATED / "licenses.parquet")
    fleet = pd.read_parquet(DATA_CURATED / "fleet_national.parquet")
    clean_report = json.loads((DATA_CURATED / "clean_report.json").read_text())

    report: dict[str, Any] = {"schemas": {}, "business_checks": {}, "warnings": {}}

    PANEL_SCHEMA.validate(panel, lazy=True)
    LICENSES_SCHEMA.validate(licenses, lazy=True)
    FLEET_SCHEMA.validate(fleet, lazy=True)
    report["schemas"] = {
        "panel": {"rows": int(len(panel)), "status": "ok"},
        "licenses": {"rows": int(len(licenses)), "status": "ok"},
        "fleet": {"rows": int(len(fleet)), "status": "ok"},
    }

    total_problems = check_totals_consistency(panel, clean_report)
    fleet_problems = check_fleet_additivity(fleet)

    report["business_checks"] = {
        "totals_vs_declared": {
            "status": "ok" if not total_problems else "failed",
            "issues": total_problems,
        },
        "fleet_additivity": {
            "status": "ok" if not fleet_problems else "failed",
            "issues": fleet_problems,
        },
        "residual_service_central": {
            str(int(entry["year"])): int(
                entry["declared_total"] - panel[panel.year == entry["year"]].registrations.sum()
            )
            for entry in clean_report
            if entry.get("declared_total") is not None
        },
    }
    report["warnings"]["series_breaks"] = detect_series_breaks(fleet)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    if total_problems or fleet_problems:
        raise ValueError("; ".join(total_problems + fleet_problems))
    return report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    try:
        report = run()
    except Exception as exc:  # noqa: BLE001 - on veut un message lisible en CLI
        logger.error("validation echouee : %s", exc)
        return 1

    logger.info("validation OK -> %s", REPORT_PATH)
    for year, residual in report["business_checks"]["residual_service_central"].items():
        logger.info("  %s : service central = %d", year, residual)
    for warning in report["warnings"]["series_breaks"]:
        logger.warning(
            "  rupture %s->%s : %s%%", warning["from"], warning["to"], warning["change_pct"]
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
