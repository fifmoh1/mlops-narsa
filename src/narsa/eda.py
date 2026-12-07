"""Analyse exploratoire des donnees curees (sorties dans `reports/`).

Produit :

- `reports/figures/*.png` : quatre figures de synthese ;
- `reports/analyse_exploratoire.md` : note de synthese en francais.

L'analyse est un *script* et non un notebook : elle est ainsi reproductible,
executable en CI et versionnable sans conflits de cellules. `make eda` la lance.

Usage :
    python -m narsa.eda
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from narsa.clean import CATEGORIES
from narsa.config import DATA_CURATED, FIGURES_DIR, REPORTS_DIR
from narsa.features import build_features

logger = logging.getLogger(__name__)

SUMMARY_PATH = REPORTS_DIR / "analyse_exploratoire.md"

LABELS = {
    "voitures_tourisme": "Voitures de tourisme",
    "vehicules_utilitaires": "Véhicules utilitaires",
    "motocyclettes": "Motocyclettes",
}


def fig_registrations_by_year(panel: pd.DataFrame) -> str:
    """Evolution annuelle des immatriculations par categorie."""
    data = panel.pivot_table(
        index="year", columns="category", values="registrations", aggfunc="sum"
    )[list(CATEGORIES)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    data.plot(kind="bar", ax=ax, width=0.75)
    ax.set_title("Immatriculations par catégorie et par année")
    ax.set_xlabel("Année")
    ax.set_ylabel("Nombre d'immatriculations")
    ax.legend([LABELS[c] for c in data.columns], loc="upper right", fontsize=8)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = FIGURES_DIR / "immatriculations_par_annee.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


def fig_top_centers(panel: pd.DataFrame, year: int = 2023, top: int = 15) -> str:
    """Centres d'immatriculation les plus importants sur la derniere annee."""
    data = (
        panel[panel["year"] == year]
        .groupby("center")["registrations"]
        .sum()
        .sort_values(ascending=False)
        .head(top)
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    data.sort_values().plot(kind="barh", ax=ax, color="#2b6cb0")
    ax.set_title(f"Top {top} des centres d'immatriculation ({year})")
    ax.set_xlabel("Immatriculations (toutes catégories)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    path = FIGURES_DIR / "top_centres_2023.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


def fig_region_share(panel: pd.DataFrame, year: int = 2023) -> str:
    """Poids de chaque region dans les immatriculations."""
    data = (
        panel[panel["year"] == year]
        .groupby("region")["registrations"]
        .sum()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    data.sort_values().plot(kind="barh", ax=ax, color="#2f855a")
    ax.set_title(f"Immatriculations par région ({year})")
    ax.set_xlabel("Immatriculations")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    path = FIGURES_DIR / "immatriculations_par_region_2023.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


def fig_yoy_change(panel: pd.DataFrame) -> str:
    """Variation annuelle par centre : illustre l'heterogeneite des trajectoires."""
    totals = panel.groupby(["center", "year"])["registrations"].sum().unstack()
    change = (totals[2023] / totals[2022] - 1) * 100
    change = change.dropna().sort_values()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#c53030" if value < 0 else "#2f855a" for value in change]
    ax.bar(range(len(change)), change.values, color=colors, width=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Variation des immatriculations par centre, 2022 → 2023")
    ax.set_ylabel("Variation (%)")
    ax.set_xlabel(f"{len(change)} centres (triés par variation)")
    ax.set_xticks([])
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = FIGURES_DIR / "variation_2022_2023.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


def write_summary(panel: pd.DataFrame, features: pd.DataFrame, figures: list[str]) -> None:
    """Redige la note de synthese en francais."""
    totals = panel.groupby("year")["registrations"].sum()
    by_category = panel.groupby("category")["registrations"].sum().sort_values(ascending=False)
    top_regions = (
        panel[panel["year"] == 2023]
        .groupby("region")["registrations"]
        .sum()
        .sort_values(ascending=False)
    )
    yoy = (totals[2023] / totals[2022] - 1) * 100
    change = (
        panel.groupby(["center", "year"])["registrations"]
        .sum()
        .unstack()
        .pipe(lambda df: df[2023] / df[2022] - 1)
    ).dropna()

    lines = [
        "# Analyse exploratoire — immatriculations de véhicules (NARSA)",
        "",
        "> Note générée automatiquement par `python -m narsa.eda`.",
        "",
        "## 1. Volumétrie",
        "",
        f"- Panel : **{len(panel)} lignes** = {panel['year'].nunique()} années × "
        f"{panel['center'].nunique()} centres × {panel['category'].nunique()} catégories.",
        "- Permis de conduire : historique plus long (2020-2023) grâce au recouvrement des "
        "colonnes-années dans les classeurs.",
        "",
        "## 2. Tendances",
        "",
        "| Année | Immatriculations |",
        "|---|---|",
    ]
    lines += [f"| {year} | {value:,} |".replace(",", " ") for year, value in totals.items()]
    lines += [
        "",
        f"L'année 2023 est en **{yoy:+.1f} %** par rapport à 2022. Le marché se contracte, "
        "ce qui rend la baseline de persistance plus difficile à battre en période de baisse.",
        "",
        "| Catégorie | Total 2021-2023 | Part |",
        "|---|---|---|",
    ]
    grand_total = by_category.sum()
    lines += [
        f"| {LABELS[category]} | {value:,} | {100 * value / grand_total:.1f} % |".replace(",", " ")
        for category, value in by_category.items()
    ]

    lines += [
        "",
        "## 3. Concentration géographique",
        "",
        "Les cinq premières régions concentrent "
        f"**{100 * top_regions.head(5).sum() / top_regions.sum():.1f} %** des immatriculations.",
        "",
        "| Région | Immatriculations 2023 |",
        "|---|---|",
    ]
    lines += [
        f"| {region} | {value:,} |".replace(",", " ")
        for region, value in top_regions.head(6).items()
    ]

    lines += [
        "",
        "## 4. Hétérogénéité des trajectoires",
        "",
        f"- Variation 2022 → 2023 par centre : médiane **{100 * change.median():+.1f} %**, "
        f"minimum **{100 * change.min():+.1f} %**, maximum **{100 * change.max():+.1f} %**.",
        f"- {(change < 0).sum()} centres sur {len(change)} sont en baisse.",
        "- Conséquence pour la modélisation : une moyenne nationale unique serait très "
        "mauvaise ; les variables propres au centre (retard, part de catégorie) sont "
        "indispensables.",
        "",
        "## 5. Conséquences pour la modélisation",
        "",
        f"- Seules **{features['year'].nunique()} années cibles** sont prédictibles "
        f"({', '.join(str(y) for y in sorted(features['year'].unique()))}), soit "
        f"{len(features)} observations : les modèles doivent être **fortement régularisés**.",
        "- Les variables de retard (`registrations_lag1`) et le parc national sont "
        "disponibles pour toutes les lignes ; les permis de conduire manquent pour quelques "
        "centres (imputation nécessaire).",
        "- L'évaluation doit se faire **par année cible** et face à une baseline de "
        "persistance, jamais en validation croisée aléatoire.",
        "",
        "## 6. Figures",
        "",
    ]
    lines += [f"![{name}](figures/{name})" for name in figures]
    lines.append("")

    SUMMARY_PATH.write_text("\n".join(lines))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(DATA_CURATED / "panel.parquet")
    licenses = pd.read_parquet(DATA_CURATED / "licenses.parquet")
    fleet = pd.read_parquet(DATA_CURATED / "fleet_national.parquet")
    features = build_features(panel, licenses, fleet)

    figures = [
        fig_registrations_by_year(panel),
        fig_top_centers(panel),
        fig_region_share(panel),
        fig_yoy_change(panel),
    ]
    write_summary(panel, features, figures)

    features.to_parquet(DATA_CURATED / "features.parquet", index=False)
    logger.info("figures : %s", ", ".join(figures))
    logger.info("synthese : %s", SUMMARY_PATH)
    logger.info("features : %s", DATA_CURATED / "features.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
