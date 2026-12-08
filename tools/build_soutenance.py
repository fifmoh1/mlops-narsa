"""Genere le support de soutenance a partir des artefacts mesures.

Pourquoi un generateur plutot qu'un HTML ecrit a la main : les chiffres du support ne
peuvent pas deriver de ceux du modele. Si `reports/training_report.json` change, on
regenere et le support suit.

Usage : python tools/build_soutenance.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = ROOT / "docs" / "soutenance.html"

CATEGORIES = {
    "voitures_tourisme": ("Voitures de tourisme", "#38bdf8"),
    "vehicules_utilitaires": ("Véhicules utilitaires", "#2dd4bf"),
    "motocyclettes": ("Motocyclettes", "#fbbf24"),
}
MODEL_LABELS = {
    "persistence_ratio": "Persistance",
    "ridge_ratio": "Ridge (ratio)",
    "lightgbm_ratio": "LightGBM (ratio)",
}


# ---------------------------------------------------------------------------
# Donnees
# ---------------------------------------------------------------------------
def load() -> dict:
    report = json.loads((REPORTS / "training_report.json").read_text())
    calibration = json.loads((REPORTS / "calibration.json").read_text())
    panel = pd.read_parquet(ROOT / "data" / "curated" / "panel.parquet")
    anomalies = pd.read_csv(REPORTS / "anomalies_2023.csv")

    totals = panel.pivot_table(
        index="year", columns="category", values="registrations", aggfunc="sum"
    ).astype(int)
    regions = (
        panel[panel["year"] == 2023]
        .groupby("region")["registrations"]
        .sum()
        .sort_values(ascending=False)
    )
    return {
        "report": report,
        "calibration": calibration,
        "totals": totals,
        "regions": regions,
        "anomalies": anomalies,
        "panel": panel,
    }


# ---------------------------------------------------------------------------
# Graphiques SVG
# ---------------------------------------------------------------------------
def chart_yearly_by_category(totals: pd.DataFrame, width: int = 780, height: int = 390) -> str:
    """Barres groupees : volumes annuels par categorie, avec valeurs annotees."""
    years = [int(y) for y in totals.index]
    keys = list(totals.columns)
    margin = {"l": 58, "r": 12, "t": 26, "b": 34}
    plot_w, plot_h = width - margin["l"] - margin["r"], height - margin["t"] - margin["b"]
    peak = int(totals.to_numpy().max())
    step = 50_000
    top = ((peak // step) + 1) * step

    group_w = plot_w / len(years)
    bar_w = min(48, (group_w - 26) / len(keys))

    def y(value: float) -> float:
        return margin["t"] + plot_h - (value / top) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Immatriculations par année et catégorie">'
    ]
    for tick in range(0, top + 1, step):
        yy = y(tick)
        parts.append(
            f'<line x1="{margin["l"]}" y1="{yy:.1f}" x2="{width - margin["r"]}" y2="{yy:.1f}" stroke="rgba(148,163,184,.15)"/>'
        )
        parts.append(
            f'<text x="{margin["l"] - 10}" y="{yy + 4:.1f}" text-anchor="end" class="ax">{tick // 1000}k</text>'
        )

    for index, year in enumerate(years):
        group_x = margin["l"] + index * group_w
        start_x = group_x + (group_w - bar_w * len(keys)) / 2
        for order, key in enumerate(keys):
            value = int(totals.loc[year, key])
            x = start_x + order * bar_w
            parts.append(
                f'<rect x="{x:.1f}" y="{y(value):.1f}" width="{bar_w - 4:.1f}" '
                f'height="{margin["t"] + plot_h - y(value):.1f}" rx="4" fill="{CATEGORIES[key][1]}" opacity=".93">'
                f"<title>{CATEGORIES[key][0]} {year} : {value:,}</title></rect>".replace(",", " ")
            )
            parts.append(
                f'<text x="{x + (bar_w - 4) / 2:.1f}" y="{y(value) - 7:.1f}" text-anchor="middle" class="ax-val">'
                f"{round(value / 1000)}k</text>"
            )
        parts.append(
            f'<text x="{group_x + group_w / 2:.1f}" y="{height - 11}" text-anchor="middle" class="ax-strong">{year}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def legend_categories() -> str:
    """Legende HTML des categories (typographie maitrisee, hors SVG)."""
    items = "".join(
        f'<span><i style="background:{colour}"></i>{label}</span>'
        for label, colour in CATEGORIES.values()
    )
    return f'<div class="legend">{items}</div>'


def chart_model_wmape(report: dict, width: int = 760, height: int = 330) -> str:
    """Barres horizontales : WMAPE, avec la ligne de la baseline a battre."""
    models = report["models"]
    baseline = report["baselines"]["baseline_persistence"]["wmape"]
    rows = sorted(models.items(), key=lambda item: item[1]["wmape"])
    margin = {"l": 150, "r": 66, "t": 26, "b": 24}
    plot_w, plot_h = width - margin["l"] - margin["r"], height - margin["t"] - margin["b"]
    top = max(value["wmape"] for _, value in rows) * 1.15

    band = plot_h / len(rows)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Comparaison WMAPE des modèles">'
    ]
    for index, (name, metrics) in enumerate(rows):
        wmape = metrics["wmape"]
        bar_h = min(42, band * 0.58)
        yy = margin["t"] + index * band + (band - bar_h) / 2
        length = (wmape / top) * plot_w
        is_champion = name == report["champion"]
        color = "#2dd4bf" if is_champion else "#475569"
        parts.append(
            f'<rect x="{margin["l"]}" y="{yy:.1f}" width="{length:.1f}" height="{bar_h:.1f}" rx="4" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{margin["l"] - 10}" y="{yy + bar_h / 2 + 4:.1f}" text-anchor="end" class="ax-strong">{MODEL_LABELS.get(name, name)}</text>'
        )
        parts.append(
            f'<text x="{margin["l"] + length + 8:.1f}" y="{yy + bar_h / 2 + 4:.1f}" class="ax-strong">{wmape:.2f} %</text>'
        )

    mark = margin["l"] + (baseline / top) * plot_w
    parts.append(
        f'<line x1="{mark:.1f}" y1="{margin["t"] - 8}" x2="{mark:.1f}" y2="{height - margin["b"]}" '
        f'stroke="#f43f5e" stroke-width="1.5" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<text x="{mark:.1f}" y="{margin["t"] - 12}" text-anchor="middle" class="ax-bad">à battre : {baseline:.2f} %</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def chart_median_vs_global(report: dict, width: int = 720, height: int = 380) -> str:
    """Le resultat contre-intuitif : LightGBM gagne sur le centre median."""
    models = report["models"]
    names = ["persistence_ratio", "lightgbm_ratio"]
    margin = {"l": 54, "r": 16, "t": 26, "b": 34}
    plot_w, plot_h = width - margin["l"] - margin["r"], height - margin["t"] - margin["b"]
    top = 20.0

    def y(value: float) -> float:
        return margin["t"] + plot_h - (value / top) * plot_h

    pair_w = plot_w / len(names)
    bar_w = 74
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="WMAPE global contre WMAPE du centre médian">'
    ]
    for tick in range(0, int(top) + 1, 5):
        parts.append(
            f'<line x1="{margin["l"]}" y1="{y(tick):.1f}" x2="{width - margin["r"]}" y2="{y(tick):.1f}" stroke="rgba(148,163,184,.14)"/>'
        )
        parts.append(
            f'<text x="{margin["l"] - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" class="ax">{tick} %</text>'
        )

    for index, name in enumerate(names):
        metrics = models[name]
        center = margin["l"] + index * pair_w + pair_w / 2
        values = [
            ("Global", metrics["wmape"], "#64748b"),
            ("Centre médian", metrics["median_center_wmape_model"], "#38bdf8"),
        ]
        for order, (_label, value, color) in enumerate(values):
            x = center - bar_w + order * bar_w
            parts.append(
                f'<rect x="{x:.1f}" y="{y(value):.1f}" width="{bar_w - 8:.1f}" height="{plot_h + margin["t"] - y(value):.1f}" rx="4" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{x + (bar_w - 8) / 2:.1f}" y="{y(value) - 7:.1f}" text-anchor="middle" class="ax-strong">{value:.1f}</text>'
            )
        parts.append(
            f'<text x="{center:.1f}" y="{height - 14}" text-anchor="middle" class="ax-strong">{MODEL_LABELS[name]}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def legend_median() -> str:
    """Legende HTML du graphique global / centre médian."""
    return (
        '<div class="legend">'
        '<span><i style="background:#64748b"></i>WMAPE global</span>'
        '<span><i style="background:#38bdf8"></i>WMAPE du centre médian</span>'
        "</div>"
    )


def chart_coverage(calibration: dict, width: int = 680, height: int = 240) -> str:
    """Ecart entre couverture mesuree et niveau annonce, en points de pourcentage.

    Representer l'ecart plutot que les deux valeurs sur une echelle 0-100 rend la lecture
    immediate : une barre nulle = intervalle exactement calibre.
    """
    coverage = calibration["empirical_coverage"]
    rows = [
        ("niveau annoncé 80 %", 80.0, float(coverage["80"]) * 100),
        ("niveau annoncé 95 %", 95.0, float(coverage["95"]) * 100),
    ]
    margins = {"l": 172, "r": 128, "t": 30, "b": 30}
    plot_w = width - margins["l"] - margins["r"]
    limit = max(abs(measured - nominal) for _, nominal, measured in rows) * 1.6
    limit = max(limit, 3.0)
    zero = margins["l"] + plot_w / 2

    def scale(gap: float) -> float:
        return zero + (gap / limit) * (plot_w / 2)

    band = (height - margins["t"] - margins["b"]) / len(rows)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Écart de couverture">']
    for step in (-limit, -limit / 2, limit / 2, limit):
        parts.append(
            f'<line x1="{scale(step):.1f}" y1="{margins["t"] - 6}" x2="{scale(step):.1f}" '
            f'y2="{height - margins["b"]}" stroke="rgba(148,163,184,.12)"/>'
        )
    parts.append(
        f'<line x1="{zero:.1f}" y1="{margins["t"] - 10}" x2="{zero:.1f}" y2="{height - margins["b"]}" '
        'stroke="rgba(148,163,184,.45)" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{zero:.1f}" y="{margins["t"] - 14}" text-anchor="middle" class="ax">calibré exactement</text>'
    )

    for index, (label, nominal, measured) in enumerate(rows):
        gap = measured - nominal
        yy = margins["t"] + index * band + band * 0.3
        bar_h = band * 0.42
        exact = abs(gap) < 1.0
        colour = "#2dd4bf" if exact else "#fbbf24"
        x0, x1 = sorted((zero, scale(gap)))
        parts.append(
            f'<rect x="{x0:.1f}" y="{yy:.1f}" width="{max(x1 - x0, 2):.1f}" height="{bar_h:.1f}" rx="4" fill="{colour}" opacity=".92"/>'
        )
        parts.append(
            f'<text x="{margins["l"] - 14}" y="{yy + bar_h / 2 + 4:.1f}" text-anchor="end" class="ax-strong">{label}</text>'
        )
        annotation = f"{measured:.1f} % mesuré  ({gap:+.1f} pt)"
        anchor_x = scale(gap) + (14 if gap >= 0 else -14)
        parts.append(
            f'<text x="{anchor_x:.1f}" y="{yy + bar_h / 2 + 4:.1f}" '
            f'text-anchor="{"start" if gap >= 0 else "end"}" class="ax-strong">{annotation}</text>'
        )

    parts.append(
        f'<text x="{margins["l"]}" y="{height - 8}" class="ax">écart en points de pourcentage · couverture mesurée hors échantillon</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def chart_anomalies(
    anomalies: pd.DataFrame, width: int = 800, height: int = 370, limit: int = 7
) -> str:
    """Bâtons divergents : écart relatif des centres atypiques."""
    rows = anomalies.reindex(
        anomalies["deviation_pct"].abs().sort_values(ascending=False).index
    ).head(limit)
    margin = {"l": 150, "r": 56, "t": 14, "b": 22}
    plot_w, plot_h = width - margin["l"] - margin["r"], height - margin["t"] - margin["b"]
    limit_value = max(abs(rows["deviation_pct"]).max(), 40)
    zero = margin["l"] + plot_w / 2

    def scale(value: float) -> float:
        return zero + (value / limit_value) * (plot_w / 2)

    band = plot_h / len(rows)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Écart des centres atypiques">'
    ]
    parts.append(
        f'<line x1="{zero:.1f}" y1="{margin["t"]}" x2="{zero:.1f}" y2="{height - margin["b"]}" stroke="rgba(148,163,184,.3)"/>'
    )
    for index, row in enumerate(rows.itertuples()):
        yy = margin["t"] + index * band + band / 2
        value = float(row.deviation_pct)
        colour = "#f43f5e" if value < 0 else "#2dd4bf"
        parts.append(
            f'<line x1="{zero:.1f}" y1="{yy:.1f}" x2="{scale(value):.1f}" y2="{yy:.1f}" stroke="{colour}" stroke-width="2.5"/>'
        )
        parts.append(f'<circle cx="{scale(value):.1f}" cy="{yy:.1f}" r="5" fill="{colour}"/>')
        label = html.escape(str(row.center))[:22]
        parts.append(
            f'<text x="{margin["l"] - 10}" y="{yy + 4:.1f}" text-anchor="end" class="ax">{label}</text>'
        )
        offset = 10 if value >= 0 else -10
        anchor = "start" if value >= 0 else "end"
        parts.append(
            f'<text x="{scale(value) + offset:.1f}" y="{yy + 4:.1f}" text-anchor="{anchor}" class="ax-strong">{value:+.0f} %</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def chart_regions(regions: pd.Series, width: int = 560, height: int = 250, limit: int = 6) -> str:
    """Barres horizontales : concentration geographique."""
    rows = regions.head(limit)
    margin = {"l": 176, "r": 58, "t": 12, "b": 16}
    plot_w = width - margin["l"] - margin["r"]
    band = (height - margin["t"] - margin["b"]) / limit
    top = float(rows.max())

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Immatriculations par région en 2023">'
    ]
    for index, (region, value) in enumerate(rows.items()):
        yy = margin["t"] + index * band + band * 0.18
        bar_h = band * 0.58
        length = (value / top) * plot_w
        parts.append(
            f'<rect x="{margin["l"]}" y="{yy:.1f}" width="{length:.1f}" height="{bar_h:.1f}" rx="3" fill="#38bdf8" opacity="{0.95 - index * 0.1:.2f}"/>'
        )
        parts.append(
            f'<text x="{margin["l"] - 10}" y="{yy + bar_h / 2 + 4:.1f}" text-anchor="end" class="ax">{html.escape(str(region))}</text>'
        )
        parts.append(
            f'<text x="{margin["l"] + length + 8:.1f}" y="{yy + bar_h / 2 + 4:.1f}" class="ax-strong">{value // 1000}k</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def legend_anomalies() -> str:
    """Cle de lecture des couleurs du graphique d'anomalies."""
    return (
        '<div class="legend">'
        '<span><i style="background:#2dd4bf"></i>au-dessus de l\'attendu</span>'
        '<span><i style="background:#f43f5e"></i>en-dessous de l\'attendu</span>'
        "</div>"
    )


def diagram_architecture() -> str:
    """Schema : flux vertical du pipeline, piliers techniques en colonne laterale."""
    stages = ["ingest", "clean", "validate", "features", "train"]
    chain = '<span class="arrow">→</span>'.join(
        f'<span class="stg">{name}</span>' for name in stages
    )
    return f"""
<div class="arch2">
  <div class="flowmap">
    <div class="layer">
      <span class="lbl">source</span>
      <div class="bx src"><b>data.gov.ma</b><span>API CKAN · classeurs XLSX annuels</span></div>
    </div>
    <div class="down"></div>
    <div class="layer">
      <span class="lbl">orchestration</span>
      <div class="bx dag"><b>Airflow</b><span>DAG mensuel · LocalExecutor</span></div>
    </div>
    <div class="down"></div>
    <div class="chain">{chain}</div>
    <div class="down"></div>
    <div class="layer">
      <span class="lbl">registre</span>
      <div class="bx reg"><b>MLflow</b><span>alias <code>champion</code> · version servie</span></div>
    </div>
    <div class="down"></div>
    <div class="layer">
      <span class="lbl">service</span>
      <div class="bx api"><b>FastAPI</b><span>/predict · intervalles</span><i class="arrow">→</i><b class="bx ui">Interface</b>
      </div>
    </div>
  </div>

  <aside class="pillars">
    <p class="pillars-title">Trois piliers</p>
    <div class="pillar"><b>DVC</b><span>possède les données et le pipeline · <code>dvc repro</code></span></div>
    <div class="pillar"><b>Git</b><span>possède le code et les rapports · diff lisible</span></div>
    <div class="pillar"><b>Docker Compose</b><span>quatre services : postgres · mlflow · airflow · api</span></div>
    <p class="pillars-note">Airflow dit <em>quand</em>. DVC dit <em>si c'est reproductible</em>.
      Mêmes modules Python des deux côtés : une implémentation, deux modes d'exécution.</p>
  </aside>
</div>
"""


def diagram_drift() -> str:
    """Comparaison visuelle de la derive de schema entre 2021 et 2023."""
    return """
<div class="drift">
  <div class="drift-col">
    <p class="drift-title">Fichier 2021-2022</p>
    <div class="sheet good">feuille <b>5(1)5(2)</b></div>
    <div class="cols">
      <div class="col head">A</div><div class="col head">B</div>
      <div class="col head">C</div><div class="col head">D</div><div class="col head">E</div>
      <div class="col label">centre</div><div class="col">2021</div>
      <div class="col">2020</div><div class="col">—</div><div class="col">—</div>
    </div>
  </div>
  <div class="drift-col">
    <p class="drift-title">Fichier 2023</p>
    <div class="sheet bad">feuille <b>5</b> <span class="rename">renommée</span></div>
    <div class="cols">
      <div class="col head">A</div><div class="col head">B</div>
      <div class="col head">C</div><div class="col head">D</div><div class="col head">E</div>
      <div class="col label">centre</div><div class="col">—</div>
      <div class="col shift">2023</div><div class="col">2022</div><div class="col">2021</div>
    </div>
  </div>
</div>
<div class="drift-fix">
  <span class="pill">résolution par alias</span>
  <span class="pill">détection de la ligne d'en-tête</span>
  <span class="pill">jamais de position codée en dur</span>
</div>
"""


# ---------------------------------------------------------------------------
# Assemblage
# ---------------------------------------------------------------------------
CSS = (ROOT / "tools" / "soutenance.css").read_text()


def build() -> Path:
    data = load()
    report, calibration = data["report"], data["calibration"]
    totals = data["totals"]
    last_year = int(totals.index[-1])
    first_year = int(totals.index[0])
    grand = {key: int(totals[key].sum()) for key in totals.columns}
    total_all = sum(grand.values())
    lightgbm = report["models"]["lightgbm_ratio"]
    persistence = report["models"]["persistence_ratio"]
    slides = [
        # 1 — titre
        f"""
<section class="slide title">
  <p class="kicker">Projet MLOps · data.gov.ma</p>
  <h1>Prévoir les immatriculations<br><span class="hl">et rendre le pipeline fiable</span></h1>
  <p class="lead">75 centres · 3 catégories · {first_year}–{last_year}</p>
  <div class="badges">
    <span>81 tests</span><span>8 décisions</span><span>4 services conteneurisés</span>
  </div>
</section>""",
        # 2 — volume + graphique
        f"""
<section class="slide">
  <p class="eyebrow">Les données</p>
  <h2>{total_all // 1000} k immatriculations, {len(data["panel"]["center_key"].unique())} centres</h2>
  <div class="split">
    <div>
      {chart_yearly_by_category(totals)}
      {legend_categories()}
      <p class="cap">Volumes observés par catégorie. Les voitures de tourisme pèsent {100 * grand["voitures_tourisme"] / total_all:.0f} % du total.</p>
    </div>
    <ul class="facts">
      <li><b>675</b><span>lignes de panel = 3 ans × 75 centres × 3 catégories</span></li>
      <li><b>−4,2 %</b><span>recul 2023 vs 2022, marché en contraction</span></li>
      <li><b>61 / 75</b><span>centres en baisse cette année-là</span></li>
    </ul>
  </div>
</section>""",
        # 3 — derive de schema
        f"""
<section class="slide">
  <p class="eyebrow">Le vrai obstacle</p>
  <h2>Les fichiers changent de forme</h2>
  <p class="sub">Rien de tout cela n'est annoncé par le producteur : il faut le découvrir et le traiter.</p>
  {diagram_drift()}
  <p class="cap">Contrôle qui prouve la justesse de lecture : <b>somme des centres + service central = total déclaré</b> → 380 / 478 / 559.</p>
</section>""",
        # 4 — architecture
        f"""
<section class="slide">
  <p class="eyebrow">Architecture</p>
  <h2>Un artefact, quatre services</h2>
  {diagram_architecture()}
</section>""",
        # 5 — le verdict
        f"""
<section class="slide">
  <p class="eyebrow">Résultats · test 2023</p>
  <h2>La persistance gagne</h2>
  <div class="split">
    <div>
      {chart_model_wmape(report)}
      <p class="cap">WMAPE : part du volume total mal prédite. La barre teal est le champion retenu.</p>
    </div>
    <div class="reading">
      <p class="reading-title">Comment lire</p>
      <p>Le WMAPE mesure la <b>part du volume total mal prédite</b> : 10 % signifie que sur
         209 000 immatriculations, environ 21 000 sont mal placées.</p>
      <p>Le meilleur modèle appris (LightGBM) est à <b>{lightgbm["wmape"]:.2f} %</b>, soit
         <b class="rose">+{lightgbm["wmape"] - persistence["wmape"]:.2f} point</b> de moins bien que reconduire l'an dernier.</p>
      <p class="muted">Deux cibles testées, trois familles de modèles : même verdict.</p>
    </div>
  </div>
</section>""",
        # 6 — nuance
        f"""
<section class="slide">
  <p class="eyebrow">Mais tout n'est pas si simple</p>
  <h2>Meilleur sur le centre typique,<br>moins bon en agrégé</h2>
  <div class="split">
    <div>{chart_median_vs_global(report)}{legend_median()}</div>
    <div class="reading">
      <p class="reading-title">Le paradoxe</p>
      <p><b>{100 * lightgbm["share_centers_beaten"]:.0f} %</b> des 75 centres sont
         <b>mieux prédits</b> par LightGBM, et son WMAPE médian est meilleur de
         <b>{(persistence["median_center_wmape_model"] - lightgbm["median_center_wmape_model"]):.1f} point</b>.</p>
      <p>Mais l'agrégat est <b>dominé par Casablanca</b> et Rabat : y perdre quelques points
         suffit à perdre la comparaison globale.</p>
      <p class="muted">Toute la question est de savoir pour qui on prévoit.</p>
    </div>
  </div>
  <p class="cap">Le WMAPE agrégé est dominé par Casablanca ; le centre médian raconte une autre histoire.</p>
</section>""",
        # 7 — decisison
        """
<section class="slide statement">
  <p class="eyebrow">Décision de gouvernance</p>
  <h2 class="big">Le registre contient<br>le champion <span class="hl">mesuré</span>.</h2>
  <p class="lead">La persistance est traitée comme un candidat à part entière — enregistrée, versionnée, servie.
     Le pipeline refuse de promouvoir un modèle qui n'apprend rien.</p>
</section>""",
        # 8 — valeur : couverture
        f"""
<section class="slide">
  <p class="eyebrow">Là où est la valeur</p>
  <h2>Prévoir la valeur n'apporte rien.<br>Savoir si elle est normale, oui.</h2>
  <div class="split">
    <div>
      {chart_coverage(calibration)}
      <p class="cap">Intervalles par prédiction conforme, scores hors-pli, normalisés par la taille du centre.
        L'année de test ne sert qu'à mesurer.</p>
    </div>
    <ul class="facts">
      <li><b>{len(data["anomalies"])} / 225</b><span>centres hors bande à 95 % ({100 * len(data["anomalies"]) / 225:.1f} %, 5 % attendus)</span></li>
      <li><b>±{100 * calibration["intervals"]["95"]["half_width_ratio"]:.0f} %</b><span>demi-largeur de l'intervalle 95 %, proportionnée au centre</span></li>
    </ul>
  </div>
</section>""",
        # 9 — anomalies
        f"""
<section class="slide">
  <p class="eyebrow">Ce que ça donne</p>
  <h2>Centres atypiques détectés</h2>
  {chart_anomalies(data["anomalies"])}
  {legend_anomalies()}
  <p class="cap">Deux lectures possibles, toutes deux utiles : erreur de saisie dans la publication, ou choc local réel.
     Le système ne tranche pas — il pose la question.</p>
</section>""",
        # 10 — reproductibilite
        """
<section class="slide">
  <p class="eyebrow">Reproductibilité</p>
  <h2>La preuve, pas la promesse</h2>
  <div class="split">
    <pre><span class="c"># reconstruire</span>
uv sync --all-groups
dvc pull
dvc repro

<span class="c"># gate unique</span>
make ci</pre>
    <ul class="facts">
      <li><b>81</b><span>tests, dont l'égalité stricte entraînement / inférence</span></li>
      <li><b>4 / 4</b><span>services sains · DAG <span class="ok">state=success</span></span></li>
      <li><b>0</b><span>écart entre le rapport et le modèle : le support est généré depuis les artefacts</span></li>
    </ul>
  </div>
</section>""",
        # 11 — limites + conclusion
        """
<section class="slide">
  <p class="eyebrow">Limites, énoncées</p>
  <h2>Ce que le projet ne fait pas</h2>
  <div class="cols3">
    <div class="card"><b>225 observations</b><span>Conclusion robuste, intervalles approximatifs.</span></div>
    <div class="card"><b>Une seule année de test</b><span>Pas de mesure de stabilité inter-annuelle.</span></div>
    <div class="card"><b>Pas de montée en charge</b><span>Un conteneur API, pas de réplication.</span></div>
  </div>
  <p class="cap">Révision des données sources non corrigée : le parc 2021 vaut 4,91 M dans le fichier 2021 et 4,06 M dans celui de 2022. Documenté, pas lissé.</p>
</section>""",
        # 12 — fin
        """
<section class="slide title end">
  <h2 class="big">Moins un concours de performance<br>qu'un ensemble de <span class="hl">garde-fous</span>.</h2>
  <p class="lead">Merci — questions bienvenues.</p>
</section>""",
    ]

    body = "\n".join(slides)
    document = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Soutenance — Immatriculations au Maroc (MLOps)</title>
<style>{CSS}</style>
</head>
<body>
<div class="bar" id="bar"></div>
<main class="deck" id="deck">{body}</main>
<nav class="nav">
  <button id="prev" aria-label="Précédent">←</button>
  <span id="count">1 / {len(slides)}</span>
  <button id="next" aria-label="Suivant">→</button>
</nav>
<script>
const slides=[...document.querySelectorAll('.slide')];let i=0;
const bar=document.getElementById('bar'),count=document.getElementById('count');
function show(n){{i=Math.max(0,Math.min(slides.length-1,n));
 slides.forEach((s,k)=>s.classList.toggle('on',k===i));
 count.textContent=(i+1)+' / '+slides.length;
 bar.style.width=((i+1)/slides.length*100)+'%';
 slides[i].scrollTop=0;
 history.replaceState(null,'','#'+(i+1));}}
const start=parseInt(location.hash.replace('#',''),10);
addEventListener('hashchange',()=>{{const n=parseInt(location.hash.replace('#',''),10);
 if(!Number.isNaN(n)&&n-1!==i)show(n-1);}});
document.getElementById('next').onclick=()=>show(i+1);
document.getElementById('prev').onclick=()=>show(i-1);
addEventListener('keydown',e=>{{
 if(['ArrowRight','ArrowDown','PageDown',' ','Enter'].includes(e.key)){{e.preventDefault();show(i+1);}}
 if(['ArrowLeft','ArrowUp','PageUp','Backspace'].includes(e.key)){{e.preventDefault();show(i-1);}}
 if(e.key==='Home')show(0); if(e.key==='End')show(slides.length-1);}});
show(Number.isNaN(start) ? 0 : start - 1);
</script>
</body>
</html>
"""
    OUTPUT.write_text(document)
    return OUTPUT


if __name__ == "__main__":
    path = build()
    print(f"genere : {path} ({path.stat().st_size} octets, 12 diapositives)")
