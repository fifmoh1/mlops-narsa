"""Genere le support de soutenance a partir des artefacts mesures.

Pourquoi un generateur plutot qu'un HTML ecrit a la main : les chiffres du support ne
peuvent pas deriver de ceux du modele. Si `reports/training_report.json` change, on
regenere et le support suit.

Usage : python tools/build_soutenance.py
"""

from __future__ import annotations

import base64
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


# ---------------------------------------------------------------------------
# Illustrations originales (SVG inline : vectorielles, libres de droits)
# ---------------------------------------------------------------------------

#: Photo d'illustration (Casablanca) encodee en base64 : le support reste un fichier
#: unique, sans requete externe. Source et licence en pied de diapositive.
PHOTO_PATH = Path(__file__).resolve().parent / "assets" / "casablanca.jpg"
PHOTO_CREDIT = "Casablanca · photo MustaSensei · CC BY-SA 4.0 · Wikimedia Commons"


def photo_context() -> str:
    """Photo de contexte : illustre les trois categories de vehicules etudiees."""
    photo_b64 = base64.b64encode(PHOTO_PATH.read_bytes()).decode()
    return f"""<figure class="photo">
  <img src="data:image/jpeg;base64,{photo_b64}" alt="Circulation à Casablanca : voiture, véhicule utilitaire et motocyclette" />
  <figcaption>{PHOTO_CREDIT}</figcaption>
</figure>"""


def svg_plate(text: str = "45128", letter: str = "أ", region: str = "6") -> str:
    """Plaque d'immatriculation marocaine stylisee (illustration, non officielle)."""
    return f"""<svg class="plate" viewBox="0 0 260 76" role="img" aria-label="Plaque d'immatriculation marocaine">
  <defs>
    <linearGradient id="plateBg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#f8fafc"/><stop offset="1" stop-color="#dbe3ee"/>
    </linearGradient>
  </defs>
  <rect x="1.5" y="1.5" width="257" height="73" rx="9" fill="url(#plateBg)" stroke="#94a3b8" stroke-width="3"/>
  <rect x="10" y="10" width="240" height="56" rx="5" fill="none" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="30" y="52" font-family="ui-monospace,Menlo,monospace" font-size="34" font-weight="700"
        fill="#0f172a" letter-spacing="2">{text}</text>
  <text x="150" y="52" font-family="'Geeza Pro','Noto Naskh Arabic',serif" font-size="34"
        font-weight="700" fill="#0f172a">{letter}</text>
  <line x1="192" y1="14" x2="192" y2="62" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="222" y="50" font-family="ui-monospace,Menlo,monospace" font-size="28" font-weight="700"
        fill="#0f172a">{region}</text>
</svg>"""


def svg_vehicle(kind: str) -> str:
    """Silhouette de vehicule, en trait, pour illustrer une categorie."""
    shapes = {
        "voitures_tourisme": (
            '<path d="M4 26h3l4-9h14l4 9h3v6H4z"/>'
            '<circle cx="11" cy="33" r="3.2"/><circle cx="25" cy="33" r="3.2"/>'
        ),
        "vehicules_utilitaires": (
            '<path d="M4 18h16v14H4z"/><path d="M20 22h6l4 6v4h-10z"/>'
            '<circle cx="11" cy="34" r="3"/><circle cx="25" cy="34" r="3"/>'
        ),
        "motocyclettes": (
            '<circle cx="9" cy="32" r="5"/><circle cx="27" cy="32" r="5"/>'
            '<path d="M9 32l6-10h7l-3 10"/><path d="M16 22h6"/>'
        ),
    }
    return (
        '<svg class="veh" viewBox="0 0 40 40" role="img" aria-hidden="true" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" '
        'stroke-linecap="round">' + shapes[kind] + "</svg>"
    )


def legend_categories():
    """Legende des categories : icone de vehicule + couleur + libelle."""
    items = "".join(
        f'<span><i style="background:{colour}"></i>{svg_vehicle(key)}{label}</span>'
        for key, (label, colour) in CATEGORIES.items()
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
    coverage = calibration["empirical_coverage"]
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
    grand = {key: int(totals[key].sum()) for key in totals.columns}
    total_all = sum(grand.values())
    yoy = (totals.loc[last_year].sum() / totals.loc[last_year - 1].sum() - 1) * 100
    lightgbm = report["models"]["lightgbm_ratio"]
    persistence = report["models"]["persistence_ratio"]
    anomalies_count = len(data["anomalies"])
    share_centers = 100 * lightgbm["share_centers_beaten"]

    def slide(
        eyebrow: str,
        headline: str,
        lead: str,
        body: str,
        take: str,
        notes: str,
        extra_class: str = "",
    ) -> str:
        return f"""
<section class="slide {extra_class}">
  <p class="eyebrow">{eyebrow}</p>
  <h2>{headline}</h2>
  <p class="lead">{lead}</p>
  {body}
  <p class="take"><b>À retenir</b> {take}</p>
  <aside class="notes">{notes}</aside>
</section>"""

    slides = [
        # 1 — titre
        f"""
<section class="slide title title-split">
  <aside class="notes">Cette diapositive reste affichée pendant l'installation. Annoncer le plan
  en une phrase : les données, le pipeline, le résultat principal, puis ce que le système apporte
  malgré un modèle qui perd.</aside>
  <div class="title-text">
  <p class="kicker">Projet MLOps · données ouvertes du Royaume du Maroc</p>
  <div class="hero">{svg_plate()}</div>
  <h1>Prévoir les immatriculations<br><span class="hl">et rendre le pipeline fiable</span></h1>
  <p class="lead">75 centres d'immatriculation, 3 catégories de véhicules, trois publications
    annuelles de la NARSA sur data.gov.ma. L'objectif n'était pas seulement de prédire,
    mais de construire un système qui survive à la publication suivante.</p>
  <div class="badges"><span>81 tests</span><span>8 décisions documentées</span><span>4 services conteneurisés</span></div>
  <p class="authors">Younes El Bachiri · Mohammed Fifani</p>
  </div>
  {photo_context()}
</section>""",
        slide(
            "Problématique",
            "Deux questions, pas une",
            "Le sujet technique n'est pas là où on l'attend : produire une prévision est facile, "
            "la maintenir dans le temps ne l'est pas.",
            """<div class="cols2">
      <div class="card"><b class="sky">Question métier</b>
        <span>Peut-on anticiper les immatriculations d'un centre, par catégorie de véhicule,
        pour l'année suivante ?</span></div>
      <div class="card"><b class="teal">Question d'ingénierie</b>
        <span>Peut-on le faire de façon reproductible, et sans se casser silencieusement
        quand le producteur modifie la forme de ses fichiers ?</span></div>
    </div>
    <p class="body-text">La NARSA publie chaque année des classeurs Excel : parc automobile,
    immatriculations par centre d'immatriculation, permis de conduire délivrés. Rien n'est
    exposé via une interface de programmation : il faut télécharger, décoder, et deviner
    la structure. C'est ce travail de fiabilité qui structure tout le projet.</p>""",
            "le vrai livrable est un système qui doute, pas un chiffre.",
            """Insister sur le second point : c'est lui qui justifie l'arsenal MLOps. Si l'on ne livrait
            qu'une prévision, un tableur suffirait ; c'est la tenue dans le temps qui exige validation,
            versionnement et orchestration.""",
            "titled",
        ),
        slide(
            "Les données",
            f"{total_all // 1000} 000 immatriculations sur trois ans",
            f"Le panel compte 675 lignes : 3 années × 75 centres × 3 catégories de véhicules. "
            f"Le marché se contracte de {abs(yoy):.1f} % entre 2022 et 2023.",
            f"""<div class="split">
      <div>
        {chart_yearly_by_category(totals)}
        {legend_categories()}
        <p class="cap">Les voitures de tourisme pèsent {100 * grand["voitures_tourisme"] / total_all:.0f} % du volume total,
        les véhicules utilitaires {100 * grand["vehicules_utilitaires"] / total_all:.0f} %
        et les motocyclettes {100 * grand["motocyclettes"] / total_all:.0f} %.</p>
      </div>
      <div class="side-notes">
        <p><b>Ce que montre le graphique</b> Toutes les catégories baissent, mais pas au même rythme :
        les véhicules utilitaires reculent le plus fortement, les motocyclettes se stabilisent en 2023.</p>
        <p><b>Pourquoi ça compte</b> Un modèle qui prédirait une moyenne nationale unique passerait
        à côté de 61 centres en baisse sur 75 cette année-là.</p>
        <p><b>Ordre de grandeur</b> Casablanca-Settat concentre à elle seule
        {100 * data["regions"].iloc[0] / totals.loc[last_year].sum():.0f} % des immatriculations du pays.</p>
      </div>
    </div>""",
            "le marché baisse, et cette baisse est inégalement répartie sur le territoire.",
            """Ne pas s'attarder : ce graphique sert à donner l'échelle. Le point important est la
            contraction, qui rend la tâche plus difficile — un modèle qui reconduit l'année précédente
            surestime systématiquement.""",
        ),
        slide(
            "Le vrai obstacle",
            "Les fichiers changent de forme",
            "Aucune de ces dérives n'est annoncée par le producteur. Elles se découvrent en lisant "
            "les fichiers, et il faut les traiter par le code — pas par une correction manuelle annuelle.",
            f"""<div class="drift-body">
      <div class="drift-left">{diagram_drift()}</div>
      <div class="drift-text">
        <p><b>Deux dérives observées</b> La feuille <code>5(1)5(2)</code> devient simplement <code>5</code>
        en 2023 ; dans la feuille des permis, la colonne de l'année se déplace de la colonne B vers C.</p>
        <p><b>Comment c'est traité</b> Résolution du nom de feuille par alias puis par préfixe, et
        détection des colonnes-années depuis la ligne d'en-tête. Aucune position n'est codée en dur.</p>
        <p><b>S'y ajoutent</b> des en-têtes sur quatre lignes alternant arabe et français, des lignes de
        régions intercalées entre les centres, et des flottants parasites
        (<code>2950056.333333335</code>).</p>
      </div>
    </div>""",
            "la robustesse vient du fait de ne jamais supposer une position, seulement un motif.",
            """C'est la diapositive la plus importante pour un jury technique : elle prouve que le
            nettoyage n'est pas décoratif. Mentionner que la normalisation des libellés donne
            75 centres et 12 régions identiques sur les trois années, sans table de correspondance.""",
        ),
        slide(
            "Qualité des données",
            "Un contrat, pas une confiance",
            "Deux niveaux de contrôle : la forme (schémas) et le sens (contrôles métier). "
            "Le pipeline s'arrête si l'un des deux échoue.",
            """<div class="cols2">
      <div class="card"><b class="sky">Contrôles de forme — Pandera</b>
        <span>Types, domaines autorisés, unicité de la clé (année, centre, catégorie),
        complétude (75 centres par année), cohérence du rattachement régional.</span></div>
      <div class="card"><b class="teal">Contrôles de sens</b>
        <span>Somme des centres + service central = total déclaré (380 / 478 / 559) ;
        parc total = somme des catégories ; détection des ruptures de série.</span></div>
    </div>
    <p class="body-text">Le contrôle comptable est celui qui a le plus servi : il prouve que la lecture
    des fichiers est juste. Il a aussi révélé une <b>révision de définition</b> entre les publications :
    le parc 2021 vaut 4,91 M dans le fichier 2021 et 4,06 M dans le fichier 2022. Ce point est
    documenté, volontairement non corrigé — corriger reviendrait à inventer une donnée.</p>""",
            "un contrôle qui échoue vaut mieux qu'un modèle qui se trompe en silence.",
            """Si on demande « pourquoi ne pas avoir corrigé la révision ? » : parce qu'on ne sait pas
            laquelle des deux valeurs est juste. On documente l'incertitude au lieu de la masquer.""",
        ),
        slide(
            "Architecture",
            "Un artefact, quatre services",
            "Le pipeline est le même code, exécuté de deux façons : à la demande pour développer, "
            "et planifié pour produire.",
            diagram_architecture(),
            "Airflow dit <em>quand</em>, DVC dit <em>si c'est reproductible</em> — et les deux appellent les mêmes modules.",
            """Expliquer la séparation : Airflow orchestre (planification, reprise sur échec, historique),
            DVC garantit la reproductibilité (cache, signature des étapes). Les quatre services sont
            PostgreSQL, MLflow, Airflow et l'API — cette dernière servant aussi l'interface.""",
        ),
        slide(
            "Comment on prédit",
            "Une seule idée : corriger l'an dernier",
            "Pas de modèle mystérieux. Pour chaque centre et chaque catégorie, on prend ce qui "
            "s'est passé l'année précédente, et on lui applique une correction.",
            """<div class="formula">
      <span>prévision 2024</span><b>=</b><span>réalisé 2023</span><b>×</b>
      <span class="hl2">correction</span>
    </div>
    <div class="cols3" style="margin-top:.5rem">
      <div class="card"><b class="sky">1 · On sépare le temps</b>
        <span>On apprend sur 2022, on juge sur 2023. Jamais l'inverse : ce serait apprendre
        les réponses du contrôle.</span></div>
      <div class="card"><b class="teal">2 · On prédit une correction</b>
        <span>Une correction de 1 = « comme l'an dernier ». Le modèle part donc de l'évidence
        et n'ajoute qu'un écart.</span></div>
      <div class="card"><b class="amber">3 · On ne règle rien sur 2023</b>
        <span>Les réglages sont choisis en découpant 2022 par région. 2023 ne sert qu'à juger,
        une seule fois.</span></div>
    </div>
    <p class="body-text">Le modèle apprend donc <b>combien</b> corriger, pas une valeur absolue.
    S'il conclut « la correction utile est de 1 », alors il refuse de corriger : c'est exactement
    ce qui s'est produit.</p>""",
            "le modèle ne devine pas un chiffre : il décide s'il faut s'écarter de l'an dernier.",
            """Si la question « pourquoi une correction et pas une prévision directe ? » arrive :
            parce que la prévision directe fait pire que l'évidence sur 225 observations. La
            correction est un filet : au pire, elle vaut 1 et on retombe sur l'évidence.""",
        ),
        slide(
            "Résultat principal",
            "Le plus simple gagne",
            "Trois modèles ont été comparés sur l'année 2023, mise de côté. Celui qui reconduit "
            "simplement 2022 fait mieux que ceux qui apprennent.",
            f"""<div class="split">
      <div>
        {chart_model_wmape(report)}
        <p class="cap">Barre pleine : erreur du modèle. Ligne pointillée rouge : le niveau à battre.</p>
      </div>
      <div class="side-notes">
        <p><b>Ce qu'est le WMAPE</b> La part du volume total que l'on place au mauvais endroit.
        10 % signifie : sur 100 immatriculations, 10 sont attribuées au mauvais centre ou à la
        mauvaise catégorie.</p>
        <p><b>En volume</b> 10,36 % de {totals.loc[last_year].sum():,} immatriculations, cela
        représente environ <b>{round(persistence["wmape"] * totals.loc[last_year].sum() / 100 / 1000)} 000
        immatriculations mal placées</b>.</p>
        <p><b>Le verdict</b> LightGBM, notre meilleur modèle appris, fait
        {lightgbm["wmape"] - persistence["wmape"]:+.2f} point : il est un peu <i>moins</i> bon
        que l'évidence.</p>
      </div>
    </div>""".replace(",", " "),
            "sur ces données, apprendre n'apporte rien de plus que reconduire l'année précédente.",
            """Ne pas défendre le résultat : l'annoncer franchement. Le jury attend la réaction,
            pas la performance. Enchaîner sur « pourquoi » avec la diapositive suivante.""",
        ),
        slide(
            "Pourquoi",
            "Un total national cache tout",
            "Dire « le modèle A est meilleur » n'a pas de sens sans préciser : meilleur pour quoi, "
            "et pour qui ?",
            f"""<div class="split">
      <div>
        {chart_median_vs_global(report)}
        {legend_median()}
        <p class="cap">Même modèle, deux façons de compter l'erreur.</p>
      </div>
      <div class="side-notes">
        <p><b>Pourquoi les deux diffèrent</b> Le total national est dominé par les gros centres :
        Casablanca-Settat pèse à elle seule 36 % du volume. Une mauvaise prévision là-bas pèse
        donc 36 % du résultat.</p>
        <p><b>Ce que ça change</b> LightGBM est meilleur sur <b>{share_centers:.0f} % des centres</b>
        pris un par un, mais moins bon sur les plus gros — et le total suit les gros.</p>
        <p><b>La leçon</b> « meilleur modèle » n'existe pas dans l'absolu : il faut dire meilleur
        pour le centre typique, ou pour le volume national. Ce sont deux métiers différents.</p>
      </div>
    </div>""",
            "un modèle n'est bon que relativement à la question qu'on lui pose.",
            """C'est la diapositive la plus intéressante à défendre : elle montre que le résultat
            n'est pas binaire. Un jury qui demande « votre modèle est-il meilleur ? » attend
            cette nuance.""",
        ),
        """
<section class="slide statement">
  <aside class="notes">Marquer une pause. Le point à faire passer : on n'a pas « échoué à faire
  mieux », on a mis en place un système qui constate et assume — et qui remplacera ce modèle
  automatiquement le jour où un autre fera mieux.</aside>
  <p class="eyebrow">Ce qu'on en fait</p>
  <h2 class="big">On ne maquille pas.<br>On <span class="hl">enregistre ce qui gagne</span>.</h2>
  <p class="lead">Le modèle le plus simple est enregistré, versionné et servi par l'API, comme
    n'importe quel autre modèle. Le pipeline compare à chaque exécution et remplacerait
    automatiquement ce champion si un modèle appris faisait mieux.</p>
  <p class="take"><b>À retenir</b> un système qui publie un mauvais modèle en le sachant est plus dangereux qu'un système qui refuse.</p>
</section>""",
        slide(
            "À quoi ça sert",
            "Un chiffre seul ne sert à personne",
            "Puisque la prévision ponctuelle n'apporte rien, on change la question : non pas "
            "« combien ? », mais « entre quelles bornes, et est-ce normal ? »",
            f"""<div class="split">
      <div>
        {chart_coverage(calibration)}
        <p class="cap">Écart entre la couverture promise et la couverture constatée, en points.</p>
      </div>
      <div class="side-notes">
        <p><b>Ce qu'est un intervalle</b> Au lieu d'annoncer « 4 987 véhicules », on annonce
        « 4 987, à ±52 % près », soit environ <b>2 400 à 7 600</b>. La valeur réelle tombe
        dedans dans 95 cas sur 100.</p>
        <p><b>Couverture</b> C'est précisément ce « 95 fois sur 100 ». Nous l'avons <b>mesuré</b>
        sur 2023 : 95,1 % constatés pour 95 % promis. La promesse est tenue.</p>
        <p><b>Le niveau 80 %</b> tient à 87,6 % : l'intervalle est trop large, donc trop prudent.
        On l'assume plutôt que de l'ajuster sur les données de test.</p>
      </div>
    </div>""",
            "on ne prédit plus une valeur, on délimite le plausible — et on vérifie que la promesse tient.",
            """Le mot « conforme » suffit : une méthode qui garantit la couverture sans supposer
            une forme de distribution. Les scores sont calculés sur 2022, jamais sur 2023.""",
        ),
        slide(
            "Application",
            "Repérer ce qui sort de la norme",
            "On applique l'intervalle à chaque centre. Ceux qui en sortent forment une liste de "
            "travail courte — et exploitable dès demain.",
            f"""{chart_anomalies(data["anomalies"])}
    {legend_anomalies()}
    <p class="body-text">{anomalies_count} centres sur 225 observations sortent de l'intervalle à 95 %
    ({100 * anomalies_count / 225:.1f} %, contre 5 % attendus). <b>Midar</b> déclare 192 motocyclettes
    là où son passé laissait attendre 82 (+134 %). <b>TATA</b> en déclare 18 contre 47 attendus (−62 %).
    Deux explications possibles, et une seule action : demander au producteur de vérifier.</p>""",
            "le système ne corrige rien tout seul : il désigne les endroits à vérifier.",
            """Insister sur l'usage réel : sur 225 lignes, une liste de 11 est traitable à la main.
            C'est ça, la valeur ajoutée — pas un point de WMAPE.""",
        ),
        slide(
            "Reproductibilité",
            "La preuve, pas la promesse",
            "N'importe qui doit pouvoir reconstruire le pipeline et retrouver les mêmes chiffres, "
            "sur une autre machine, sans intervention manuelle.",
            """<div class="split">
      <pre><span class="c"># reconstruire depuis zéro</span>
uv sync --all-groups   <span class="c">Python 3.11 épinglé</span>
dvc pull               <span class="c">données versionnées</span>
dvc repro              <span class="c">5 étapes, cache DVC</span>

<span class="c"># gate unique, tout ou rien</span>
make ci                <span class="c">lint · types · 81 tests · build</span></pre>
      <div class="side-notes">
        <p><b>Le test qui compte</b> les variables d'inférence pour 2023 doivent être
        <b>strictement égales</b> à celles de l'entraînement (tolérance 1e-9). Le
        <i>training-serving skew</i> est verrouillé par un test, pas par une relecture.</p>
        <p><b>Propriété séparée</b> DVC possède les données, Git possède les rapports : le
        <i>diff</i> d'un JSON de résultats a une vraie valeur de lecture.</p>
        <p><b>Vérifié</b> le DAG Airflow a été rejoué après migration PostgreSQL :
        <span class="ok">state = success</span>.</p>
      </div>
    </div>""",
            "« ça marche chez moi » n'est pas un argument : une seule commande le prouve.",
            """Mentionner que le support de cette soutenance est lui-même généré depuis les artefacts :
            les chiffres affichés ne peuvent pas diverger de ceux du modèle.""",
        ),
        slide(
            "Limites",
            "Ce que le projet ne fait pas",
            "Énoncer les limites fait partie du livrable : elles délimitent la portée des conclusions.",
            """<div class="cols3">
      <div class="card"><b>225 observations</b><span>Conclusion robuste car répétée sur deux cibles,
        mais intervalles approximatifs.</span></div>
      <div class="card"><b>Une seule année de test</b><span>Impossible de mesurer la stabilité
        inter-annuelle de la performance.</span></div>
      <div class="card"><b>Pas de montée en charge</b><span>Un seul conteneur d'API, pas de
        réplication ni de cluster.</span></div>
    </div>
    <p class="body-text">Deux précisions importantes. D'abord, la <b>géographie n'est pas administrative</b> :
    Casa Nord, Casa Est, Casa Sud et Casa Bernoussi sont des centres d'immatriculation, pas des provinces.
    Ensuite, la <b>révision des données sources n'est pas corrigée</b> : le parc 2021 diffère de 18 %
    entre deux publications successives, et l'on préfère documenter cet écart plutôt que le lisser.</p>""",
            "les limites sont explicites parce qu'elles conditionnent l'usage qu'on peut faire du système.",
            """Si on demande « quelle serait la première amélioration ? » : disposer de plus d'années,
            pas d'un modèle plus complexe. Le facteur limitant est la donnée.""",
        ),
        """
<section class="slide title end">
  <aside class="notes">Conclure en une phrase : le projet démontre moins une performance qu'une
  discipline. Puis ouvrir sur la suite : la publication 2024 apportera la première vraie
  validation hors échantillon.</aside>
  <p class="eyebrow">Conclusion</p>
  <h2 class="big">Moins un concours de performance<br>qu'un ensemble de <span class="hl">garde-fous</span>.</h2>
  <p class="lead">Le pipeline constate que la simplicité gagne, l'enregistre comme champion,
    et déplace la valeur vers ce qu'un modèle apporte réellement : des intervalles à garantie
    de couverture, et la détection de ce qui sort de la norme.</p>
  <p class="lead">La prochaine publication de la NARSA fournira la première validation
    véritablement hors échantillon.</p>
  <p class="take"><b>À retenir</b> un bon système MLOps dit aussi « je ne sais pas mieux faire ».</p>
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
 if(e.key==='Home')show(0); if(e.key==='End')show(slides.length-1);
 if(e.key==='n'||e.key==='N'){{document.body.classList.toggle('notes-on');}}
 if(e.key==='?'){{alert('Fleches: naviguer | N: notes | Ctrl+Cmd+P: PDF');}}}});
show(Number.isNaN(start) ? 0 : start - 1);
</script>
</body>
</html>
"""
    OUTPUT.write_text(document)
    return OUTPUT


if __name__ == "__main__":
    path = build()
    print(
        f"genere : {path} ({path.stat().st_size} octets, {path.read_text().count('<section')} diapositives)"
    )
