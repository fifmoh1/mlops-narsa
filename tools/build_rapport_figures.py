"""Genere les figures SVG du rapport, dans une palette lisible sur fond blanc.

Les fonctions de trace viennent de `build_soutenance` : une seule implementation, donc
les figures du rapport et celles de la soutenance ne peuvent pas diverger.

Usage : python tools/build_rapport_figures.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "figures"

# Palette claire injectee dans chaque SVG autonome (le rapport s'affiche sur fond blanc).
LIGHT_STYLE = (
    "<style>"
    "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}"
    ".ax{fill:#64748b;font-size:10.5px}"
    ".ax-strong{fill:#0f172a;font-size:11px;font-weight:600}"
    ".ax-val{fill:#475569;font-size:9.5px;font-weight:600}"
    ".ax-bad{fill:#be123c;font-size:10px;font-weight:700}"
    "</style>"
)


def load_generator():
    """Charge le generateur de soutenance comme module (evite la duplication)."""
    spec = importlib.util.spec_from_file_location("gen", ROOT / "tools" / "build_soutenance.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gen"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def save(name: str, svg: str) -> None:
    """Ecrit un SVG autonome, dimensionne intrinsèquement (indispensable en <img>)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    head, _, body = svg.partition(">")
    # Largeur/hauteur explicites : sans elles, un SVG référencé par <img> ou par un
    # markdown s'affiche sans dimensions et peut apparaître vide.
    dimensions = ""
    for attribute in ("width", "height"):
        if 'viewBox="' in head:
            box = head.split('viewBox="')[1].split('"')[0].split()
            dimensions += f' {attribute}="{box[2 if attribute == "width" else 3]}"'
            head = head.replace(f' {attribute}="', " data-old" + attribute + '="')
            break
    box = svg.split('viewBox="')[1].split('"')[0].split()
    # Un SVG autonome doit declarer son espace de noms, sinon le navigateur
    # l'affiche comme du XML brut.
    head = head.replace(
        "<svg",
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{box[2]}" height="{box[3]}"',
    )
    (OUTPUT_DIR / name).write_text(head + ">" + LIGHT_STYLE + body)
    print(f"  figures/{name} ({box[2]}x{box[3]})")


def main() -> int:
    gen = load_generator()
    data = gen.load()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save("volumes_par_categorie.svg", gen.chart_yearly_by_category(data["totals"]))
    save("comparaison_modeles.svg", gen.chart_model_wmape(data["report"]))
    save("global_vs_median.svg", gen.chart_median_vs_global(data["report"]))
    save("couverture_conforme.svg", gen.chart_coverage(data["calibration"]))
    save("centres_atypiques.svg", gen.chart_anomalies(data["anomalies"]))
    save("regions_2023.svg", gen.chart_regions(data["regions"]))
    print(f"-> {len(list(OUTPUT_DIR.glob('*.svg')))} figures dans docs/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
