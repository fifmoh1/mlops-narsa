"""Genere `docs/rapport.pdf` a partir de `docs/rapport.md`.

Chaine : Markdown -> HTML (avec feuille de style d'impression) -> PDF via WeasyPrint.
Les figures SVG restent **vectorielles** dans le PDF (pas de rasterisation), et la
numerotation des pages est generee par les regles CSS `@page`.

Usage : python tools/build_rapport_pdf.py
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import markdown
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCE = DOCS / "rapport.md"
OUTPUT = DOCS / "rapport.pdf"

AUTHORS = "Younes El Bachiri · Mohammed Fifani"

STYLE = """
@page {
  size: A4;
  margin: 22mm 20mm 20mm 20mm;
  @top-right { content: string(chapter); font-size: 8pt; color: #94a3b8; }
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #64748b; }
}
@page :first { margin: 0; @top-right { content: none; } @bottom-center { content: none; } }

* { box-sizing: border-box; }
body {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 9.6pt; line-height: 1.55; color: #1e293b; margin: 0;
  hyphens: auto; text-align: justify;
}
h1, h2, h3, h4 { color: #0f172a; text-align: left; hyphens: none; page-break-after: avoid; }
h2 {
  string-set: chapter content();
  font-size: 15pt; margin: 0 0 3mm; padding-bottom: 2mm;
  border-bottom: 2px solid #0ea5e9; page-break-before: always;
}
h2:first-of-type { page-break-before: avoid; }
/* Le sommaire n'occupe pas une page a lui seul : il suit le resume. */
h2#sommaire, h2.no-break { page-break-before: avoid; }
h3 { font-size: 11.4pt; margin: 6mm 0 2mm; color: #0369a1; }
h4 { font-size: 10pt; margin: 4mm 0 1.5mm; }
p { margin: 0 0 2.6mm; }
ul, ol { margin: 0 0 2.6mm; padding-left: 5mm; }
li { margin-bottom: 1mm; }
a { color: #0369a1; text-decoration: none; }
strong { color: #0f172a; }
code {
  font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 8.4pt;
  background: #eef4fb; color: #0c4a6e; padding: .4mm 1mm; border-radius: 1mm;
}
pre {
  background: #f8fafc; border: 1px solid #e2e8f0; border-left: 3px solid #0ea5e9;
  border-radius: 2mm; padding: 3mm 4mm; overflow: hidden;
  page-break-inside: avoid; margin: 0 0 3mm;
}
pre code { background: none; padding: 0; font-size: 8pt; line-height: 1.5; color: #0f172a; }

table {
  width: 100%; border-collapse: collapse; font-size: 8.6pt; margin: 0 0 4mm;
  page-break-inside: avoid;
}
th {
  background: #0f172a; color: #fff; text-align: left; padding: 2mm 2.5mm;
  font-size: 7.6pt; text-transform: uppercase; letter-spacing: .04em;
}
td { padding: 1.8mm 2.5mm; border-bottom: 1px solid #e2e8f0; vertical-align: top; text-align: left; }
tr:nth-child(even) td { background: #f8fafc; }

blockquote {
  margin: 3mm 0; padding: 2.5mm 4mm; background: #f0f9ff;
  border-left: 3px solid #0ea5e9; color: #0c4a6e; font-style: italic; page-break-inside: avoid;
}
blockquote p { margin: 0; }

img { display: block; max-width: 100%; margin: 4mm auto 2mm; }
figure { margin: 0 0 4mm; page-break-inside: avoid; }
figcaption, em:only-child { font-size: 8.2pt; color: #64748b; }
p > em:only-child { display: block; text-align: center; margin: -1mm 0 4mm; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 6mm 0; }
"""

COVER = """
<div class="cover">
  <div class="cover-top">
    <p class="cover-kicker">Projet MLOps · données ouvertes du Royaume du Maroc</p>
    <h1 class="cover-title">Prévoir les<br/>immatriculations<br/>de véhicules au Maroc</h1>
    <p class="cover-sub">Un pipeline MLOps appliqué aux données ouvertes de data.gov.ma</p>
    <div class="cover-rule"></div>
    <p class="cover-authors">{authors}</p>
    <p class="cover-meta">Rapport de projet · version v1.0.0</p>
  </div>
</div>
"""

COVER_STYLE = """
@page cover { margin: 0; }
.cover {
  page: cover;
  height: 297mm;
  box-sizing: border-box;
  padding: 44mm 22mm 20mm 22mm;
  overflow: hidden;
  page-break-after: always;
  background: linear-gradient(160deg, #16233d 0%, #0b1220 55%, #070d18 100%);
  color: #fff;
}
.cover-top { display: block; }
.cover-kicker {
  font-size: 8.5pt; letter-spacing: .18em; text-transform: uppercase;
  color: #2dd4bf; margin: 0 0 9mm;
}
.cover-title {
  font-size: 27pt; line-height: 1.12; margin: 0 0 6mm; color: #fff;
  letter-spacing: -.02em; text-align: left;
}
.cover-sub { font-size: 11.5pt; color: #7dd3fc; margin: 0 0 14mm; }
.cover-rule {
  width: 58mm; height: 2px; margin-bottom: 7mm;
  background: linear-gradient(90deg, #38bdf8, #2dd4bf);
}
.cover-authors { font-size: 12pt; font-weight: 700; color: #f1f5f9; margin: 0 0 2mm; }
.cover-meta { font-size: 9pt; color: #94a3b8; margin: 0; }
"""


def split_document(text: str) -> tuple[str, str]:
    """Separe le bloc de titre du corps du rapport.

    Le rapport commence par le titre, les auteurs et une ligne `---` : ce bloc sert a
    construire la page de couverture, il n'est donc pas rendu dans le corps.
    """
    parts = re.split(r"\n---\n", text, maxsplit=1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return "", text


def build_html(body_markdown: str) -> str:
    body = markdown.markdown(
        body_markdown,
        extensions=["tables", "fenced_code", "toc", "attr_list", "sane_lists"],
    )
    cover = COVER.format(authors=AUTHORS)
    generated = date.today().strftime("%d/%m/%Y")
    footer = (
        f'<p style="font-size:7.6pt;color:#94a3b8;text-align:center;margin-top:8mm;">'
        f"Document généré le {generated} depuis <code>docs/rapport.md</code> — "
        f"les figures et les chiffres proviennent des artefacts du modèle "
        f"(<code>reports/</code>).</p>"
    )
    return (
        "<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'>"
        "<title>Rapport — Immatriculations au Maroc (MLOps)</title>"
        f"<style>{STYLE}{COVER_STYLE}</style></head><body>"
        f"{cover}{body}{footer}</body></html>"
    )


def main() -> int:
    text = SOURCE.read_text()
    _, body = split_document(text)
    html = build_html(body)

    debug_html = Path("/tmp/rapport.debug.html")
    debug_html.write_text(html)

    document = HTML(string=html, base_url=str(DOCS)).render()
    document.write_pdf(str(OUTPUT))
    print(
        f"genere : {OUTPUT.name} — {len(document.pages)} pages, {OUTPUT.stat().st_size // 1024} Ko"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
