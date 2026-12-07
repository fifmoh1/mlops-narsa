"""Ingestion des classeurs NARSA depuis data.gov.ma (API CKAN).

Deux responsabilites :

1. **Telechargement** : resoudre l'URL du fichier XLSX depuis l'API CKAN
   (`package_show`) puis le deposer dans `data/raw/`.
2. **Extraction brute** : convertir chaque feuille utile en parquet « grille brute »
   dans `data/interim/<annee>/`, sans interpreter les en-tetes.

Le decoupage est volontaire : ce module ne nettoie rien. Le decodage des en-tetes
fusionnes et des colonnes bilingues FR/AR est le travail de `narsa.clean`.

Usage :
    python -m narsa.ingest            # telecharge si absent, puis extrait
    python -m narsa.ingest --force    # force le retelechargement
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from narsa.config import (
    CKAN_BASE,
    DATA_INTERIM,
    DATA_RAW,
    NARSA_DATASETS,
    RAW_MANIFEST_PATH,
)

logger = logging.getLogger(__name__)

#: Feuilles utiles et leur nom logique.
#: La cle est un motif a comparer au nom de feuille *normalise* (voir `_normalize_sheet`).
SHEET_TARGETS: dict[str, str] = {
    "3-4": "fleet_registrations_by_category",
    "5": "registrations_by_center",
    "6": "registrations_by_origin",
    "7": "driving_licenses_by_center",
}

#: Alias de feuilles rencontres d'une annee sur l'autre (derive de mise en page).
SHEET_ALIASES: dict[str, set[str]] = {
    "5": {"5", "5(1)5(2)"},
}

REQUEST_TIMEOUT = 60
MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def _normalize_sheet(name: str) -> str:
    """Normalise un nom de feuille : minuscules, sans espaces ni tirets bas."""
    return "".join(name.split()).lower().replace("_", "")


def _resolve_sheet_name(available: list[str], target: str) -> str | None:
    """Retrouve la feuille reelle correspondant a une cible logique.

    La NARSA renomme parfois ses feuilles (ex. `5(1)5(2)` devient `5`). On accepte
    donc les alias declares, puis on retombe sur une correspondance par prefixe.
    """
    normalized = {_normalize_sheet(n): n for n in available}
    candidates = SHEET_ALIASES.get(target, {target})

    for candidate in candidates:
        hit = normalized.get(_normalize_sheet(candidate))
        if hit is not None:
            return hit

    # Repli : la feuille commence par la cible (ex. "5" -> "5(1)5(2)")
    for norm_name, original in normalized.items():
        if norm_name.startswith(_normalize_sheet(target)):
            return original
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 1. Telechargement
# ---------------------------------------------------------------------------
def fetch_resource_url(session: requests.Session, dataset: str) -> tuple[str, str]:
    """Interroge l'API CKAN et renvoie (url du XLSX, nom de la ressource)."""
    response = session.get(
        f"{CKAN_BASE}/package_show", params={"id": dataset}, timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success"):
        raise RuntimeError(f"CKAN a refuse le dataset {dataset!r}")

    resources = payload["result"].get("resources", [])
    # On privilegie les ressources XLSX (parfois accompagnees de PDF ou CSV)
    for resource in resources:
        fmt = (resource.get("format") or "").upper()
        if fmt in {"XLSX", "XLS"}:
            return resource["url"], resource.get("name", dataset)

    raise RuntimeError(f"Aucune ressource XLSX pour le dataset {dataset!r}")


def download_workbook(
    session: requests.Session, dataset: str, destination: Path, force: bool = False
) -> dict[str, Any]:
    """Telecharge un classeur si necessaire et renvoie ses metadonnees."""
    if destination.exists() and not force:
        logger.info("deja present, ignore : %s", destination.name)
        return {
            "dataset": dataset,
            "file": destination.name,
            "sha256": _sha256(destination),
            "bytes": destination.stat().st_size,
            "downloaded": False,
        }

    url, resource_name = fetch_resource_url(session, dataset)
    logger.info("telechargement : %s", url)

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with session.get(url, timeout=REQUEST_TIMEOUT, stream=True) as response:
                response.raise_for_status()
                destination.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = destination.with_suffix(destination.suffix + ".part")
                with tmp_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 16):
                        handle.write(chunk)
                tmp_path.replace(destination)
            break
        except Exception as exc:  # noqa: BLE001 - on reessaie toute erreur reseau
            last_error = exc
            logger.warning("tentative %d/%d echouee : %s", attempt, MAX_RETRIES, exc)
    else:
        raise RuntimeError(f"Telechargement impossible : {url}") from last_error

    return {
        "dataset": dataset,
        "resource_name": resource_name,
        "file": destination.name,
        "sha256": _sha256(destination),
        "bytes": destination.stat().st_size,
        "downloaded": True,
    }


# ---------------------------------------------------------------------------
# 2. Extraction des feuilles
# ---------------------------------------------------------------------------
def extract_sheets(workbook_path: Path, output_dir: Path, year: int) -> dict[str, Any]:
    """Convertit chaque feuille utile en parquet brut (grille de cellules)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # `sheet_name=None` charge tout le classeur ; header=None conserve la grille brute
    all_sheets = pd.read_excel(workbook_path, sheet_name=None, header=None, engine="openpyxl")
    available = list(all_sheets.keys())
    logger.info("%s -> feuilles : %s", workbook_path.name, available)

    extracted: dict[str, dict[str, Any]] = {}
    for target, logical_name in SHEET_TARGETS.items():
        real_name = _resolve_sheet_name(available, target)
        if real_name is None:
            logger.warning("feuille %r introuvable dans %s", target, workbook_path.name)
            continue

        # La couche brute conserve tout en texte : c'est ce qui permet d'absorber la
        # derive de schema (colonnes numeriques et libelles melanges) sans casser.
        frame = all_sheets[real_name].astype("string")
        destination = output_dir / f"{logical_name}.parquet"
        frame.to_parquet(destination, index=False)

        extracted[logical_name] = {
            "sheet": real_name,
            "rows": int(frame.shape[0]),
            "cols": int(frame.shape[1]),
            "path": str(destination.relative_to(output_dir.parent.parent.parent)),
        }
        logger.info("  %-32s <- %-14s %sx%s", logical_name, real_name, *frame.shape)

    return {"year": year, "workbook": workbook_path.name, "sheets": extracted}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(force: bool = False) -> dict[str, Any]:
    """Pipeline d'ingestion complet. Renvoie (et persiste) le manifeste."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "mlops-narsa/0.1 (projet universitaire)"})

    manifest: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": "https://data.gov.ma (NARSA)",
        "workbooks": [],
    }

    for dataset, filename in NARSA_DATASETS.items():
        year = int(filename.split("_")[1].split(".")[0])
        destination = DATA_RAW / filename

        info = download_workbook(session, dataset, destination, force=force)
        info["extraction"] = extract_sheets(destination, DATA_INTERIM / str(year), year)
        manifest["workbooks"].append(info)

    RAW_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    logger.info("manifeste ecrit : %s", RAW_MANIFEST_PATH)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingestion des classeurs NARSA")
    parser.add_argument("--force", action="store_true", help="force le retelechargement")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-7s %(message)s",
        stream=sys.stdout,
    )

    manifest = run(force=args.force)
    total = sum(len(w["extraction"]["sheets"]) for w in manifest["workbooks"])
    logger.info("%d classeurs, %d feuilles extraites", len(manifest["workbooks"]), total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
