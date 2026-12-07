# ADR 0002 — `uv` comme gestionnaire d'environnement (au lieu de Poetry)

- **Statut :** accepté
- **Date :** Jour 1

## Contexte

Le plan initial prévoyait Python 3.11 + Poetry. À l'initialisation de l'environnement,
`poetry` n'était pas disponible sur la machine, alors que `uv` (0.13.13) l'était, ainsi
que Docker et Git. Le Python système est 3.9.6, trop ancien pour le projet.

## Décision

Utiliser **`uv`** pour la gestion de l'interpréteur, de l'environnement et des
dépendances (`pyproject.toml` + `uv.lock`).

## Justification

- Installation d'un interpréteur **3.11 épinglé** sans toucher au Python système
  (`uv python install 3.11`, version consignée dans `.python-version`).
- `uv.lock` fournit la même garantie de reproductibilité qu'un `poetry.lock`.
- Résolution et synchronisation nettement plus rapides, utile sur un cycle de 2 semaines.
- Aucune dépendance à Homebrew ou à une installation manuelle.

## Conséquences

- Les commandes du projet passent par `uv run …` (encapsulé dans le `Makefile`).
- Le `Dockerfile.api` reste volontairement basé sur `pip` (image standard `python:3.11-slim`)
  pour ne pas coupler l'image de production à `uv`.
- Le champ `requires-python` est borné à `>=3.11,<3.13`.
