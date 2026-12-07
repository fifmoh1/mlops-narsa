# ADR 0003 — Intégration continue locale (GitHub indisponible)

- **Statut :** accepté
- **Date :** Jour 1

## Contexte

Le plan prévoyait GitHub (dépôt distant, pull requests, GitHub Actions). GitHub n'est
pas accessible depuis l'environnement de travail. Le dépôt restera donc **local**.

## Décision

Remplacer GitHub Actions par un **gate d'intégration continue local** :

1. **`pre-commit`** exécuté à chaque commit : trailing-whitespace, `check-yaml`,
   `detect-private-key`, `ruff` + `ruff-format`, `mypy`, `pytest` rapide.
2. **`make ci`** : `ruff check` + `ruff format --check` + `mypy` + `pytest`
   + `dvc repro --check` (pipeline à jour ?) + `docker compose build api`.
3. **Versionnement par tags** : `v1.0.0` au Jour 12.

## Justification

Les capacités évaluées (automatisation des contrôles, non-régression, reproductibilité)
sont préservées. Un dépôt distant n'apporte ici que l'hébergement et la revue par
pull request — sans valeur ajoutée sur un projet solo en deux semaines.

## Conséquences

- Pas de revue par pull request : l'historique Git sert de journal de bord.
- `make ci` doit rester rapide (< 3 min) pour être réellement exécuté.
- Si un dépôt distant redevient nécessaire, `Gitea` auto-hébergé (multi-arch, actions
  intégrées) est la solution de repli identifiée — les workflows seraient alors
  transposables depuis `make ci`.
