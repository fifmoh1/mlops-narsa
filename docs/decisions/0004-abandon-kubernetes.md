# ADR 0004 — Kubernetes retiré du périmètre

- **Statut :** accepté
- **Date :** Jour 1

## Contexte

Le plan initial prévoyait un déploiement de l'API sur un cluster local `kind`, en plus
d'Airflow, MLflow, DVC et du serving. Kubernetes était déjà identifié comme le principal
risque de dépassement de délai.

## Décision

**Retirer Kubernetes du périmètre.** Le déploiement du service se fait via
**Docker Compose** : API FastAPI + serveur MLflow + Airflow dans une seule stack.

## Justification

- Le critère évalué est la **conteneurisation** et la capacité à servir un modèle, pas
  la maîtrise d'un orchestrateur de cluster.
- ~1,5 jour libéré, réaffecté à la qualité du modèle (tuning, analyse d'erreurs) et à
  la documentation — les deux axes notés.
- Un cluster mono-nœud n'apporte aucune garantie supplémentaire face à Compose sur une
  machine de développement.

## Conséquences

- Aucun manifeste Kubernetes dans le dépôt.
- Le Jour 11 devient un **exercice de reproductibilité** (reconstruction complète du
  pipeline depuis un clone neuf) plutôt qu'un déploiement cluster.
- La montée en charge n'est pas traitée : assumé et documenté dans les limites du rapport.
