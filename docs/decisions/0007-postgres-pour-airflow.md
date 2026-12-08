# ADR 0007 — PostgreSQL pour les métadonnées Airflow (LocalExecutor)

- **Statut :** accepté
- **Date :** Jour 14 (post-livraison)

## Contexte

La première version de la pile faisait tourner Airflow en mode `standalone` avec SQLite.
Or Airflow 2.10 **interdit `LocalExecutor` avec SQLite** : la pile retombait donc sur
`SequentialExecutor`, qui exécute une seule tâche à la fois. Acceptable pour une chaîne
linéaire de cinq tâches, mais ce n'est pas ce que le plan prévoyait, et cela interdit tout
parallélisme futur.

## Décision

Ajouter un service **PostgreSQL 16** dédié aux métadonnées Airflow et activer
**`LocalExecutor`**.

## Justification

- `LocalExecutor` exécute plusieurs tâches en parallèle dans le conteneur Airflow, sans
  ajouter de workers ni de broker (donc sans la complexité de `CeleryExecutor`).
- PostgreSQL est le backend recommandé par la documentation Airflow ; SQLite est
  explicitement déconseillé au-delà d'une démonstration.
- Le coût est faible : un service supplémentaire, un volume, un pilote `psycopg2`.

## Conséquences

- La pile compte désormais quatre services : `postgres`, `mlflow`, `airflow`, `api`.
- Le `docker-compose.yml` expose désormais `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN`.
- Le DAG a été rejoué après migration : `state=success`.
- MLflow conserve volontairement son backend SQLite : le registre fonctionne, et le
  volume `mlflow-data` assure la persistance. Une migration vers PostgreSQL serait
  symétrique mais n'apporte rien à cette échelle.
