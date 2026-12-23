# mlops-narsa — Prévision des immatriculations de véhicules au Maroc

Pipeline **MLOps** de bout en bout appliqué à des données ouvertes marocaines :
prévision des **immatriculations de véhicules par province et par catégorie**.

> Projet universitaire évalué sur **deux axes** : qualité de l'infrastructure MLOps
> **et** qualité du modèle.

---

## 1. Problème

La NARSA (Agence Nationale de la Sécurité Routière) publie chaque année des classeurs
Excel sur [data.gov.ma](https://data.gov.ma) contenant l'évolution du parc automobile,
les immatriculations par province et par catégorie de véhicule, et les permis de
conduire délivrés.

**Objectif :** à partir de ces fichiers annuels, construire un pipeline reproductible
qui nettoie les données, entraîne un modèle de prévision, l'évalue honnêtement
(split temporel, sans fuite), l'enregistre dans un registre de modèles et l'expose
via une API.

**Cible principale :** nombre d'immatriculations par `province × catégorie × année`.

---

## 2. Données

| Source | Contenu | Granularité |
|---|---|---|
| `Trans.NARSA2021.xlsx` | parc, immatriculations, provenance, permis | province / catégorie / année |
| `Trans.NARSA2022.xlsx` | idem | idem |
| `Trans.NARSA2023.xlsx` | idem (feuille renommée `5`) | idem |

Les fichiers sont **volontairement conservés bruts** : en-têtes fusionnés, colonnes
bilingues FR/AR, valeurs flottantes parasites, libellés de provinces incohérents et
dérive de mise en page d'une année sur l'autre. Ce sont ces défauts qui rendent le
volet *validation des données* du projet pertinent.

---

## 3. Architecture

```
data.gov.ma (API CKAN / XLSX)
        │
        ▼
  Airflow DAG ── ingest → validate → features → train → evaluate
        │
        ├── DVC   : versionnement des données et du pipeline
        ├── MLflow : suivi des expériences + registre de modèles
        ▼
  Docker Compose : API FastAPI + serveur MLflow + Airflow
        │
        ▼
  Monitoring : rapports de dérive (Evidently)
```

---

## 4. Stack

| Outil | Rôle |
|---|---|
| `uv` + Python 3.11 | environnement et dépendances verrouillées |
| Git | versionnement du code (dépôt **local**, sans remote) |
| DVC | versionnement des données et pipeline reproductible |
| MLflow | suivi des expériences + registre de modèles |
| Airflow | orchestration planifiée (`LocalExecutor` sur PostgreSQL) |
| Pandera | validation des schémas de données |
| Docker Compose | conteneurisation et déploiement du service |
| FastAPI | exposition du modèle |
| Evidently | détection de dérive |
| pre-commit + `make ci` | intégration continue **locale** |

> **Décisions structurantes :** voir [`docs/decisions/`](docs/decisions/).
> Kubernetes a été retiré du périmètre (ADR 0004), GitHub Actions remplacé par
> une CI locale (ADR 0003), Poetry remplacé par `uv` (ADR 0002).

---

## 5. Installation

Prérequis : `git`, `uv`, `docker` + `docker compose`, `make`.

```bash
git clone https://github.com/fifmoh1/mlops-narsa.git && cd mlops-narsa

# 1. Environnement Python
uv sync --all-groups

# 2. Reconstruire les données et le pipeline complets
dvc repro
```

### Note sur les données

Le remote DVC des auteurs est un dossier **local** (`../dvc-storage`) : il n'est pas
partagé avec le dépôt. Sur un clone neuf, `dvc pull` échoue donc — c'est attendu.

En revanche **`dvc repro` suffit** : la première étape (`ingest`) re-télécharge les
classeurs depuis l'API CKAN de data.gov.ma, puis enchaîne nettoyage, validation,
analyse exploratoire et entraînement. Aucune donnée n'est nécessaire pour démarrer,
et les empreintes (`dvc.lock`, `ingest_manifest.json`) garantissent qu'on obtient
les mêmes fichiers que les auteurs.

---

## 6. Interface web

Une interface **responsable (mobile-first)** est servie par la même application que l'API :

```
http://localhost:8000/          # interface
http://localhost:8000/docs      # documentation interactive de l'API
```

Elle présente les tendances observées et la projection à venir, un explorateur
centre × catégorie avec **intervalle de prédiction**, et la liste des **centres atypiques**
détectés. Le badge d'en-tête indique la version de modèle réellement chargée depuis le
registre MLflow (et signale explicitement tout repli sur la persistance).

## 7. Commandes utiles

| Commande | Effet |
|---|---|
| `make setup` | installation complète (uv + dvc pull) |
| `make data` | ingestion + nettoyage + validation |
| `make train` | entraînement + évaluation (MLflow) |
| `make repro` | `dvc repro` — pipeline complet |
| `make test` | tests unitaires |
| `make lint` | ruff + mypy |
| `make ci` | gate CI locale : lint + tests + `dvc repro --check` + build Docker |
| `make eda` | analyse exploratoire (figures + note de synthèse) |
| `make soutenance` | régénère le support de soutenance depuis `reports/` |
| `make figures` | régénère les figures SVG du rapport |
| `make rapport` | régénère `docs/rapport.pdf` (figures + mise en page A4) |
| `make up` | démarre MLflow + Airflow + API + interface (Docker Compose) |
| `make down` | arrête la stack |

---

## 7. Structure du dépôt

```
.
├── src/narsa/            # code du pipeline
│   ├── ingest.py         # XLSX -> parquet brut
│   ├── clean.py          # -> panel tabulaire propre
│   ├── validate.py       # schémas Pandera
│   ├── features.py       # lags, croissance, encodages
│   ├── train.py          # modèles + log MLflow
│   ├── evaluate.py       # métriques temporelles
│   ├── calibration.py    # intervalles + anomalies
│   ├── inference.py      # variables pour une année non observée
│   ├── serve.py          # API FastAPI
│   ├── templates/        # interface (HTML)
│   └── static/           # interface (CSS, JS)
├── dags/                 # DAG Airflow
├── deploy/               # Dockerfiles, compose
├── docs/                 # rapport, ADRs, schémas
├── notebooks/            # analyse exploratoire
├── tests/
└── data/                 # raw / interim / curated (DVC)
```

---

## 8. Documentation

> Le rapport final est `docs/rapport.pdf` (14 pages, A4). Il est regénéré depuis
> `docs/rapport.md` par `make rapport` ; les figures sont elles-mêmes générées depuis les
> artefacts du modèle (`reports/`), donc chiffres et graphiques ne peuvent pas diverger.

| Document | Contenu |
|---|---|
| [`docs/rapport.md`](docs/rapport.md) | rapport complet : données, méthodologie, résultats, limites |
| [`docs/analyse_exploratoire.md`](reports/analyse_exploratoire.md) | note d'analyse exploratoire (générée) |
| [`docs/decisions/`](docs/decisions/) | décisions d'architecture (ADR 0001-0006) |
| [`PLAN_NARSA_MLOps.md`](PLAN_NARSA_MLOps.md) | plan de projet et suivi |
| [`docs/rapport.pdf`](docs/rapport.pdf) | **rapport final (PDF, 14 pages)** — Younes El Bachiri & Mohammed Fifani |
| [`docs/rapport.md`](docs/rapport.md) | source du rapport (6 figures, généré en PDF par `make rapport`) |
| [`docs/guide.html`](docs/guide.html) | **guide de lecture** : carte du dépôt, ordre de construction, preuve par livrable, 8 notions à défendre, parcours de lecture |
| [`docs/soutenance.html`](docs/soutenance.html) | support de soutenance (12 diapositives, autonome, **généré** depuis les artefacts mesurés — `make soutenance`) |

## 9. Références

- Portail : <https://data.gov.ma>
- API CKAN : <https://data.gov.ma/data/api/3/action/package_list>
- Licence des données : ODbL (Open Data Commons Open Database License)

---

## 10. Crédits et licences des médias

| Élément du support | Source | Licence |
|---|---|---|
| Photo de Casablanca (diapositive de titre) | MustaSensei, Wikimedia Commons | CC BY-SA 4.0 |
| Plaque d'immatriculation, silhouettes de véhicules, graphiques | dessinés pour ce projet (SVG) | domaine public / projet |

La photo est embarquée en base64 : le support reste un fichier unique, sans requête réseau.

## 11. Licence

Code sous licence MIT. Les données restent sous leur licence d'origine (ODbL).
