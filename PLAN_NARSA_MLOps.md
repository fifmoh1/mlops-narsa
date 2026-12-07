# MLOps Project Plan — Vehicle Registration & License Forecasting (NARSA, Morocco)

**Status:** ✅ Exécuté — J1 à J14 (voir le suivi ci-dessous)
**Direction:** A — Vehicle fleet & new-registration forecasting
**Data source:** [data.gov.ma](https://data.gov.ma) → NARSA (Agence Nationale de la Sécurité Routière)
**Target duration:** 2 weeks (iterative, quality-first — not a single "one-shot")
**Grading lens:** both **MLOps infrastructure** *and* **model quality**

### Suivi d'avancement

| Jour | Livrable | État |
|---|---|---|
| 1 | Squelette, uv+3.11, DVC, Compose, pre-commit, ADRs | ✅ |
| 2 | Ingestion CKAN, 12 feuilles en parquet brut | ✅ |
| 3 | Panel 675 lignes + validation Pandera + contrôles métier | ✅ |
| 4 | Variables sans fuite (450 obs.), figures, note EDA | ✅ |
| 5 | 4 baselines, Ridge/LightGBM, MLflow, registre | ✅ |
| 6 | `dvc.yaml` (5 étapes), DAG Airflow, image d'entraînement | ✅ |
| 7 | Gate 1 : périmètre ajusté (K8s retiré, UI ajoutée) | ✅ |
| 8-11 | 2ᵉ cible, alias `champion`, calibration, API, interface responsive | ✅ |
| 12 | Monitoring par couverture + détection d'anomalies (calcul maison) | ✅ |
| 13 | Rapport FR, README, ADRs 0005-0006 | ✅ |
| 14 | Gate 2 : vérification de reproductibilité, tag `v1.0.0` | ✅ |

**Écarts assumés par rapport au plan initial :** Kubernetes retiré (ADR 0004),
GitHub Actions remplacé par une CI locale (ADR 0003), Poetry remplacé par `uv` (ADR 0002),
Evidently remplacé par un calcul maison de couverture et d'anomalies.

### Confirmed decisions (closed)

| # | Decision | Value |
|---|---|---|
| 1 | **Stack** | Confirmed as recommended. **Git local only** — no GitHub (unavailable). CI/CD becomes a **local gate**, not GitHub Actions. |
| 2 | **Target** | Primary = **registrations by province × category** (panel). Secondary/optional = driving licenses by exam center. |
| 3 | **Repo** | Local git repo in `/Users/dauser/Documents/Other/Emesus/PROJETS/MLOPS` (no remote for now). |
| 4 | **DVC remote** | **Local** remote at `../dvc-storage`. |
| 5 | **Language** | Report (**and README / docs / viva material**) in **French**. Code, commit messages and this working plan stay in English. |
| 6 | **Interface** | **Interface web responsive** exigee (mobile-first), servie par FastAPI — voir ADR 0005 |
| 7 | **Axe modele** | Ajout de la cible **permis de conduire** (historique 2020-2023) et des **intervalles de prediction / anomalies** — voir ADR 0006 |

---

## 1. Objective

Build an end-to-end, reproducible MLOps pipeline that:

1. Ingests the messy NARSA annual workbooks from data.gov.ma,
2. Cleans and reconciles them into a tidy panel,
3. Trains, evaluates, and registers a model that **forecasts next-year vehicle registrations (and/or driving licenses) by province and vehicle category**,
4. Serves that model behind an API,
5. Runs the whole thing through a **scheduled, versioned, monitored, containerized** stack.

The project is a *demonstration of the full MLOps lifecycle* on real, imperfect open government data — not a Kaggle accuracy contest.

---

## 2. Data (what we're actually working with)

Three NARSA workbooks (one per year) published as separate CKAN datasets:

| File | Sheets of interest | Grain | Notes |
|---|---|---|---|
| `Trans.NARSA2021.xlsx` | `3-4`, `5(1)5(2)`, `6`, `7` | categories / provinces / provenance / exam centers | |
| `Trans.NARSA2022.xlsx` | `3-4`, `5(1)5(2)`, `6`, `7` | same | |
| `Trans.NARSA2023.xlsx` | `3-4`, `5`, `6`, `7` | same | sheet `5` **renamed** vs 2021/22 |

Content per workbook:
- **Sheet `3-4`** — fleet ("parc") evolution + registrations by category (`Motocyclettes`, `Voitures de tourisme`, `Véhicules utilitaires`), years 2012→2023 embedded. National level.
- **Sheet `5`** — new registrations by **registration center / province** (~75 provinces/prefectures) × {`Total`, `Véhicules utilitaires`, `Voitures de tourisme`, `Motocyclettes`}.
- **Sheet `6`** — registrations by **provenance** (new/used; made-in-Morocco/imported/auction). National level.
- **Sheet `7`** — **driving licenses** by exam center (~75 centers), 3 years of history embedded per file.

### Known data-quality issues (these are *features*, not bugs — they drive the validation story)
- Bilingual FR/AR: French and Arabic columns sit side-by-side on the same rows.
- Multi-row merged headers (title + subtitle rows).
- Values stored as floats with junk fractions (`2950056.3333333`).
- Cross-year layout drift: sheet renamed (`5(1)5(2)` → `5`), year windows shift, columns move.
- Inconsistent place names (`"Laksar lakbir"` vs `"Ksar El-Kébir"`), trailing spaces (`" Motocyclettes"`).

### Resulting ML dataset
A tidy panel of **~75 provinces × 4 vehicle categories × 3–4 years ≈ several hundred to ~1,000 rows**, plus a **national fleet time series (2008–2023)** usable as a secondary/auxiliary signal.

> **Honest scope note:** this is a *small* dataset. The modeling goal is a **rigorous, correctly-evaluated forecast that beats a naive baseline**, with full reproducibility and monitoring — not a state-of-the-art score.

---

## 3. Machine-learning problem definition

### Primary task (supervised, panel)
- **Unit:** province × vehicle category × year.
- **Target:** registrations count for year *t* (or *t+1*) by province/category.
- **Features:** lagged counts (t-1, t-2), growth rates, 12-region one-hot, category one-hot, national totals (from sheet `6`/`3-4`), rolling means.
- **Models:** linear/Ridge baseline → Gradient Boosted Trees (LightGBM / XGBoost) → optional small hierarchical model (national → region → province).
- **Evaluation (no leakage):** time-based walk-forward split. Train ≤2022, validate 2022, **test on 2023**. Metrics: **MAE, RMSE, MAPE, WMAPE**, always compared against a **persistence baseline** ("same as last year") and a **mean baseline**.

### Secondary task (optional, cheap)
- **National fleet (parc) time series** (2008–2023, ~15 points) forecast with ETS/linear trend — used as a sanity check and a second registered model.

### Stretch task (only if time permits)
- **Anomaly detection** per province: flag provinces whose actual registrations fall outside the model's prediction interval (doubles as a data-quality monitor).

---

## 4. Architecture

```
                    data.gov.ma (CKAN API / XLSX downloads)
                                 │
                                 ▼
              ┌──────────────────────────────────────┐
              │  Airflow DAG (orchestration)          │
              │  ingest → validate → train → evaluate │
              └──────────────────────────────────────┘
                     │                      │
              DVC (data & artifact         MLflow
               versioning + pipeline)      (tracking + registry)
                     │                      │
                     ▼                      ▼
              ┌──────────────────────────────────────┐
              │  Docker images: training job, API     │
              └──────────────────────────────────────┘
                                 │
                                 ▼
              ┌──────────────────────────────────────┐
              │  Docker Compose: FastAPI serving      │
              │  (+ MLflow server, Airflow)           │
              └──────────────────────────────────────┘
                                 │
                                 ▼
                    Monitoring / drift report (Evidently)
```

---

## 5. Recommended stack (and rationale)

**All free / open-source. Recommended for a 2-week scope:**

| Tool | Role | Why | Risk / note |
|---|---|---|---|
| **Git + GitHub** | version control, PRs, issues | non-negotiable | use feature branches + PRs |
| **Python 3.11 + Poetry** | env & dependency management | reproducible env | `uv` is a faster alternative |
| **DVC** | data + artifact versioning, `dvc.yaml` pipeline | reproducibility is a core grade | local remote is fine (no cloud creds) |
| **MLflow** | experiment tracking + model registry | the ML-lifecycle grade | run tracking server + registry in Docker |
| **Airflow** | orchestration (scheduled DAG) | the "scheduling/orchestration" box | run via Docker Compose (or Astro CLI) |
| **Docker** | containerize training job + serving API | portability + the "containerization" box | low risk, high value |
| ~~Kubernetes (kind)~~ | ~~deploy the serving API~~ | **CUT** (decision J1) | highest risk; freed ~1.5 days for model quality + docs |
| **Pandera / Great Expectations** | data validation on the messy workbooks | cheap, directly addresses the real data mess | pick one |
| **Evidently AI** (optional) | data/prediction drift reports | the "monitoring" box | stretch — custom stats fallback |
| **pre-commit + `make ci`** | local CI gate: lint, format, tests, DVC repro check, docker build | "CI/CD" box **without GitHub** | replaces GitHub Actions |
| **Gitea** (optional, later) | self-hosted git remote + Actions if a remote becomes necessary | recovers CI/CD + PR workflow locally | only if GitHub stays unavailable |

> **No-remote adaptation:** with git local-only there is no PR review flow and no hosted CI. The "CI/CD" capability is therefore demonstrated by a **`make ci` target** (lint + tests + `dvc repro` check + `docker build`) enforced by **pre-commit hooks** before every commit, and by a **tagged release** (`v1.0.0`) at the end. This is documented as an explicit design decision (ADR) in the report — it is a legitimate substitute, not a gap.

### Suggested priority (what to guarantee vs stretch)
1. **Guaranteed (core):** Git, Docker, DVC, MLflow, Airflow, Pandera, FastAPI serving.
2. **High-value add:** Evidently drift report, model card.
3. **Stretch:** local CI gate (`make ci` + pre-commit), hyperparameter tuning with Optuna, anomaly-detection model.

### Deployment scope (simplified — Kubernetes cut)
- **Kubernetes was removed from scope on Day 1** to protect the 2-week deadline.
- Serving target is **Docker Compose**: FastAPI (model API) + MLflow server + Airflow in one `docker-compose.yml`.
- This keeps containerization as the graded capability, with zero cluster-management overhead.
- Trade-off recorded as an ADR (`docs/decisions/0004-no-kubernetes.md`).

---

## 6. Repository layout (target)

```
mlops-narsa/
├── README.md
├── pyproject.toml            # Poetry deps
├── Makefile                  # one-command entry points
├── .github/workflows/ci.yml  # (stretch)
├── dvc.yaml / dvc.lock       # pipeline stages
├── params.yaml               # hyperparams, paths, split config
├── data/
│   ├── raw/                  # DVC-tracked XLSX
│   ├── interim/              # parsed per-sheet
│   └── curated/              # tidy panel (parquet)
├── src/narsa/
│   ├── ingest.py             # openpyxl → raw parquet
│   ├── clean.py              # tidy panel + name normalization
│   ├── validate.py           # Pandera schemas
│   ├── features.py           # lags, growth, encodings
│   ├── train.py              # models + MLflow logging
│   ├── evaluate.py           # time-based metrics + plots
│   └── serve.py              # FastAPI app
├── dags/narsa_pipeline.py    # Airflow DAG
├── deploy/
│   ├── Dockerfile.train
│   ├── Dockerfile.api
│   └── (k8s cut — see ADR 0004)
├── tests/                    # unit + integration
└── docs/                     # architecture, decisions, report
```

---

## 7. Detailed plan & timeline (2 weeks)

> Working assumption: ~5 focused days/week. Each day ends with a **commit + short notes**. Two formal **review gates** (end of week 1, end of week 2) so work is never "one-shot."

### Week 1 — Foundation, data, first model

| Day | Focus | Deliverables | Gate |
|---|---|---|---|
| **1** | Setup & scope freeze | Git repo + skeleton, `uv` env, README, DVC + local remote, Docker Compose stack, pre-commit; freeze ML task + success criteria | — |
| **2** | Data acquisition | `dvc init`, remote configured; download 3 workbooks (+ accidents for optional enrich); `ingest.py` → raw parquet; data added to DVC | — |
| **3** | Cleaning + validation | `clean.py` → tidy panel (handle bilingual cols, merged headers, renames, name normalization); `validate.py` with Pandera; curated parquet | — |
| **4** | EDA + features | EDA notebook (region patterns, growth); `features.py` (lags, growth, region/category encodings); define time-based split | — |
| **5** | Baselines + first models | naive/mean baselines; Ridge + LightGBM; MLflow tracking wired; evaluate on 2023 holdout | — |
| **6** | Orchestrate + containerize | Airflow DAG (ingest→validate→train→evaluate); `dvc.yaml` pipeline; `Dockerfile.train`; one-command full run | — |
| **7** | **Review Gate 1** | Demo: reproducible pipeline + first model vs baseline; adjust scope/stack based on what actually worked | ✅ |

### Week 2 — Productionize, harden, capstone

| Day | Focus | Deliverables | Gate |
|---|---|---|---|
| **8** | Registry & second model | alias `champion` dans le registre, model card; modele **permis de conduire** (2020-2023, 3 annees predictibles) | — |
| **9** | Serving | `serve.py` : chargement du champion depuis le registre, `/predict`, validation pydantic; image API verifiee | — |
| **10** | Intervalles & anomalies | intervalles de prediction calibres, detection des centres hors bande (le monitoring devient le produit) | — |
| **11** | **Interface responsive** | SPA mobile-first servie par FastAPI (HTML/CSS/JS, sans framework lourd) : tendances, selecteur centre x categorie, prevision + intervalle, version du modele | — |
| **11b** | Monitoring | Evidently (ou calcul maison) : derive train vs 2023, suivi des residus | — |
| **12** | CI local + release | `pre-commit` hooks (ruff/black/mypy, secret scan); `make ci` = tests + `dvc repro` check + `docker build`; tag `v1.0.0` | — |
| **13** | Docs & tests & polish | unit/integration tests; README run instructions; architecture diagram; final report | — |
| **14** | **Review Gate 2** | Fresh-clone reproducibility run (full pipeline from scratch); record demo; submission prep | ✅ |

### Fallback plan (if time runs short)
- Cut in this order: anomaly-detection stretch → `make ci` reduced to tests only → Evidently (use custom stats) → Optuna tuning.
- **Never cut:** data validation, time-based evaluation, DVC reproducibility, MLflow registry, clean README/report.

---

## 8. Success criteria ("definition of done")

**Model quality**
- Time-based holdout evaluation on 2023 (no leakage), reported **vs a persistence baseline**.
- At least 2 model families compared, all tracked in MLflow, best model promoted to **Production** in the registry.
- Error analysis by region and category documented.

**MLOps infrastructure**
- Full pipeline reproducible from a fresh `git clone` + `dvc pull` + one command.
- Data versioned (DVC), pipeline defined (`dvc.yaml`), experiments tracked (MLflow), artifacts registered.
- Scheduled/orchestrated run via Airflow DAG.
- Data validation (Pandera) that *actually catches* the NARSA layout quirks.
- Containerized training + serving; serving reachable via API.
- Containerized serving via Docker Compose (FastAPI reachable, MLflow registry as model source).
- Monitoring/drift report.

**Documentation**
- README with exact run instructions; architecture diagram; decisions log (ADRs); final report mapping each criterion to evidence.

---

## 9. Risks & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| NARSA files are messier than expected | High | Day 3 dedicated to cleaning; Pandera validation to codify assumptions |
| Small dataset → weak model | High | Frame success as "beats baseline with honest evaluation"; add panel features + hierarchical structure |
| Airflow + MLflow + DVC + serving in 2 weeks | Medium | K8s cut on J1; single Docker Compose stack; explicit cut-list |
| Scope creep | Medium | Frozen scope on Day 1; new ideas go to "stretch/backlog" |
| Local env/tooling friction | Medium | Day 1 dedicated to setup; containerize early; document exact commands |

---

## 10. Resolved decisions & remaining defaults

**Resolved** (see the decision table at the top): stack confirmed, target = province × category, local repo, local DVC remote, French deliverables.

**Defaults taken without further asking** (flag now if any is wrong):

| Topic | Default |
|---|---|
| Stretch items in scope | **Evidently** → in. **Optuna** → only if Day 8 is on schedule. **Anomaly model** → backlog. **Kubernetes** → **CUT**. **Gitea / hosted CI** → out. |
| Project name | `mlops-narsa` |
| Python | 3.11 + **`uv`** (Poetry unavailable in env; `uv` gives lockfile + pinned interpreter) |
| Orchestration runtime | Airflow in Docker Compose (LocalExecutor) |
| MLflow backend | SQLite + local artifact store, served by `mlflow server` in Docker |
| Training data split | train ≤ 2021, validate 2022, **test 2023** |
| Primary metric | **WMAPE** vs. persistence baseline (MAPE as secondary) |

### French deliverable checklist (for the report)

- [ ] Interface web responsive (mobile + desktop) servie par l'API
- [ ] `README.md` (FR) — installation, commandes, reproduction
- [ ] `docs/rapport.md` (FR) — problématique, données, méthodologie, résultats, limites
- [ ] `docs/decisions/` (FR) — ADRs courtes (choix de stack, évaluation temporelle, absence de dépôt distant)
- [ ] `docs/architecture.png` + schéma du pipeline
- [ ] Notebook EDA commenté (FR)
- [ ] Support de soutenance (FR)

---

*Next step: Day 1 — setup + scope freeze. Scaffold the local git repo, Poetry env, and Docker Compose stack.*
