# Prévoir les immatriculations de véhicules au Maroc
## Un pipeline MLOps appliqué aux données ouvertes de data.gov.ma

**Younes El Bachiri** · **Mohammed Fifani**

Projet MLOps — données ouvertes du Royaume du Maroc
Version `v1.0.0` · 81 tests · 8 décisions d'architecture documentées

---

## Résumé

La NARSA publie chaque année, sur le portail national [data.gov.ma](https://data.gov.ma),
des classeurs décrivant le parc automobile marocain, les immatriculations par centre et les
permis de conduire délivrés. Nous en construisons un **pipeline MLOps complet** : ingestion
par API, nettoyage de classeurs hétérogènes, validation contractuelle, entraînement évalué
sans fuite temporelle, registre de modèles, orchestration planifiée, conteneurisation, API
et interface web responsive.

Le résultat principal est **négatif et assumé** : aucun modèle appris ne bat la simple
reconduction de l'année précédente. Plutôt que de forcer un modèle à « gagner », le système
enregistre la persistance comme championne mesurée et **déplace la valeur ajoutée vers
l'incertitude** : des intervalles à garantie de couverture (95,1 % mesurés) et la détection
des centres atypiques.

---

## Sommaire

1. [Problématique](#1-problématique)
2. [Données](#2-données)
3. [Méthodologie](#3-méthodologie)
4. [Résultats](#4-résultats)
5. [Ce que le système apporte](#5-ce-que-le-système-apporte)
6. [Architecture et reproductibilité](#6-architecture-et-reproductibilité)
7. [Limites](#7-limites)
8. [Conclusion](#8-conclusion)
9. [Annexes](#9-annexes)

---

## 1. Problématique

La NARSA publie ses données sous forme de **classeurs Excel annuels**, sans interface de
programmation : il faut télécharger, décoder et deviner la structure. Deux questions en
découlent, et la seconde est la plus difficile.

| | Question |
|---|---|
| **Métier** | Peut-on anticiper les immatriculations d'un centre, par catégorie de véhicule, pour l'année suivante ? |
| **Ingénierie** | Peut-on le faire de façon reproductible, sans se casser silencieusement quand le producteur modifie la forme de ses fichiers ? |

> Le vrai livrable est un système qui doute, pas un chiffre.

---

## 2. Données

### 2.1 Volumétrie

| Table | Lignes | Grain |
|---|---|---|
| `panel.parquet` | 675 | année (3) × centre (75) × catégorie (3) |
| `licenses.parquet` | 300 | année (2020-2023) × centre (75) |
| `fleet_national.parquet` | 28 | année × catégorie de parc |

![Immatriculations par catégorie et par année](figures/volumes_par_categorie.svg)

*Figure 1 — Volumes observés. Les voitures de tourisme pèsent 65 % du total ; le marché se
contracte de 4,2 % entre 2022 et 2023.*

### 2.2 Difficultés réelles rencontrées

Ces difficultés ne sont pas des exercices : elles ont dicté l'architecture.

| Problème rencontré | Traitement |
|---|---|
| En-têtes sur quatre lignes, alternant arabe et français | Localisation de la ligne utile par motif |
| Lignes de régions intercalées entre les centres | Héritage de la région par contexte de lecture |
| La feuille `5(1)5(2)` devient `5` en 2023 | Résolution par alias puis préfixe, jamais par position |
| La colonne de l'année se décale de B vers C | Détection depuis la ligne d'en-tête |
| Flottants parasites (`2950056.333333335`), libellés incohérents | Normalisation (accents, espaces, casse) |

Après normalisation : **75 centres et 12 régions, identiques sur les trois années**, sans
table de correspondance manuelle.

### 2.3 Concentration géographique

![Immatriculations par région en 2023](figures/regions_2023.svg)

*Figure 2 — Casablanca-Settat concentre à elle seule 36 % du volume national. Les cinq
premières régions en représentent 82 %.*

### 2.4 Contrôles de qualité

Deux niveaux : la **forme** (schemas Pandera : types, domaines, unicité, complétude) et le
**sens** (contrôles métier).

| Contrôle métier | Résultat |
|---|---|
| `somme(centres) + service central = total déclaré` | ✅ 380 / 478 / 559 selon l'année |
| `parc total = somme des catégories` | ✅ à l'arrondi près |
| Ruptures de série | ⚠️ 2012→2018 (années absentes), 2021→2022 (−12,97 %) |

La rupture 2021→2022 révèle une **révision de définition** entre publications : le parc 2021
vaut 4,91 M dans le fichier 2021 et 4,06 M dans le fichier 2022. Nous la **documentons sans la
corriger** — corriger reviendrait à inventer une donnée.

---

## 3. Méthodologie

### 3.1 Cadre d'évaluation

- **Split strictement temporel** : apprentissage 2022, test 2023. Jamais de validation croisée
  aléatoire, qui reviendrait à entraîner sur le futur.
- **Métrique principale : WMAPE** (erreur absolue pondérée par le volume), plus robuste que le
  MAPE, qui explose sur les petits centres.
- **Toute métrique est comparée à une baseline** : une prévision qui ne bat pas la persistance
  n'apporte rien.

### 3.2 Prédire un ratio, pas un niveau

Avec 225 observations d'apprentissage, prédire le **niveau** échoue. Le modèle prédit donc un
**ratio de correction** :

```
ratio  = y(t) / y(t−1)
prévision = y(t−1) × (1 + λ · (ratio_modèle − 1))
```

Un ratio proche de 1 redonne exactement la persistance : le modèle part *de* la baseline et
n'apprend qu'un écart. `λ = 0` ignore le modèle, `λ = 1` lui fait entièrement confiance.

### 3.3 Réglage sans fuite

`α` (régularisation Ridge) et `λ` sont choisis par **validation croisée groupée par région**
(`GroupKFold`) à l'intérieur de l'année d'apprentissage : une région n'est jamais des deux
côtés, et l'année de test n'est jamais utilisée pour régler.

---

## 4. Résultats

### 4.1 La persistance gagne

![Comparaison des modèles](figures/comparaison_modeles.svg)

*Figure 3 — WMAPE sur l'année de test 2023. Plus bas est mieux ; la ligne pointillée
matérialise la performance à battre.*

| Modèle | WMAPE global | WMAPE centre médian | Centres battus |
|---|---|---|---|
| **Persistance (championne)** | **10,36 %** | 16,85 % | — |
| LightGBM (ratio) | 10,72 % | **14,53 %** | **53,3 %** |
| Ridge (ratio) | 16,73 % | 16,88 % | 44,0 % |
| Persistance + croissance moyenne | 16,32 % | — | — |
| Moyenne région × catégorie | 100,97 % | — | — |

Sur la **seconde cible** (permis de conduire, historique 2020-2023), même verdict :
5,48 % pour la persistance contre 7,04 % pour LightGBM.

### 4.2 Interprétation

![Global contre centre médian](figures/global_vs_median.svg)

*Figure 4 — Le modèle appris est meilleur sur le centre médian, moins bon en agrégé.*

1. **Les séries annuelles sont lisses.** Un centre qui immatriculait 12 000 véhicules en fait
   rarement 6 000 l'année suivante.
2. **Le signal est un drift global**, pas une structure par centre : l'erreur relative médiane
   de la persistance est de **−10,8 %**. Elle se trompe systématiquement, mais peu en amplitude.
3. **L'agrégat est dominé par les gros centres.** LightGBM gagne sur le centre médian et sur
   53 % des centres, mais dégrade Casablanca — et le WMAPE suit le volume.

### 4.3 Décision de gouvernance

Le registre MLflow contient le **champion mesuré**. La persistance est traitée comme un
candidat à part entière (`DummyRegressor(constant=1)`), enregistrée, versionnée et servie.
Le pipeline refuse de promouvoir un modèle qui n'apprend rien — et le documente.

> Un système honnête est plus utile qu'un système flatteur.

---

## 5. Ce que le système apporte

### 5.1 Intervalles à garantie de couverture

![Écart de couverture conforme](figures/couverture_conforme.svg)

*Figure 5 — Écart entre couverture mesurée et niveau annoncé, en points de pourcentage. Une
barre nulle signifie un intervalle exactement calibré.*

Méthode : **prédiction conforme** (ADR 0008). Les scores sont calculés **hors-pli** sur
l'année d'apprentissage, normalisés par la taille du centre, avec la correction de petit
échantillon `ceil((n+1)·p)/n`. L'année de test ne sert **qu'à mesurer**.

| Niveau annoncé | Couverture mesurée |
|---|---|
| 80 % | 87,6 % (sur-couverture) |
| 95 % | **95,1 %** (exact) |

La sur-couverture du niveau 80 % est **assumée** : les erreurs de 2022 étaient plus dispersées
que celles de 2023, et des intervalles trop prudents valent mieux que des intervalles qui mentent.

### 5.2 Centres atypiques

![Centres atypiques détectés](figures/centres_atypiques.svg)

*Figure 6 — Écart relatif des observations 2023 sortant de l'intervalle à 95 %.*

11 centres sur 225 observations (**4,9 %**, contre 5 % attendus) sortent de la bande. Chaque
écart admet deux lectures : erreur de saisie dans la publication, ou choc local réel. Midar
(motocyclettes) affiche 192 observés contre 82 attendus (**+134 %**) ; TATA (utilitaires)
18 contre 47 (**−62 %**).

> Le système ne tranche pas : il pose la question au bon endroit.

---

## 6. Architecture et reproductibilité

```
data.gov.ma (API CKAN)
        │
        ▼
  Airflow · DAG mensuel ── ingest → clean → validate → featurize → train
        │
        ├── DVC    : données + pipeline reproductible
        ├── MLflow : expériences + registre (alias « champion »)
        ▼
  Docker Compose : PostgreSQL · MLflow · Airflow · API + interface
```

| Composant | Rôle | Justification |
|---|---|---|
| **DVC** | données + pipeline | `dvc repro` reconstruit ce qui a changé ; possession claire des données |
| **Git** | code + rapports | les rapports sont petits et lisibles : leur *diff* a de la valeur |
| **MLflow** | suivi + registre | comparaison des campagnes, promotion par alias |
| **Airflow** | orchestration | planification, reprise sur échec, traçabilité (`LocalExecutor` sur PostgreSQL) |
| **Pandera** | validation | bloque un schéma inattendu avant l'entraînement |
| **Docker Compose** | déploiement | un artefact, quatre services, aucun cluster à maintenir |
| **FastAPI + SPA** | service | API et interface mobile-first dans le même conteneur |

### Reproductibilité

```bash
uv sync --all-groups   # environnement épinglé (Python 3.11, uv.lock)
dvc pull               # données depuis le remote
dvc repro              # pipeline complet
make ci                # lint · types · 81 tests · fraîcheur DVC · build Docker
make up                # PostgreSQL + MLflow + Airflow + API/interface
```

Un test verrouille l'absence de *training-serving skew* : les variables d'inférence pour 2023
doivent être **strictement égales** à celles de l'entraînement (tolérance `1e-9`).

---

## 7. Limites

1. **225 observations** d'apprentissage et de test. La conclusion est robuste parce que répétée
   sur deux cibles, mais les intervalles restent approximatifs.
2. **Une seule année de test** : impossible de mesurer la stabilité inter-annuelle.
3. **Révision des données sources non corrigée** : documentée, pas lissée.
4. **Pas de montée en charge** : un conteneur d'API, pas de réplication (Kubernetes écarté, ADR 0004).
5. **Géographie non administrative** : Casa Nord, Casa Est, Casa Sud et Casa Bernoussi sont des
   centres d'immatriculation, pas des provinces.

---

## 8. Conclusion

Le projet livre un pipeline MLOps complet et vérifiable de bout en bout sur des données
ouvertes marocaines réelles, de l'API CKAN jusqu'à l'interface.

Son résultat le plus intéressant est négatif : sur des séries annuelles lisses et un historique
court, la persistance est un concurrent redoutable. Plutôt que de forcer un modèle à gagner,
le système le constate, l'enregistre comme champion, et déplace la valeur vers ce qu'un modèle
apporte réellement : **des intervalles à garantie de couverture et une détection d'anomalies
exploitable**.

C'est, à notre sens, la démonstration la plus honnête de ce que doit être une pratique MLOps :
moins un concours de performance qu'un ensemble de **garde-fous** qui empêchent de servir en
production quelque chose qui ne fait pas mieux que la veille.

---

## 9. Annexes

### A. Décisions d'architecture

| ADR | Sujet |
|---|---|
| 0001 | Choix du sujet et de la cible |
| 0002 | `uv` au lieu de Poetry |
| 0003 | Intégration continue locale (GitHub indisponible) |
| 0004 | Kubernetes retiré du périmètre |
| 0005 | Interface web servie par FastAPI |
| 0006 | Seconde cible (permis) et bascule vers les intervalles |
| 0007 | PostgreSQL pour Airflow (`LocalExecutor`) |
| 0008 | Prédiction conforme hors-pli |

### B. Documents liés

| Document | Contenu |
|---|---|
| `docs/soutenance.html` | support de soutenance, 15 diapositives générées depuis les artefacts |
| `docs/guide.html` | guide de lecture du dépôt |
| `reports/training_report.json` | résultats complets (baselines, modèles, calibration) |
| `reports/calibration.json` | intervalles conformes et couverture mesurée |
| `reports/analyse_exploratoire.md` | analyse exploratoire générée |

### C. Crédits

| Élément | Source | Licence |
|---|---|---|
| Photo de Casablanca (soutenance) | MustaSensei, Wikimedia Commons | CC BY-SA 4.0 |
| Figures et illustrations | générées par `tools/build_rapport_figures.py` | projet |
| Données | NARSA via data.gov.ma | ODbL |
