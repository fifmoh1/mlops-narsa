# Prévision des immatriculations de véhicules au Maroc
## Un pipeline MLOps appliqué aux données ouvertes de data.gov.ma

---

## 1. Problématique

La NARSA (Agence Nationale de la Sécurité Routière) publie chaque année, sur le portail
national [data.gov.ma](https://data.gov.ma), des classeurs Excel décrivant le parc
automobile marocain, les immatriculations de véhicules neufs et d'occasion, et les permis
de conduire délivrés.

**Question posée :** peut-on construire un système qui, à partir de ces publications
annuelles, prévoie les immatriculations par centre et par catégorie de véhicule — et
surtout, un système qui reste *fiable* quand les fichiers changent de forme d'une année
sur l'autre ?

Le projet est autant un exercice de **fiabilité** que de performance prédictive : les
fichiers sources évoluent, et un pipeline qui se casse silencieusement à la première
publication modifiée n'a aucune valeur.

---

## 2. Données

### 2.1 Source et volume

| Source | Contenu | Granularité | Volume retenu |
|---|---|---|---|
| `Trans.NARSA2021.xlsx` | parc, immatriculations, provenance, permis | centre / catégorie / année | — |
| `Trans.NARSA2022.xlsx` | idem | idem | — |
| `Trans.NARSA2023.xlsx` | idem (feuille renommée) | idem | — |

Tables construites :

| Table | Lignes | Grain |
|---|---|---|
| `panel.parquet` | 675 | année × centre (75) × catégorie (3) |
| `licenses.parquet` | 300 | année (2020-2023) × centre (75) |
| `fleet_national.parquet` | 28 | année × catégorie de parc |

### 2.2 Difficultés réelles rencontrées

Ces difficultés ne sont pas des exercices artificiels : elles ont toutes été rencontrées
dans les fichiers, et elles ont dicté l'architecture.

1. **En-têtes multi-lignes et bilingues.** Chaque feuille empile un titre, un sous-titre,
   puis quatre lignes d'en-tête alternant arabe et français. La ligne utile n'est pas la
   première : elle est localisée par recherche de motif (`Total` puis `Véhicules`).
2. **Lignes de régions intercalées.** Dans la feuille des immatriculations par centre,
   chaque région précède ses centres. La région d'un centre est donc **héritée du
   contexte** de lecture, et non portée par la ligne.
3. **Dérive de nommage de feuille.** La feuille `5(1)5(2)` (fichiers 2021-2022) devient
   `5` (fichier 2023). La résolution se fait par alias puis par préfixe, jamais par
   position.
4. **Dérive de position des colonnes d'années.** Dans la feuille des permis, l'année
   n'occupe pas la même colonne selon le fichier (colonne B en 2021, colonne C en 2022
   et 2023). Les colonnes-années sont **détectées depuis la ligne d'en-tête**.
5. **Valeurs numériques bruitées.** Présence de flottants parasites
   (`2950056.333333335`) et de libellés incohérents (`Laksar lakbir`, `TATA`,
   `Casablanca- Settat`).

**Résultat après normalisation :** 75 centres et 12 régions, **identiques sur les trois
années**, sans table de correspondance manuelle.

### 2.3 Contrôles de cohérence (validation métier)

Au-delà des schémas Pandera (types, domaines, unicité, complétude), trois contrôles
métier sont exécutés :

| Contrôle | Résultat |
|---|---|
| `somme(centres) + service central = total général déclaré` | ✅ 380 / 478 / 559 selon l'année |
| `parc total = somme des catégories` | ✅ à l'arrondi près |
| Ruptures de série | ⚠️ 2012→2018 (années absentes de la publication), 2021→2022 (−12,97 %) |

La rupture 2021→2022 est une **révision de la définition du parc** entre deux
publications : le même parc 2021 vaut 4 911 464 dans le fichier 2021 et 4 064 534 dans le
fichier 2022. Ce point est documenté et non corrigé — corriger reviendrait à inventer une
donnée.

---

## 3. Méthodologie

### 3.1 Cadre d'évaluation

- **Split strictement temporel** : apprentissage ≤ 2022, test = 2023. Aucune validation
  croisée aléatoire : mélanger les années reviendrait à entraîner sur le futur.
- **Métrique principale : WMAPE** (erreur absolue pondérée par le volume), exprimée en
  pourcentage. Plus robuste que le MAPE, qui explose sur les petits centres.
- **Toute métrique est comparée à une baseline.** Une prévision qui ne bat pas la
  persistance n'apporte rien.

### 3.2 Features (sans fuite)

Pour prédire l'année `t`, seules les informations disponibles fin `t-1` sont utilisées :
retards `t-1` et `t-2`, croissance, part de la catégorie dans le centre, permis délivrés
`t-1`/`t-2`, parc national `t-1` et sa croissance, indicatrices région et catégorie.

### 3.3 Décision de modélisation : prédire un ratio, pas un niveau

Avec une seule année d'apprentissage (225 observations), prédire le **niveau** échoue.
Le modèle prédit donc un **ratio de correction** :

```
ratio = immatriculations(t) / immatriculations(t-1)
prévision = immatriculations(t-1) × ratio_prédit
```

Un ratio proche de 1 redonne exactement la persistance : le modèle part *de* la baseline
et n'apprend qu'un écart, avec un **rétrécissement** `ratio = 1 + λ(ratio_modèle − 1)`.

`α` (régularisation Ridge) et `λ` sont choisis par **validation croisée groupée par
région** (`GroupKFold`) : une région n'est jamais simultanément en apprentissage et en
validation, et aucune information de l'année de test n'est utilisée.

### 3.4 Intervalles et détection d'anomalies

Les intervalles reposent sur la **prédiction conforme** (ADR 0008) :

- scores calculés **hors-pli** sur l'année d'apprentissage (`GroupKFold` par région) :
  aucune observation ne sert à la fois à entraîner et à calibrer ;
- score **normalisé par la taille du centre** (`|observé − prédit| / référence`), ce qui
  produit des intervalles proportionnés à l'ordre de grandeur ;
- quantile avec **correction de petit échantillon** de Vovk : `ceil((n+1)·niveau)/n` ;
- l'année de test ne sert **qu'à mesurer** la couverture, jamais à la régler.

La garantie de couverture est donc finie (hypothèse d'échangeabilité seule), et la
couverture affichée est une mesure hors échantillon.

---

## 4. Résultats

### 4.1 Cible principale — immatriculations

| Modèle | WMAPE global | WMAPE centre médian | Centres battus |
|---|---|---|---|
| **Persistance (champion)** | **10,36 %** | 16,85 % | — |
| LightGBM (ratio) | 10,72 % | **14,53 %** | **53,3 %** |
| Ridge (ratio) | 16,73 % | 16,88 % | 44,0 % |
| Persistance + croissance moyenne | 16,32 % | — | — |
| Moyenne région × catégorie | 100,97 % | — | — |
| Moyenne par catégorie | 112,29 % | — | — |

### 4.2 Cible secondaire — permis de conduire (2020-2023)

| Modèle | WMAPE |
|---|---|
| **Persistance (champion)** | **5,48 %** |
| LightGBM (ratio) | 7,04 % |
| Ridge (ratio) | 12,23 % |

### 4.3 Interprétation — le résultat principal

**Sur les deux cibles, aucun modèle appris ne bat la persistance.** Ce n'est pas un échec
d'implémentation, c'est une propriété des données, et le projet l'assume :

1. **Les séries annuelles sont lisses.** Un centre qui immatriculait 12 000 véhicules en
   fait rarement 6 000 l'année suivante.
2. **Le signal exploitable est un drift global**, pas une structure par centre : la médiane
   des erreurs relatives de la persistance est de **−10,8 %**. La persistance se trompe de
   façon *systématique*, mais se trompe peu en *amplitude relative*.
3. **Le WMAPE agrégé est dominé par les gros centres.** LightGBM est meilleur sur le
   **centre médian** (14,53 % contre 16,85 %) et bat la persistance sur **53 % des
   centres** : il capture mieux la dynamique du centre typique, mais dégrade les très gros
   centres, ce qui pénalise l'agrégat.

**Conséquence de gouvernance :** le registre MLflow contient le **champion mesuré**, qui
est ici la persistance. Le pipeline refuse de promouvoir un modèle qui n'apprend rien.
C'est un choix explicite, pas un contournement : la persistance est traitée comme un
modèle candidat à part entière (`DummyRegressor(constant=1)`), enregistré et servi comme
les autres.

### 4.4 Ce que le système apporte malgré tout

| Apport | Mesure |
|---|---|
| **Intervalles conformes** | couverture 80 % → **87,6 %** ; 95 % → **95,1 %** (mesurée hors échantillon) |
| **Détection d'anomalies** | **11** centres hors bande sur 225 observations (**4,9 %**, contre 5 % attendus) |
| **Erreur médiane relative** | −10,8 % (drift systématique quantifié) |

Les anomalies détectées sont exploitables telles quelles : par exemple Midar
(motocyclettes) observé à 192 contre 82 attendus (**+134 %**), ou Benghrir — soit une
erreur de saisie dans la publication, soit un choc local réel. Dans les deux cas, la
question mérite d'être posée, et un tableur ne la pose pas.

---

## 5. Architecture MLOps

```
data.gov.ma (API CKAN)
        │
        ▼
  Airflow (DAG mensuel) ── ingest → clean → validate → eda → train
        │
        ├── DVC   : versionnement des données + pipeline reproductible (`dvc repro`)
        ├── MLflow : suivi d'expériences + registre (alias `champion`)
        ▼
  Docker Compose : API FastAPI (modèle + interface) · serveur MLflow · Airflow
        │
        ▼
  Interface web responsive + intervalles + anomalies
```

### 5.1 Composants et justification

| Composant | Rôle | Justification |
|---|---|---|
| **Git** | versionnement du code | dépôt local (GitHub indisponible — ADR 0003) |
| **DVC** | données + pipeline | `dvc repro` reconstruit le pipeline ; cache évite de retélécharger |
| **MLflow** | tracking + registre | comparaison des campagnes, promotion par alias |
| **Airflow** | orchestration | planification mensuelle, reprise sur échec, traçabilité (`LocalExecutor` sur PostgreSQL — ADR 0007) |
| **Pandera** | validation | détecte la dérive de schéma avant qu'elle ne pollue l'entraînement |
| **Docker Compose** | déploiement | un artefact, quatre services, pas de cluster à maintenir |
| **FastAPI** | service | API + interface dans le même conteneur |
| **Interface SPA** | restitution | mobile-first, sans framework front (ADR 0005) |

**Répartition des responsabilités entre Git et DVC :** DVC possède les données
(volumineuses, binaires) ; Git possède les rapports (petits, lisibles — voir le `diff` du
JSON d'entraînement a une réelle valeur). Mélanger les deux rendrait `dvc status`
perpétuellement sale.

### 5.2 Reproductibilité

```bash
uv sync --all-groups   # environnement épinglé (uv.lock, Python 3.11)
dvc pull               # données depuis le remote local ../dvc-storage
dvc repro              # ingest → clean → validate → eda → train
make up                # MLflow + Airflow + API/interface
```

`make ci` exécute : `ruff` (lint + format), `mypy`, `pytest`, vérification de fraîcheur du
pipeline DVC, construction de l'image API.

### 5.3 Prévention du *training-serving skew*

Un module d'inférence dédié reconstruit les variables pour une année **non observée**
(2024, 2025…). Un test automatisé vérifie que, pour l'année 2023, ce chemin produit des
variables **strictement identiques** à celles du chemin d'apprentissage. C'est le défaut
le plus classique des systèmes ML en production, et il est ici verrouillé par un test.

---

## 6. Limites

1. **Volume très faible.** 225 observations d'apprentissage, 225 de test. Les conclusions
   sur la supériorité de la persistance sont robustes (deux cibles, trois familles de
   modèles), mais les intervalles restent approximatifs.
2. **Une seule année de test.** Impossible de mesurer la stabilité inter-annuelle de la
   performance. La publication 2024 permettra un second point.
3. **Révision des données sources non corrigée.** La rupture 2021→2022 sur le parc est
   documentée, pas lissée.
4. **Pas de montée en charge.** Un seul conteneur API, pas de réplication (Kubernetes
   écarté — ADR 0004).
5. **Couverture géographique partielle.** 75 centres d'immatriculation ne recouvrent pas
   exactement les 75 provinces administratives (ex. Casa Nord/Est/Sud/Bernoussi sont des
   centres, pas des provinces).

---

## 7. Conclusion

Le projet livre un pipeline MLOps complet et vérifiable de bout en bout sur des données
ouvertes marocaines réelles : ingestion depuis l'API CKAN, nettoyage de classeurs
hétérogènes, validation stricte, entraînement évalué honnêtement, registre de modèles,
orchestration, conteneurisation, API et interface responsive.

Son résultat le plus intéressant est **négatif et assumé** : sur des séries annuelles
lisses et avec un historique court, la persistance est un concurrent difficile à battre.
Plutôt que de forcer un modèle à « gagner » artificiellement, le système le constate,
l'enregistre comme champion, et **déplace la valeur ajoutée vers ce qu'un modèle apporte
réellement** : des intervalles à garantie de couverture (95,1 % mesurée hors échantillon) et
une détection d'anomalies exploitable.

C'est, à notre sens, la démonstration la plus honnête de ce que doit être une pratique
MLOps : moins un concours de performance qu'un ensemble de garde-fous qui empêchent de
servir en production quelque chose qui ne fait pas mieux que la veille.
