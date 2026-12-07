# Analyse exploratoire — immatriculations de véhicules (NARSA)

> Note générée automatiquement par `python -m narsa.eda`.

## 1. Volumétrie

- Panel : **675 lignes** = 3 années × 75 centres × 3 catégories.
- Permis de conduire : historique plus long (2020-2023) grâce au recouvrement des colonnes-années dans les classeurs.

## 2. Tendances

| Année | Immatriculations |
|---|---|
| 2021 | 228 811 |
| 2022 | 209 325 |
| 2023 | 200 610 |

L'année 2023 est en **-4.2 %** par rapport à 2022. Le marché se contracte, ce qui rend la baseline de persistance plus difficile à battre en période de baisse.

| Catégorie | Total 2021-2023 | Part |
|---|---|---|
| Voitures de tourisme | 415 989 | 65.1 % |
| Véhicules utilitaires | 154 764 | 24.2 % |
| Motocyclettes | 67 993 | 10.6 % |

## 3. Concentration géographique

Les cinq premières régions concentrent **81.9 %** des immatriculations.

| Région | Immatriculations 2023 |
|---|---|
| Casablanca - Settat | 72 943 |
| Rabat - Salé - Kénitra | 39 472 |
| Tanger - Tétouan - Al Hoceima | 18 767 |
| Marrakech - Safi | 18 002 |
| Fès - Meknès | 15 058 |
| Souss - Massa | 13 132 |

## 4. Hétérogénéité des trajectoires

- Variation 2022 → 2023 par centre : médiane **-10.0 %**, minimum **-45.9 %**, maximum **+39.7 %**.
- 61 centres sur 75 sont en baisse.
- Conséquence pour la modélisation : une moyenne nationale unique serait très mauvaise ; les variables propres au centre (retard, part de catégorie) sont indispensables.

## 5. Conséquences pour la modélisation

- Seules **2 années cibles** sont prédictibles (2022, 2023), soit 450 observations : les modèles doivent être **fortement régularisés**.
- Les variables de retard (`registrations_lag1`) et le parc national sont disponibles pour toutes les lignes ; les permis de conduire manquent pour quelques centres (imputation nécessaire).
- L'évaluation doit se faire **par année cible** et face à une baseline de persistance, jamais en validation croisée aléatoire.

## 6. Figures

![immatriculations_par_annee.png](figures/immatriculations_par_annee.png)
![top_centres_2023.png](figures/top_centres_2023.png)
![immatriculations_par_region_2023.png](figures/immatriculations_par_region_2023.png)
![variation_2022_2023.png](figures/variation_2022_2023.png)
