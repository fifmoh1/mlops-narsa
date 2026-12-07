# ADR 0001 — Sujet retenu : prévision des immatriculations NARSA

- **Statut :** accepté
- **Date :** Jour 1

## Contexte

Projet universitaire MLOps à réaliser en deux semaines, à partir de données ouvertes
de [data.gov.ma](https://data.gov.ma). Cinq directions ont été envisagées (finance,
justice, emploi, sécurité routière, transport). Le domaine **transport** a été retenu
par préférence.

## Décision

Retenir la **direction A** : prévision des **immatriculations de véhicules par province
et par catégorie**, à partir des classeurs annuels de la NARSA (2021, 2022, 2023).

## Justification

1. **Volume exploitable** : ~75 provinces × 3 catégories × 3 années, soit un panel de
   plusieurs centaines de lignes — suffisant pour un apprentissage supervisé réel.
2. **Dérive de schéma authentique** : la feuille `5(1)5(2)` devient `5` en 2023, les
   fenêtres d'années se décalent, les libellés de provinces divergent. La validation
   de données (Pandera) devient un vrai livrable, pas un exercice artificiel.
3. **Boucle de réentraînement naturelle** : un nouveau fichier est publié chaque année,
   ce qui justifie concrètement le réentraînement et le backtesting.
4. **Alternative écartée** — les indicateurs MEF 2010-2020 (direction D) ne comptent
   que 5 à 6 points par série : trop peu pour une prévision crédible en autonomie.

## Conséquences

- Le nettoyage des classeurs (en-têtes fusionnés, colonnes bilingues FR/AR) est un
  chantier à part entière → dédié au Jour 3.
- Le jeu de données restant petit, la réussite est cadrée comme « battre une baseline
  de persistance avec une évaluation temporelle honnête », pas comme un score SOTA.
