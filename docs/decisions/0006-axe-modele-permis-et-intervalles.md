# ADR 0006 — Deuxième cible (permis) et bascule vers les intervalles de prédiction

- **Statut :** accepté
- **Date :** Jour 7 (Review Gate 1)

## Contexte

Le bilan du Jour 5 est sans ambiguïté : sur la cible principale (immatriculations par
centre), **aucun modèle appris ne bat la persistance** en WMAPE global.

| Modèle | WMAPE global | WMAPE centre médian | Centres battus |
|---|---|---|---|
| Persistance (champion) | 10,36 % | 16,85 % | — |
| LightGBM (ratio) | 10,72 % | 14,53 % | 53,3 % |
| Ridge (ratio) | 16,73 % | 16,88 % | 44,0 % |

Deux causes structurelles : une seule année d'apprentissage (2022) et un `lag2`
intégralement manquant pendant l'entraînement.

## Décision

1. **Ajouter une deuxième cible** : les **permis de conduire délivrés par centre
   d'examen**. Les classeurs embarquent trois colonnes-années superposées, ce qui donne
   un historique **2020-2023** — soit trois années prédictibles et un `lag2` réellement
   renseigné à l'entraînement.
2. **Ne plus vendre uniquement une prévision ponctuelle** : produire des **intervalles de
   prédiction** et signaler les centres dont la valeur observée sort de la bande attendue.

## Justification

- Les permis sont déjà extraits, nettoyés et validés (Jour 3) : le coût marginal est faible.
- Un historique plus long est la seule façon honnête de donner une chance à un modèle appris
  de battre la persistance.
- Les intervalles changent la nature de la valeur produite : « ce centre est-il dans la
  norme ? » est une question qu'un tableur ne tranche pas, et qui ne dépend pas de la
  performance du point-forecast. Cela sécurise l'axe « qualité du modèle » quel que soit
  le résultat de la prévision ponctuelle.
- Un intervalle s'évalue sur sa **couverture** (proportion d'observations réellement dans
  la bande), métrique indépendante du WMAPE.

## Conséquences

- Le registre MLflow contient deux modèles nommés : `narsa-registrations` et
  `narsa-licenses`.
- La qualité des intervalles doit être annoncée avec prudence : avec ~225 observations,
  les bandes seront larges. La couverture empirique est reportée, pas supposée.
- L'interface web affiche la prévision **et** son intervalle : c'est le livrable visible
  de cette décision.
