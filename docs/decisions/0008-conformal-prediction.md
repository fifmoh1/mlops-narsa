# ADR 0008 — Intervalles par prédiction conforme (au lieu de quantiles naïfs)

- **Statut :** accepté
- **Date :** Jour 14 (post-livraison)

## Contexte

La première version des intervalles prenait les quantiles empiriques des erreurs relatives
**calculées sur l'année de test (2023)**, puis mesurait la couverture… sur cette même
année. La couverture annoncée (79,6 % et 94,7 %) était donc **optimiste par construction** :
les bornes étaient réglées sur les données qui servaient à les juger.

Un examinateur attentif l'aurait relevé, à juste titre.

## Décision

Passer à la **prédiction conforme** :

1. Les scores de calibration sont calculés **hors-pli**, sur l'année d'apprentissage (2022),
   via `GroupKFold` groupé par région : aucune observation ne sert à la fois à entraîner et
   à calibrer.
2. Le score est **normalisé par la taille du centre** :
   `score = |observé − prédit| / valeur de référence`.
3. Le quantile applique la **correction de petit échantillon** de Vovk :
   ordre `ceil((n+1)·niveau) / n`.
4. L'année de test (2023) ne sert **qu'à mesurer** la couverture, jamais à la régler.

## Justification

- La prédiction conforme offre une **garantie de couverture en échantillon fini**, sous
  seule hypothèse d'échangeabilité — pas de normalité, pas d'asymptotique.
- La normalisation par la taille du centre produit des intervalles **proportionnés** :
  étroits sur un petit centre, larges sur Casablanca. Un score absolu donnerait la même
  largeur partout, ce qui n'a aucun sens ici.
- Le coût est nul : les plis `GroupKFold` existaient déjà pour le choix de `α` et `λ`.

## Résultats après migration

| Niveau annoncé | Couverture mesurée (2023) |
|---|---|
| 80 % | **87,6 %** (sur-couverture) |
| 95 % | **95,1 %** |

- Le 95 % est **exactement** au niveau annoncé.
- Le 80 % sur-couvre : les erreurs relatives de 2022 étaient plus dispersées que celles de
  2023. La conséquence est assumée — mieux vaut des intervalles trop prudents que des
  intervalles qui mentent.
- Anomalies détectées : **11 sur 225 (4,9 %)**, contre 5 % attendus théoriquement.

## Conséquences

- `reports/calibration.json` stocke une **demi-largeur relative** (`half_width_ratio`) et
  non plus des bornes multiplicatives : l'intervalle est `prédiction ± q × valeur de
  référence`.
- L'API et l'interface appliquent cette formule ; la cohérence entre les deux est
  centralisée dans `narsa.calibration`.
- La couverture affichée dans l'interface est désormais une mesure **hors échantillon**,
  ce qui est la seule qui vaille.
