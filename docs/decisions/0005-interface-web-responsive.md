# ADR 0005 — Interface web servie par FastAPI (plutôt que Streamlit/Dash)

- **Statut :** accepté
- **Date :** Jour 7 (Review Gate 1, ajout de périmètre)

## Contexte

L'interface web responsive n'était pas dans le plan initial. Elle est ajoutée à la demande
du commanditaire : le rendu final doit comporter une interface agréable, lisible sur
téléphone comme sur ordinateur. Kubernetes ayant été retiré (ADR 0004), une partie du
temps libéré permet de financer cette brique.

Trois options ont été évaluées : Streamlit, Dash (composants Bootstrap), et une
single-page app servie par l'API FastAPI existante.

## Décision

Construire une **SPA mobile-first en HTML/CSS/JS natif**, servie par l'application FastAPI
déjà en place.

## Justification

1. **Un seul artefact déployable.** L'API et l'interface vivent dans la même image Docker :
   pas de service supplémentaire, pas de CORS, pas de port additionnel.
2. **Maîtrise réelle du responsive.** Grille CSS et points de rupture choisis à la main
   (mobile-first, puis tablette, puis bureau). Streamlit est notoirement difficile à rendre
   réellement utilisable sur mobile, ce qui affaiblirait la promesse « interface responsive ».
3. **Aucune dépendance nouvelle côté Python.** La chaîne `pandas`/`mlflow` reste la seule
   dépendance lourde ; l'interface ne tire ni Node, ni framework front.
4. **Honnêteté du parcours de service.** L'interface consomme les mêmes endpoints que
   n'importe quel client : elle prouve que le modèle est bien servi par l'API et chargé
   depuis le registre MLflow, et non codé en dur.

## Conséquences

- Le JavaScript est écrit à la main (pas de bundler) : ~300 lignes, sans étape de build.
- Les graphiques utilisent SVG généré côté client : pas de librairie de charting.
- Coût estimé : environ une journée (Jour 11).
- Aucune page n'est rendue côté serveur : le premier chargement dépend de l'API.
