# Analyse de cohortes d'une application mobile — Cookie Cats

Ce projet analyse la rétention des joueurs du jeu mobile Cookie Cats et mesure l'effet d'une porte de progression placée au niveau 30 (`gate_30`) ou 40 (`gate_40`). Il réunit un test A/B, des matrices de cohortes, une analyse de survie, une segmentation K-means et un rapport Marimo. La chaîne repose sur Polars, DuckDB, scipy, lifelines, scikit-learn, Plotly et Marimo, et s'exécute sur Google Colab.

**Décision :** garder la porte au niveau 30. La placer au niveau 40 est associé à une baisse de 0,82 point de la rétention à J+7.

## Résultats

Source : [Mobile Games A/B Testing - Cookie Cats](https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats), 90 189 utilisateurs. À J+1, 55,5 % des joueurs sont absents ; à J+7, 18,6 % sont présents.

### Test A/B (données observées)

| Rétention | `gate_30` (n = 44 700) | `gate_40` (n = 45 489) | Écart (IC 95 % bootstrap) | p (Holm) | h de Cohen |
| --- | --- | --- | --- | --- | --- |
| **J+7** (principale) | 19,02 % | 18,20 % | -0,82 pt [-1,33 ; -0,31] | 0,003 | -0,021 |
| J+1 | 44,82 % | 44,23 % | -0,59 pt [-1,24 ; +0,06] | 0,074 | -0,012 |

- **Impact :** environ 82 joueurs présents à J+7 en moins pour 10 000 installations avec `gate_40`.
- **Taille d'effet :** très petite. La position de la porte n'est pas le principal levier de rétention.
- **Déséquilibre d'assignation (SRM) :** p = 0,0086. Si les 789 utilisateurs d'écart sont ajoutés à `gate_30` comme perdus, l'écart J+7 tombe à -0,49 pt (p = 0,057).

### Parties jouées sur 14 jours

| Traitement des outliers | Écart de moyenne `gate_40 - gate_30` | IC 95 % |
| --- | --- | --- |
| Brut | -1,16 | [-4,09 ; 1,01] |
| Sans le compte maximal (49 854 parties) | -0,04 | [-1,44 ; 1,28] |
| Plafonné au p99,9 (1 074 parties) | -0,10 | [-1,37 ; 1,14] |

Mann-Whitney : p = 0,050, delta de Cliff = -0,0075. L'effet sur le volume de jeu est négligeable.

### Survie (en partie simulée)

Modèle de Cox : rapport de risque de churn de `gate_40` de 1,0185 [1,001 ; 1,036], p = 0,036. Les canaux ne sont pas significatifs et l'hypothèse de risques proportionnels n'est pas rejetée. L'activité hors J+1 et J+7 étant générée, ce résultat illustre la méthode et ne constitue pas une preuve supplémentaire.

### Personas (données observées)

K-means sur le nombre de parties (en logarithme), la présence à J+1 et à J+7.

| Persona | Joueurs | Part | Parties médianes | Présents à J+1 | Présents à J+7 | Piste à tester |
| --- | --- | --- | --- | --- | --- | --- |
| **Décrocheurs immédiats** | 25 355 | 28,1 % | 2 | 0,3 % | 0,6 % | Simplifier la première session |
| **Explorateurs sans retour** | 21 314 | 23,6 % | 15 | 0 % | 0 % | Donner une raison de revenir le lendemain |
| **Essai sans suite** | 26 889 | 29,8 % | 33 | 100 % | 0 % | Relancer entre J+2 et J+6 |
| **Fidèles engagés** | 16 631 | 18,4 % | 109 | 79,3 % | 100 % | Préserver leur expérience |

**Choix du nombre de groupes**

| k | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- |
| Silhouette | 0,535 | **0,647** | 0,587 | 0,611 | 0,581 |

La silhouette est la plus élevée pour k = 3. Nous retenons k = 4 pour une raison produit : il distingue, parmi les joueurs qui ne reviennent pas, ceux qui abandonnent presque aussitôt de ceux qui ont essayé le jeu.

## Recommandations

| Priorité | Action | Constat | Mesure de succès |
| --- | --- | --- | --- |
| 1 | Garder la porte au niveau 30 et auditer l'assignation | Test A/B, avec réserve SRM | Répartition conforme au prochain test |
| 2 | Tester un nouvel onboarding en A/B | 55,5 % d'absents à J+1, dont les décrocheurs immédiats | Rétention J+1 |
| 3 | Tester une relance entre J+2 et J+6 | 26 889 joueurs en « Essai sans suite » | Rétention J+7 |
| 4 | Journaliser les sessions, niveaux, canaux et achats réels | Cohortes aujourd'hui simulées | Matrices sur données réelles |

Les actions 2 et 3 sont des hypothèses à tester : les données montrent quand les joueurs manquent, pas pourquoi.

## Architecture

```mermaid
flowchart LR
    A[Cookie Cats CSV] --> B[Contrôles d'intégrité]
    B --> C[Test A/B]
    B --> D[Segmentation K-means]
    B --> E[Générateur d'événements]
    E --> F[Cohortes et survie]
    C --> G[Rapport Marimo]
    D --> G
    F --> G
```

## Structure du dépôt

```
cohort-analysis-mobile-application/
├── notebooks/                # notebooks Colab, un par sprint
├── reports/
│   └── retention_report.py   # rapport Marimo
├── src/
│   ├── event_generator.py    # chargement, contrôles, événements simulés
│   ├── ab_testing.py         # test z, bootstrap, outliers, SRM
│   └── cohorts.py            # cohortes, Kaplan-Meier, Cox, K-means
├── tests/
├── data/                     # non versionné
├── pyproject.toml
├── LICENSE
└── README.md
```

## Utilisation

### Sur Google Colab

Ajouter les secrets `GITHUB_TOKEN` (droit *Contents: Read and write*), `KAGGLE_USERNAME` et `KAGGLE_KEY`, puis exécuter les notebooks dans l'ordre des sprints.

### En local avec `uv`

```bash
git clone https://github.com/Andyjr29/cohort-analysis-mobile-application.git
cd cohort-analysis-mobile-application
uv sync --extra dev
export KAGGLE_USERNAME=<utilisateur> KAGGLE_KEY=<cle>
uv run kaggle datasets download -d mursideyarkin/mobile-games-ab-testing-cookie-cats -p data --unzip
uv run marimo run reports/retention_report.py
```

`marimo run` ouvre le rapport interactif. Pour une version HTML figée :

```bash
uv run marimo export html reports/retention_report.py -o data/retention_report.html
```

### Contrôle qualité

```bash
uv run ruff check src tests reports
uv run pytest -q
```

## Méthodologie

- **Contrôles d'entrée :** colonnes attendues, aucune valeur manquante, identifiants uniques, versions connues, nombre de parties positif ou nul.
- **Test A/B :** métrique principale J+7, secondaire J+1, test z de deux proportions, 20 000 tirages bootstrap, correction de Holm. Aucun utilisateur n'est exclu des taux de rétention.
- **Événements simulés :** J+1 et J+7 reprennent l'observé ; les autres jours suivent une loi de puissance. Les parties sont réparties sur les 14 premiers jours.
- **Churn :** au moins 7 jours sans activité avant la fin du suivi de 30 jours ; les autres utilisateurs sont censurés à J+24.
- **Cox :** version et canal seulement. Le nombre de parties est exclu, car il se cumule pendant le suivi.

## Limites

- Cookie Cats ne contient ni dates, ni canal d'acquisition, ni achats : ces variables sont simulées, le canal étant tiré au hasard.
- Les courbes de survie et les cohortes ne disent pas quand les joueurs partent réellement.
- Le SRM affaiblit la conclusion du test A/B tant que l'assignation n'est pas auditée.
- La segmentation décrit les joueurs mais ne prédit pas la rétention d'un nouvel arrivant, J+1 et J+7 étant des variables d'entrée.

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

MIT pour le code. Le jeu de données reste soumis aux conditions de réutilisation de Kaggle et de son auteur.
