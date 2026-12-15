# 🏦 credit-risk-ifrs9

**Moteur de risque de crédit réglementaire, de bout en bout** : modèles de **PD / LGD / EAD**, **provisions IFRS 9** (stages 1-2-3), **stress test** par scénarios, **validation** indépendante, **monitoring** de dérive, **API** de scoring et **dashboard interactif**.

Données : [Lending Club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (prêts accordés 2007-2018). Le projet reproduit la chaîne d'une direction des risques d'une banque de détail : de la définition du défaut jusqu'au comité des risques.

## Pourquoi ce projet

Un modèle de crédit en banque n'est pas qu'un AUC. Il doit être **explicable** (scorecard), **calibré**, **validé hors période**, **stable dans le temps**, et se traduire en **provisions comptables**. Ce dépôt montre cette chaîne complète plutôt qu'un simple classifieur.

## Résultats

<!-- RESULTS:START -->
⚠️ Données synthétiques de démonstration (pas Lending Club). Généré le 2026-12-15.

| Modèle PD | Gini OOT | KS OOT | Brier OOT |
|---|---|---|---|
| Scorecard (WoE + logistique) | 0.247 | 0.183 | 0.1385 |
| LightGBM (challenger) | 0.256 | 0.190 | 0.1382 |

ECL totale **8,594,480** pour une EAD de **142,064,042** (couverture **6.05%**) ; ECL pondérée par scénarios : **10,247,969**.

| stage | n | ead | ecl | coverage |
|---|---|---|---|---|
| Stage 1 | 14781 | 132,208,868 | 4,374,807 | 3.31% |
| Stage 2 | 501 | 5,498,632 | 306,108 | 5.57% |
| Stage 3 | 338 | 4,356,542 | 3,913,565 | 89.83% |
<!-- RESULTS:END -->

Rapport détaillé généré par le pipeline : [`docs/validation_report.md`](docs/validation_report.md).

## Ce que fait le pipeline

```
CSV Lending Club ──SQL/DuckDB──► jeu de données typé, défaut défini, millésimes
        │
        ├─► PD   : scorecard (binning → WoE → régression logistique → points)  + challenger LightGBM
        ├─► LGD  : 1 − taux de recouvrement (LightGBM)
        ├─► EAD  : échéancier d'amortissement
        │
        ├─► Staging IFRS 9 (1 / 2 / 3)  ─►  ECL = Σ PD marginale × LGD × EAD × facteur d'actualisation
        ├─► Stress test : scénarios de chômage (choc de logit de la PD) + add-on de LGD + migration de stages
        ├─► Validation : Gini, KS, Brier, calibration, backtest par millésime, PSI
        └─► Artefacts ─► dashboard Streamlit · API FastAPI · rapport de validation
```

Choix méthodologiques clés (détails dans [`docs/methodology.md`](docs/methodology.md)) :

- **Validation out-of-time** : entraînement sur les millésimes 2012-2014, validation sur 2015 (jamais de split aléatoire).
- **Anti-fuite de données testé automatiquement** : résultats (`recoveries`, `out_prncp`…) et évaluation du prêteur (`grade`, `int_rate`) exclus des features.
- **Scorecard + challenger** : la scorecard reste le modèle de référence pour l'ECL (lisible, auditable) ; LightGBM sert de benchmark.
- **ECL actualisée au taux d'intérêt effectif**, stage 2 = durée de vie résiduelle, stage 3 = LGD × EAD.

## Démarrage rapide

```bash
git clone https://github.com/Suzann-el/credit-risk-ifrs9.git && cd credit-risk-ifrs9
python -m venv .venv && source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[api,dashboard,dev]"

# 1. Démo immédiate (données synthétiques, aucun téléchargement)
python -m creditrisk.pipeline --synthetic

# 2. Vraies données : placer accepted_2007_to_2018Q4.csv dans data/raw/ (voir data/raw/README.md)
python -m creditrisk.pipeline --raw data/raw/accepted_2007_to_2018Q4.csv

# 3. Dashboard interactif
streamlit run app/dashboard.py

# 4. API de scoring  →  http://localhost:8000/docs
uvicorn creditrisk.api.main:app --reload

# 5. Tests et lint
pytest && ruff check src tests app
```

Avec Docker : `docker compose up --build` (API sur :8000, dashboard sur :8501).
Les commandes sont aussi disponibles via `make demo`, `make pipeline`, `make dashboard`, `make test`.

## Dashboard interactif

| Onglet | Contenu |
|---|---|
| Vue d'ensemble | EAD, ECL, taux de couverture, répartition par stage et par bande de score |
| **Stress test interactif** | curseurs (chômage, LGD, seuil SICR) : ECL et migration de stages **recalculées en direct** |
| Performance de la PD | Gini / KS / Brier, courbe de calibration, backtest par millésime |
| Grille de score | Information Value, points par modalité |
| Monitoring | PSI du score et des variables |
| Simulateur de prêt | PD, score, bande de risque et ECL 12 mois pour un dossier saisi |

**Déploiement gratuit** sur [Streamlit Community Cloud](https://share.streamlit.io) : dépôt `credit-risk-ifrs9`, branche `main`, fichier principal `app/dashboard.py`. Le dashboard lit uniquement `artifacts/` et `models/`, versionnés dans le dépôt (agrégats et échantillon pondéré, pas de données brutes).

## Structure du dépôt

```
configs/config.yaml      paramètres (millésimes, définition du défaut, stress, ECL)
sql/                     01_staging · 02_default_flag · 03_features (DuckDB)
src/creditrisk/
  data/                  construction du jeu de données, générateur synthétique
  features/              variables, garde-fous anti-fuite
  models/                pd_scorecard · pd_gbm · lgd · ead
  ecl/                   staging · engine (ECL) · stress
  validation/            métriques, rapport automatique
  monitoring/            PSI par variable
  api/                   FastAPI (/score, /ecl)
  pipeline.py            orchestration de bout en bout
app/dashboard.py         dashboard Streamlit
tests/                   anti-fuite, EAD, ECL, stress, validation, pipeline, API
docs/                    methodology.md · model_card.md · validation_report.md (auto)
```

## Limites assumées

- **Staging approximé** : Lending Club n'a pas d'historique mensuel de retards ; le stage 2 repose sur le statut de retard et, en stress, sur la hausse relative de PD.
- **Structure par terme à aléa constant** (pas de courbe de survie calibrée).
- **Modèle through-the-cycle** ; le côté *forward-looking* d'IFRS 9 est approché par le stress.
- **Paramètres de stress illustratifs**, non estimés sur des séries macroéconomiques.
- **Prêts 36 mois uniquement** (issues observables à la date du fichier).
- Pas de contrainte de monotonie des bins de la scorecard.

Détail et pistes d'amélioration dans [`docs/model_card.md`](docs/model_card.md).

## Stack

Python · DuckDB/SQL · pandas · scikit-learn · LightGBM · FastAPI · Streamlit · Plotly · Docker · pytest · ruff · GitHub Actions · MLflow (optionnel : `--mlflow`).

## Auteure

Saoussan EL HAOUZI, Data Scientist · [GitHub](https://github.com/Suzann-el)
