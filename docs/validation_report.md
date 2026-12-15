# Rapport de validation des modèles

Généré automatiquement le 2026-12-15 18:41 par `python -m creditrisk.pipeline`.
**DONNÉES SYNTHÉTIQUES DE DÉMONSTRATION : les chiffres ne reflètent pas Lending Club.**

## 1. Périmètre et données

- Entraînement : millésimes [2012, 2014] ; validation out-of-time : [2015, 2015]
  (prêts 36 mois, issue observée).
- Portefeuille ECL : 15,620 prêts vivants au 2018-12-31.
- Variables interdites dans les features (résultats, grade, taux) vérifiées par test automatique.

## 2. Discrimination et calibration de la PD

| modèle | échantillon | auc | gini | ks | brier | mean_pd | observed_dr | n |
|---|---|---|---|---|---|---|---|---|
| scorecard | train (in-time) | 0.6466 | 0.2932 | 0.2158 | 0.1272 | 0.1570 | 0.1570 | 13529 |
| scorecard | oot (hors période) | 0.6235 | 0.2470 | 0.1830 | 0.1385 | 0.1578 | 0.1712 | 11203 |
| gbm | train (in-time) | 0.7554 | 0.5108 | 0.3730 | 0.1202 | 0.1560 | 0.1570 | 13529 |
| gbm | oot (hors période) | 0.6279 | 0.2558 | 0.1903 | 0.1382 | 0.1564 | 0.1712 | 11203 |

Lecture : le Gini mesure le pouvoir de classement, le KS l'écart de distribution bons/mauvais,
le Brier la qualité probabiliste. `mean_pd` vs `observed_dr` mesure la calibration globale.

PSI du score (population d'entraînement vs OOT) : **0.003** ;
vs portefeuille vivant : **0.003**
(< 0,10 stable ; 0,10-0,25 à surveiller ; > 0,25 alerte).

## 3. LGD

- LGD réalisée moyenne (entraînement) : 0.896
- OOT : MAE modèle = 0.0687 ; MAE constante = 0.0677
  (n défauts = 1918)

## 4. Provisions IFRS 9 au 2018-12-31

| stage | n | ead | ecl | coverage |
|---|---|---|---|---|
| Stage 1 | 14,781 | 132,208,868 | 4,374,807 | 3.31% |
| Stage 2 | 501 | 5,498,632 | 306,108 | 5.57% |
| Stage 3 | 338 | 4,356,542 | 3,913,565 | 89.83% |

ECL totale (scénario central) : **8,594,480** ; taux de couverture global : **6.05%**.

## 5. Stress test (paramètres illustratifs)

| scenario | weight | unemployment_delta | lgd_addon | ecl | coverage |
|---|---|---|---|---|---|
| baseline | 50% | 0.0 | 0.00 | 8,594,480 | 6.05% |
| adverse | 30% | 2.0 | 0.05 | 10,524,207 | 7.41% |
| severe | 20% | 5.0 | 0.10 | 13,967,333 | 9.83% |

ECL pondérée par les probabilités de scénarios : **10,247,969**.

## 6. Dérive des variables (PSI, population vivante vs entraînement)

| feature | psi | status |
|---|---|---|
| fico_mid | 0.0019 | stable |
| total_acc | 0.0017 | stable |
| revol_util | 0.0017 | stable |
| annual_inc | 0.0016 | stable |
| loan_to_income | 0.0015 | stable |
| credit_history_years | 0.0014 | stable |
| dti | 0.0013 | stable |
| loan_amnt | 0.0011 | stable |

## 7. Limites connues

- Pas d'historique mensuel de retards : staging approximé (voir `ecl/staging.py`).
- Structure par terme à aléa constant ; pas de courbe de survie calibrée.
- Modèle through-the-cycle sur données d'octroi ; le caractère forward-looking IFRS 9 est approché par le stress.
- Paramètres de stress illustratifs, non estimés sur des séries macroéconomiques.
- Pas de contrainte de monotonie sur les bins de la scorecard.
