# Méthodologie

## 1. Périmètre et définition du défaut

- Source : Lending Club, prêts accordés (`accepted_2007_to_2018Q4`), lus en DuckDB (`sql/`).
- **Défaut** : statut `Charged Off` ou `Default` = 1 ; `Fully Paid` = 0 ; prêts en cours exclus de l'entraînement.
- **Périmètre de modélisation** : prêts à 36 mois, dont l'issue est observée à la date du fichier.
- **Découpage temporel** : entraînement = millésimes 2012-2014 ; validation out-of-time = 2015.
  Un découpage aléatoire surestimerait la performance (mélange de conditions économiques et de politiques d'octroi).

## 2. Anti-fuite de données

Trois familles de variables sont interdites dans les features (`features/leakage.py`, testé) :

1. **Résultats postérieurs à l'octroi** : `recoveries`, `total_rec_prncp`, `out_prncp`, `last_pymnt_date`, `loan_status`.
2. **Évaluation du prêteur** : `grade`, `sub_grade`, `int_rate`, `installment` (elles encodent le modèle interne de Lending Club).
3. **Technique** : identifiants, dates, millésime.

`addr_state` est volontairement exclue (proxy géographique, risque de discrimination indirecte).

## 3. PD : scorecard

1. **Binning** : quantiles (8 par défaut) pour les numériques ; modalités rares (< 1 %) regroupées en `OTHER` ; valeurs manquantes en bin dédié.
2. **WoE** = ln( part des bons / part des mauvais ), lissé de 0,5 ; **IV** = Σ (part bons − part mauvais) × WoE.
3. Sélection : IV ≥ 0,02.
4. **Régression logistique** sur les WoE.
5. **Points** : score = offset − factor × logit(PD), avec factor = PDO / ln 2 et offset = score_base − factor × ln(odds_base).
   Défaut : 600 points pour des odds de 50:1, +50 points = odds ×2.
6. **Bandes de risque** 1 à 5 : seuils fixés sur les quantiles du score d'entraînement (10 / 30 / 60 / 90 %).

**Challenger** : LightGBM (early stopping sur un holdout interne ; la validation out-of-time reste intacte).

## 4. LGD et EAD

- **LGD réalisée** = 1 − recoveries / (funded_amnt − total_rec_prncp), bornée à [0, 1] ; modèle LightGBM de régression, repli sur la moyenne si < 150 défauts.
- **EAD** : échéancier d'amortissement à mensualités constantes. Pour un prêt vivant, l'EAD est le capital restant dû (`out_prncp`) amorti sur la durée résiduelle.

## 5. ECL IFRS 9

Pour chaque prêt : ECL = Σₜ S(t−1) · h · LGD · EAD(t) · DF(t)

- **Aléa constant** : h = 1 − (1 − PD)^(1/terme), où PD est la PD cumulée sur la durée du prêt.
- **DF(t)** = (1 + EIR/12)^(−t), EIR = taux du prêt.
- **Stage 1** : horizon min(12, durée résiduelle) ; **stage 2** : durée résiduelle ; **stage 3** : LGD × EAD.
- **Staging** (`ecl/staging.py`) : stage 3 = `Default` / `Charged Off` ; stage 2 = retard/grâce ou hausse relative de PD ≥ seuil (2× par défaut) ; stage 1 sinon.

## 6. Stress test

- Choc sur le logit de la PD : logit(PD_s) = logit(PD) + β × Δchômage ; add-on de LGD en points.
- Le staging est **recalculé** sous stress : la hausse relative de PD fait migrer des prêts vers le stage 2.
- ECL pondérée = Σ poids_scénario × ECL_scénario.
- **Les paramètres (β, Δchômage, add-on) sont illustratifs** et pas estimés sur des séries macro ; ils montrent la mécanique.

## 7. Validation et monitoring

- **Discrimination** : Gini = 2·AUC − 1, KS.
- **Calibration** : PD moyenne vs taux de défaut observé par décile ; Brier.
- **Backtest par millésime**.
- **PSI** = Σ (a − e) · ln(a / e) : < 0,10 stable ; 0,10-0,25 à surveiller ; > 0,25 alerte.
- Le rapport `docs/validation_report.md` est régénéré à chaque exécution du pipeline.
