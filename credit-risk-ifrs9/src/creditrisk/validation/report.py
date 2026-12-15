"""Génération automatique du rapport de validation (Markdown) à partir des métriques calculées."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.4f}") -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_validation_report(path: str | Path, m: dict, source: str) -> str:
    """Écrit docs/validation_report.md. `m` est le dictionnaire de métriques du pipeline."""
    label = (
        "**DONNÉES SYNTHÉTIQUES DE DÉMONSTRATION : les chiffres ne reflètent pas Lending Club.**"
        if source == "synthetic"
        else "Données : Lending Club 2007-2018Q4 (Kaggle)."
    )
    perf = pd.DataFrame(
        [
            {
                "modèle": name,
                "échantillon": split,
                **{
                    k: v
                    for k, v in vals.items()
                    if k in ("n", "gini", "ks", "auc", "brier", "mean_pd", "observed_dr")
                },
            }
            for name, splits in m["pd_performance"].items()
            for split, vals in splits.items()
        ]
    )
    stage = pd.DataFrame(m["ecl_by_stage"]).assign(
        stage=lambda d: d["stage"].map({1: "Stage 1", 2: "Stage 2", 3: "Stage 3"}),
        n=lambda d: d["n"].map("{:,.0f}".format),
        ead=lambda d: d["ead"].map("{:,.0f}".format),
        ecl=lambda d: d["ecl"].map("{:,.0f}".format),
        coverage=lambda d: d["coverage"].map("{:.2%}".format),
    )
    stress = pd.DataFrame(m["stress"]["scenarios"])[
        ["scenario", "weight", "unemployment_delta", "lgd_addon", "ecl", "coverage"]
    ].assign(
        weight=lambda d: d["weight"].map("{:.0%}".format),
        unemployment_delta=lambda d: d["unemployment_delta"].map("{:.1f}".format),
        lgd_addon=lambda d: d["lgd_addon"].map("{:.2f}".format),
        ecl=lambda d: d["ecl"].map("{:,.0f}".format),
        coverage=lambda d: d["coverage"].map("{:.2%}".format),
    )
    drift = pd.DataFrame(m["feature_psi_top"])
    lgd = m["lgd"]
    text = f"""# Rapport de validation des modèles

Généré automatiquement le {datetime.now():%Y-%m-%d %H:%M} par `python -m creditrisk.pipeline`.
{label}

## 1. Périmètre et données

- Entraînement : millésimes {m["data"]["train_vintages"]} ; validation out-of-time : {m["data"]["oot_vintages"]}
  (prêts {m["data"]["term_months"]} mois, issue observée).
- Portefeuille ECL : {m["data"]["live_loans"]:,} prêts vivants au {m["data"]["reporting_date"]}.
- Variables interdites dans les features (résultats, grade, taux) vérifiées par test automatique.

## 2. Discrimination et calibration de la PD

{md_table(perf)}

Lecture : le Gini mesure le pouvoir de classement, le KS l'écart de distribution bons/mauvais,
le Brier la qualité probabiliste. `mean_pd` vs `observed_dr` mesure la calibration globale.

PSI du score (population d'entraînement vs OOT) : **{m["psi"]["score_oot"]:.3f}** ;
vs portefeuille vivant : **{m["psi"]["score_live"]:.3f}**
(< 0,10 stable ; 0,10-0,25 à surveiller ; > 0,25 alerte).

## 3. LGD

- LGD réalisée moyenne (entraînement) : {lgd["mean_realized_train"]:.3f}
- OOT : MAE modèle = {lgd["oot_mae_model"]:.4f} ; MAE constante = {lgd["oot_mae_constant"]:.4f}
  (n défauts = {lgd["n_defaults_oot"]})

## 4. Provisions IFRS 9 au {m["data"]["reporting_date"]}

{md_table(stage)}

ECL totale (scénario central) : **{m["ecl_total"]:,.0f}** ; taux de couverture global : **{m["coverage_total"]:.2%}**.

## 5. Stress test (paramètres illustratifs)

{md_table(stress)}

ECL pondérée par les probabilités de scénarios : **{m["stress"]["weighted_ecl"]:,.0f}**.

## 6. Dérive des variables (PSI, population vivante vs entraînement)

{md_table(drift)}

## 7. Limites connues

- Pas d'historique mensuel de retards : staging approximé (voir `ecl/staging.py`).
- Structure par terme à aléa constant ; pas de courbe de survie calibrée.
- Modèle through-the-cycle sur données d'octroi ; le caractère forward-looking IFRS 9 est approché par le stress.
- Paramètres de stress illustratifs, non estimés sur des séries macroéconomiques.
- Pas de contrainte de monotonie sur les bins de la scorecard.
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return text
