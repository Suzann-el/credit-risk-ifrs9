"""Moteur ECL IFRS 9 : ECL = somme actualisée des PD marginales x LGD x EAD.

- Stage 1 : ECL à 12 mois ; Stage 2 : ECL sur la durée de vie résiduelle ; Stage 3 : LGD x EAD (PD = 1).
- Structure par terme : la PD du modèle est une PD cumulée sur la durée du prêt ; on suppose un aléa
  constant h = 1 - (1 - PD)^(1/terme) (simplification, une courbe de survie calibrée est préférable).
- Actualisation au taux d'intérêt effectif (EIR = taux du prêt), conformément à IFRS 9.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.models.ead import ead_path

REQUIRED = ["pd_lifetime", "term_months", "remaining_term", "ead", "eir", "lgd", "stage"]


def compute_ecl(
    df: pd.DataFrame, horizon: int = 60, min_pd: float = 1e-4, max_pd: float = 0.99
) -> pd.DataFrame:
    """Calcule pd12, ecl12, ecl_life et ecl (selon le stage) pour chaque prêt."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes manquantes pour l'ECL : {missing}")

    pd_cum = np.clip(df["pd_lifetime"].to_numpy(dtype=float), min_pd, max_pd)
    term = df["term_months"].to_numpy(dtype=float)
    rem = np.maximum(df["remaining_term"].to_numpy(dtype=int), 1)
    ead0 = df["ead"].to_numpy(dtype=float)
    eir = df["eir"].to_numpy(dtype=float)
    lgd = df["lgd"].to_numpy(dtype=float)
    stage = df["stage"].to_numpy(dtype=int)

    h = 1.0 - (1.0 - pd_cum) ** (1.0 / term)
    t = np.arange(1, horizon + 1)[None, :]
    marginal = ((1.0 - h)[:, None] ** (t - 1)) * h[:, None]
    ead_t = ead_path(ead0, eir, rem, horizon)
    discount = (1.0 + eir / 1200.0)[:, None] ** (-t)
    ecl_t = marginal * lgd[:, None] * ead_t * discount

    in_life = t <= rem[:, None]
    in_12m = t <= np.minimum(12, rem)[:, None]
    ecl12 = (ecl_t * in_12m).sum(axis=1)
    ecl_life = (ecl_t * in_life).sum(axis=1)
    ecl_s3 = lgd * ead0
    ecl = np.select([stage == 1, stage == 2], [ecl12, ecl_life], default=ecl_s3)

    out = df.copy()
    out["pd12"] = 1.0 - (1.0 - h) ** np.minimum(12, rem)
    out["pd_remaining"] = 1.0 - (1.0 - h) ** rem
    out["ecl12"] = ecl12
    out["ecl_life"] = ecl_life
    out["ecl"] = ecl
    return out


def summarize_by_stage(df: pd.DataFrame, weight: str | None = None) -> pd.DataFrame:
    """Agrégat par stage : nombre de prêts, EAD, ECL, taux de couverture (ECL / EAD)."""
    w = df[weight].to_numpy(dtype=float) if weight else np.ones(len(df))
    tmp = pd.DataFrame(
        {
            "stage": df["stage"].to_numpy(),
            "n": w,
            "ead": df["ead"].to_numpy() * w,
            "ecl": df["ecl"].to_numpy() * w,
        }
    )
    g = tmp.groupby("stage").sum().reindex([1, 2, 3]).fillna(0.0).reset_index()
    g["coverage"] = np.where(g["ead"] > 0, g["ecl"] / g["ead"], 0.0)
    return g
