"""Stress test : scénarios macro appliqués aux PD (choc de logit) et à la LGD (add-on).

Les paramètres du scénario sont ILLUSTRATIFS : aucun lien économétrique n'est estimé entre le
chômage et le défaut. Le but est de montrer la mécanique (migration de stages, ECL pondérée par
scénarios), pas de prévoir le cycle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.ecl.engine import compute_ecl, summarize_by_stage
from creditrisk.ecl.staging import assign_stage


def shock_pd(pd_base, beta: float, unemployment_delta: float) -> np.ndarray:
    p = np.clip(np.asarray(pd_base, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)) + beta * unemployment_delta
    return 1.0 / (1.0 + np.exp(-logit))


def run_scenario(
    portfolio: pd.DataFrame,
    ecl_cfg: dict,
    beta: float,
    unemployment_delta: float = 0.0,
    lgd_addon: float = 0.0,
    sicr_relative_pd: float | None = None,
) -> pd.DataFrame:
    """Recalcule stage et ECL du portefeuille sous un scénario. Retourne le portefeuille enrichi."""
    p = portfolio.copy()
    pd_orig = p["pd_lifetime"].to_numpy(dtype=float)
    pd_now = shock_pd(pd_orig, beta, unemployment_delta)
    p["pd_lifetime"] = np.clip(pd_now, ecl_cfg["min_pd"], ecl_cfg["max_pd"])
    p["lgd"] = np.clip(p["lgd"].to_numpy(dtype=float) + lgd_addon, 0.0, 1.0)
    p["stage"] = assign_stage(
        p["loan_status"],
        ecl_cfg["stage2_statuses"],
        ecl_cfg["stage3_statuses"],
        pd_orig=pd_orig,
        pd_now=pd_now,
        rel_threshold=sicr_relative_pd
        if sicr_relative_pd is not None
        else ecl_cfg["sicr_relative_pd"],
    )
    return compute_ecl(p, ecl_cfg["horizon_months"], ecl_cfg["min_pd"], ecl_cfg["max_pd"])


def run_all_scenarios(
    portfolio: pd.DataFrame, cfg: dict, weight: str | None = None
) -> pd.DataFrame:
    """Tableau récapitulatif par scénario + ligne d'ECL pondérée par les probabilités de scénario."""
    beta = cfg["stress"]["beta_per_unemployment_pt"]
    rows = []
    for name, sc in cfg["stress"]["scenarios"].items():
        res = run_scenario(portfolio, cfg["ecl"], beta, sc["unemployment_delta"], sc["lgd_addon"])
        by_stage = summarize_by_stage(res, weight)
        ead = by_stage["ead"].sum()
        row = {
            "scenario": name,
            "weight": sc["weight"],
            "unemployment_delta": sc["unemployment_delta"],
            "lgd_addon": sc["lgd_addon"],
            "ead": ead,
            "ecl": by_stage["ecl"].sum(),
        }
        row["coverage"] = row["ecl"] / ead if ead else 0.0
        for s in (1, 2, 3):
            row[f"ead_stage{s}"] = float(by_stage.loc[by_stage["stage"] == s, "ead"].iloc[0])
            row[f"ecl_stage{s}"] = float(by_stage.loc[by_stage["stage"] == s, "ecl"].iloc[0])
        rows.append(row)
    out = pd.DataFrame(rows)
    weighted = (out["ecl"] * out["weight"]).sum() / out["weight"].sum()
    out.attrs["weighted_ecl"] = float(weighted)
    return out
