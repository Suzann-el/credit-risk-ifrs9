"""Monitoring de dérive : PSI par variable entre population de référence et population courante."""

from __future__ import annotations

import pandas as pd

from creditrisk.validation.metrics import psi, psi_categorical, psi_status


def feature_psi(
    reference: pd.DataFrame, current: pd.DataFrame, num_features: list[str], cat_features: list[str]
) -> pd.DataFrame:
    rows = []
    for f in num_features:
        rows.append({"feature": f, "psi": psi(reference[f], current[f])})
    for f in cat_features:
        rows.append({"feature": f, "psi": psi_categorical(reference[f], current[f])})
    out = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    out["status"] = out["psi"].map(psi_status)
    return out
