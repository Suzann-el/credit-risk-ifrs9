"""Préparation des variables explicatives."""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.features.leakage import assert_no_leakage

NUM_FEATURES = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "fico_mid",
    "credit_history_years",
    "emp_length_years",
    "loan_to_income",
]
# addr_state volontairement exclue (proxy géographique, risque de discrimination indirecte)
CAT_FEATURES = ["home_ownership", "verification_status", "purpose"]
FEATURES = NUM_FEATURES + CAT_FEATURES

assert_no_leakage(FEATURES)


def ensure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Retourne X (colonnes FEATURES) : calcule les dérivées manquantes, borne les aberrations."""
    out = df.copy()
    if "loan_to_income" not in out.columns:
        inc = out["annual_inc"].where(out["annual_inc"] > 0)
        out["loan_to_income"] = out["loan_amnt"] / inc
    for col in FEATURES:
        if col not in out.columns:
            out[col] = np.nan
    for col in NUM_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    out["dti"] = out["dti"].where(out["dti"].between(0, 60))
    out["revol_util"] = out["revol_util"].where(out["revol_util"].between(0, 150))
    for col in CAT_FEATURES:
        out[col] = out[col].astype("object")
    return out[FEATURES].reset_index(drop=True)


class CategoryEncoder:
    """Mémorise les modalités vues à l'entraînement pour un typage `category` stable."""

    def __init__(self, cat_features: list[str]):
        self.cat_features = cat_features
        self.levels_: dict[str, list[str]] = {}

    def fit(self, X: pd.DataFrame) -> CategoryEncoder:
        for c in self.cat_features:
            self.levels_[c] = sorted(set(X[c].fillna("MISSING").astype(str)))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in self.cat_features:
            vals = out[c].fillna("MISSING").astype(str)
            vals = vals.where(vals.isin(self.levels_[c]))  # modalité jamais vue -> valeur manquante
            out[c] = pd.Categorical(vals, categories=self.levels_[c])
        return out
