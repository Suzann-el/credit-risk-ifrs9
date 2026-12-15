"""Métriques de validation d'un modèle de PD : discrimination, calibration, stabilité."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


def gini(y, p) -> float:
    return float(2 * roc_auc_score(y, p) - 1)


def ks_statistic(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def evaluate_pd(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {
        "auc": float(roc_auc_score(y, p)),
        "gini": gini(y, p),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "mean_pd": float(p.mean()),
        "observed_dr": float(y.mean()),
        "n": int(len(y)),
    }


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """PD moyenne prédite vs taux de défaut observé par décile de PD."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False) + 1
    g = d.groupby("bin").agg(n=("y", "size"), mean_pd=("p", "mean"), observed_dr=("y", "mean"))
    return g.reset_index()


def psi(expected, actual, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index (bornes de quantiles de la population de référence)."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected: pd.Series, actual: pd.Series, eps: float = 1e-4) -> float:
    e = expected.fillna("MISSING").astype(str).value_counts(normalize=True)
    a = actual.fillna("MISSING").astype(str).value_counts(normalize=True)
    idx = e.index.union(a.index)
    e = e.reindex(idx).fillna(0).clip(lower=eps)
    a = a.reindex(idx).fillna(0).clip(lower=eps)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(value: float) -> str:
    return "stable" if value < 0.10 else ("à surveiller" if value < 0.25 else "alerte")


def vintage_backtest(df: pd.DataFrame, pd_col: str, y_col: str = "default_flag") -> pd.DataFrame:
    """PD moyenne prédite vs taux de défaut observé par millésime."""
    g = df.groupby("vintage").agg(
        n=(y_col, "size"), mean_pd=(pd_col, "mean"), observed_dr=(y_col, "mean")
    )
    return g.reset_index()
