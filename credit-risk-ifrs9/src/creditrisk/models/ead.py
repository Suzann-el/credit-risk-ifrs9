"""EAD : exposition au défaut, à partir de l'échéancier d'amortissement (prêt à mensualités constantes)."""

from __future__ import annotations

import numpy as np


def monthly_payment(principal, annual_rate_pct, n_months):
    """Mensualité d'un prêt amortissable (taux annuel en %)."""
    p = np.asarray(principal, dtype=float)
    r = np.asarray(annual_rate_pct, dtype=float) / 1200.0
    n = np.asarray(n_months, dtype=float)
    safe_r = np.where(r > 1e-12, r, 1.0)
    pmt = p * safe_r / (1.0 - (1.0 + safe_r) ** (-n))
    return np.where(r > 1e-12, pmt, p / n)


def balance_after(principal, annual_rate_pct, n_months, k):
    """Capital restant dû après k mensualités."""
    p = np.asarray(principal, dtype=float)
    r = np.asarray(annual_rate_pct, dtype=float) / 1200.0
    n = np.asarray(n_months, dtype=float)
    k = np.asarray(k, dtype=float)
    pmt = monthly_payment(p, annual_rate_pct, n)
    safe_r = np.where(r > 1e-12, r, 1.0)
    bal = p * (1.0 + safe_r) ** k - pmt * ((1.0 + safe_r) ** k - 1.0) / safe_r
    bal = np.where(r > 1e-12, bal, p * (1.0 - k / n))
    return np.clip(bal, 0.0, None)


def ead_path(balance, annual_rate_pct, remaining_months, horizon: int) -> np.ndarray:
    """Matrice (N, horizon) : capital restant dû au début de chaque mois t = 1..horizon.

    Le prêt est supposé s'amortir sur `remaining_months` à partir du solde courant.
    Au-delà de l'échéance, l'exposition est nulle.
    """
    b = np.asarray(balance, dtype=float)[:, None]
    rate = np.asarray(annual_rate_pct, dtype=float)[:, None]
    rem = np.asarray(remaining_months, dtype=float)[:, None]
    k = np.arange(0, horizon, dtype=float)[None, :]  # paiements déjà effectués au début du mois t
    path = balance_after(b, rate, rem, k)
    return np.where(k < rem, path, 0.0)
