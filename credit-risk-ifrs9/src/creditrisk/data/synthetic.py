"""Générateur de données SYNTHÉTIQUES au format Lending Club (démo, tests, CI).

Permet de faire tourner tout le pipeline sans télécharger Kaggle. Les chiffres obtenus ne
représentent PAS Lending Club : la relation risque/variables est inventée.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from creditrisk.models.ead import balance_after, monthly_payment

PURPOSES = [
    "debt_consolidation",
    "credit_card",
    "home_improvement",
    "other",
    "major_purchase",
    "small_business",
]
STATUS_LATE = ["In Grace Period", "Late (16-30 days)", "Late (31-120 days)"]


def generate_raw(n: int = 60000, seed: int = 42, snapshot: str = "2018-12-31") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    snap = pd.Timestamp(snapshot)

    years = rng.choice(np.arange(2012, 2019), size=n, p=[0.04, 0.09, 0.17, 0.25, 0.2, 0.15, 0.10])
    months = rng.integers(1, 13, size=n)
    issue = pd.to_datetime({"year": years, "month": months, "day": 1})
    term = rng.choice([36, 60], size=n, p=[0.75, 0.25])

    annual_inc = np.round(np.exp(rng.normal(11.1, 0.5, n)), -2)
    loan_amnt = np.round(rng.uniform(1000, 35000, n) / 25) * 25
    dti = np.clip(rng.gamma(4.0, 4.5, n), 0, 55)
    fico_low = np.clip(np.round(rng.normal(693, 30, n) / 5) * 5, 660, 845)
    delinq = rng.poisson(0.3, n).astype(float)
    inq = rng.poisson(0.6, n).astype(float)
    open_acc = rng.poisson(11, n).astype(float)
    pub_rec = rng.poisson(0.2, n).astype(float)
    revol_bal = np.round(np.exp(rng.normal(9.3, 1.0, n)))
    revol_util = np.clip(rng.normal(50, 25, n), 0, 120)
    total_acc = open_acc + rng.poisson(14, n)
    mort_acc = rng.poisson(1.5, n).astype(float)
    bankr = rng.poisson(0.1, n).astype(float)
    hist_years = rng.uniform(4, 30, n)
    earliest = issue - pd.to_timedelta((hist_years * 365.25).astype(int), unit="D")
    emp_choices = np.array(
        ["< 1 year"] + [f"{i} years" for i in range(1, 10)] + ["10+ years"], dtype=object
    )
    emp_length = rng.choice(emp_choices, size=n)
    emp_length = np.where(rng.random(n) < 0.06, None, emp_length)
    home = rng.choice(["RENT", "MORTGAGE", "OWN"], size=n, p=[0.45, 0.4, 0.15])
    verif = rng.choice(["Not Verified", "Verified", "Source Verified"], size=n, p=[0.35, 0.35, 0.3])
    purpose = rng.choice(PURPOSES, size=n, p=[0.55, 0.2, 0.07, 0.08, 0.04, 0.06])
    revol_util_raw = np.where(rng.random(n) < 0.03, np.nan, revol_util)

    # risque latent (logit de la PD sur la durée du prêt) + dérive des millésimes récents
    logit = (
        -2.15
        + 0.022 * (dti - 18)
        - 0.014 * (fico_low - 693)
        + 0.16 * inq
        + 0.22 * delinq
        + 0.012 * (revol_util - 50)
        + 0.25 * (home == "RENT")
        + 0.18 * (verif == "Verified")
        + 0.55 * (purpose == "small_business")
        + 0.5 * (term == 60)
        - 0.000004 * (annual_inc - 65000)
        + 0.12 * np.clip(years - 2014, 0, None)
        + rng.normal(0, 0.35, n)
    )
    p_life = 1 / (1 + np.exp(-logit))

    # grade / taux : fonction du risque (observé par le prêteur) avec du bruit
    risk_rank = pd.Series(logit + rng.normal(0, 0.3, n)).rank(pct=True).to_numpy()
    grade_idx = np.minimum((risk_rank * 7).astype(int), 6)
    grade = np.array(list("ABCDEFG"))[grade_idx]
    int_rate = np.round(6.0 + grade_idx * 3.1 + rng.normal(0, 0.6, n), 2)

    funded = loan_amnt
    elapsed = ((snap.year - issue.dt.year) * 12 + (snap.month - issue.dt.month)).to_numpy()
    defaulted = rng.random(n) < p_life
    m_def = np.clip(np.round(rng.gamma(3.0, term / 9.0)), 2, term).astype(int)

    status = np.empty(n, dtype=object)
    total_rec_prncp = np.zeros(n)
    out_prncp = np.zeros(n)
    recoveries = np.zeros(n)
    last_pay = issue.copy()

    pmt_dummy = monthly_payment(funded, int_rate, term)  # noqa: F841 (documente le calcul)
    k_def = np.clip(m_def - 3, 0, term)  # paiements cessent ~3 mois avant la radiation
    bal_def = balance_after(funded, int_rate, term, k_def)
    rec_rate = np.clip(rng.beta(1.2, 10, n) * (1 + (fico_low - 693) / 250), 0, 1)

    charged = defaulted & (m_def <= elapsed)
    status[charged] = np.where((elapsed - m_def)[charged] < 3, "Default", "Charged Off")
    total_rec_prncp[charged] = (funded - bal_def)[charged]
    recoveries[charged] = (rec_rate * bal_def)[charged]
    is_chargedoff = charged & (status == "Charged Off")
    out_prncp[charged & ~is_chargedoff] = bal_def[charged & ~is_chargedoff]
    last_pay[charged] = issue[charged] + pd.to_timedelta(k_def[charged] * 30, unit="D")

    alive = ~charged
    matured = alive & (elapsed >= term)
    prepaid = alive & ~matured & (~defaulted) & (rng.random(n) < 0.12)
    paid = (matured & ~defaulted) | prepaid
    status[paid] = "Fully Paid"
    total_rec_prncp[paid] = funded[paid]
    last_pay[paid] = issue[paid] + pd.to_timedelta(
        np.minimum(elapsed[paid], term[paid]) * 30, unit="D"
    )

    live = alive & ~paid
    # défaillants futurs proches : signaux de retard observables
    soon = live & defaulted & ((m_def - elapsed) <= 4)
    u = rng.random(n)
    status[live] = "Current"
    status[soon & (u < 0.35)] = "Late (31-120 days)"
    status[soon & (u >= 0.35) & (u < 0.6)] = "Late (16-30 days)"
    status[soon & (u >= 0.6) & (u < 0.75)] = "In Grace Period"
    status[live & ~defaulted & (u < 0.015)] = "In Grace Period"
    bal_live = balance_after(funded, int_rate, term, np.clip(elapsed, 0, term - 1))
    out_prncp[live] = bal_live[live]
    total_rec_prncp[live] = (funded - bal_live)[live]
    last_pay[live] = snap - pd.Timedelta(days=15)
    # matured defaulters (m_def > term impossible) : sécurité
    status[status == None] = "Current"  # noqa: E711

    fmt = "%b-%Y"
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1).astype(str),
            "loan_amnt": loan_amnt,
            "funded_amnt": funded,
            "term": [f" {t} months" for t in term],
            "int_rate": int_rate,
            "installment": np.round(monthly_payment(funded, int_rate, term), 2),
            "grade": grade,
            "emp_length": emp_length,
            "home_ownership": home,
            "annual_inc": annual_inc,
            "verification_status": verif,
            "issue_d": issue.dt.strftime(fmt),
            "loan_status": status,
            "purpose": purpose,
            "dti": np.round(dti, 2),
            "delinq_2yrs": delinq,
            "earliest_cr_line": pd.Series(earliest).dt.strftime(fmt),
            "fico_range_low": fico_low,
            "fico_range_high": fico_low + 4,
            "inq_last_6mths": inq,
            "open_acc": open_acc,
            "pub_rec": pub_rec,
            "revol_bal": revol_bal,
            "revol_util": np.round(revol_util_raw, 1),
            "total_acc": total_acc,
            "mort_acc": mort_acc,
            "pub_rec_bankruptcies": bankr,
            "total_rec_prncp": np.round(total_rec_prncp, 2),
            "recoveries": np.round(recoveries, 2),
            "out_prncp": np.round(out_prncp, 2),
            "last_pymnt_d": pd.Series(last_pay).dt.strftime(fmt),
        }
    )
    return df


def generate_raw_csv(path: str | Path, n: int = 60000, seed: int = 42) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_raw(n, seed).to_csv(path, index=False)
    return path
