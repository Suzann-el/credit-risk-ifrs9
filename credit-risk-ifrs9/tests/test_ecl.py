import numpy as np
import pandas as pd
import pytest

from creditrisk.ecl.engine import compute_ecl, summarize_by_stage
from creditrisk.ecl.staging import assign_stage
from creditrisk.ecl.stress import run_scenario, shock_pd

ECL_CFG = {
    "horizon_months": 60,
    "min_pd": 1e-4,
    "max_pd": 0.99,
    "sicr_relative_pd": 2.0,
    "stage2_statuses": ["Late (16-30 days)"],
    "stage3_statuses": ["Default"],
}


def loans(pd_life=0.15, stage=1, rem=30, status="Current"):
    return pd.DataFrame(
        {
            "pd_lifetime": pd_life,
            "term_months": 36,
            "remaining_term": rem,
            "ead": 10000.0,
            "eir": 12.0,
            "lgd": 0.85,
            "stage": stage,
            "loan_status": status,
        },
        index=[0] if np.isscalar(pd_life) else None,
    )


def test_stage3_ecl_is_lgd_times_ead():
    out = compute_ecl(loans(stage=3))
    assert out["ecl"].iloc[0] == pytest.approx(0.85 * 10000)


def test_lifetime_ecl_exceeds_12m_ecl():
    out = compute_ecl(loans(stage=2, rem=30))
    assert out["ecl_life"].iloc[0] > out["ecl12"].iloc[0] > 0


def test_short_remaining_term_makes_12m_equal_lifetime():
    out = compute_ecl(loans(rem=6))
    assert out["ecl12"].iloc[0] == pytest.approx(out["ecl_life"].iloc[0])


def test_ecl_increases_with_pd():
    low, high = compute_ecl(loans(0.05)), compute_ecl(loans(0.40))
    assert high["ecl"].iloc[0] > low["ecl"].iloc[0]


def test_ecl_is_below_loss_ceiling():
    out = compute_ecl(loans(0.9, stage=2))
    assert out["ecl"].iloc[0] < 0.85 * 10000


def test_staging_rules():
    status = pd.Series(["Current", "Late (16-30 days)", "Default", "Current"])
    stage = assign_stage(
        status,
        ["Late (16-30 days)"],
        ["Default"],
        pd_orig=np.array([0.1, 0.1, 0.1, 0.1]),
        pd_now=np.array([0.1, 0.1, 0.1, 0.25]),
    )
    assert list(stage) == [1, 2, 3, 2]  # le dernier prêt migre par hausse relative de PD >= 2x


def test_stress_increases_ecl_and_migrates_stages():
    n = 200
    port = pd.DataFrame(
        {
            "pd_lifetime": np.linspace(0.02, 0.3, n),
            "term_months": 36,
            "remaining_term": 24,
            "ead": 5000.0,
            "eir": 11.0,
            "lgd": 0.8,
            "loan_status": "Current",
        }
    )
    base = run_scenario(port, ECL_CFG, beta=0.15)
    stressed = run_scenario(port, ECL_CFG, beta=0.15, unemployment_delta=5.0, lgd_addon=0.1)
    assert stressed["ecl"].sum() > base["ecl"].sum()
    assert (stressed["stage"] == 2).sum() > (base["stage"] == 2).sum()


def test_shock_pd_is_monotone_and_bounded():
    p = np.array([0.01, 0.2, 0.9])
    s = shock_pd(p, 0.15, 3.0)
    assert np.all(s > p) and np.all(s < 1)


def test_summarize_by_stage_with_weights():
    df = compute_ecl(pd.concat([loans(stage=1), loans(stage=3)], ignore_index=True))
    df["weight"] = [2.0, 1.0]
    g = summarize_by_stage(df, "weight").set_index("stage")
    assert g.loc[1, "n"] == 2 and g.loc[3, "n"] == 1 and g.loc[2, "n"] == 0
