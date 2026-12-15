import numpy as np
import pandas as pd

from creditrisk.validation.metrics import (
    calibration_table,
    evaluate_pd,
    gini,
    ks_statistic,
    psi,
    psi_categorical,
    psi_status,
)


def test_perfect_and_random_rankers():
    y = np.array([0] * 500 + [1] * 500)
    assert gini(y, y.astype(float)) == 1.0
    rng = np.random.default_rng(0)
    assert abs(gini(y, rng.random(1000))) < 0.12
    assert ks_statistic(y, y.astype(float)) == 1.0


def test_psi_identical_vs_shifted():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 20000)
    assert psi(a, rng.normal(0, 1, 20000)) < 0.02
    assert psi(a, rng.normal(1.5, 1, 20000)) > 0.25
    assert psi_status(0.05) == "stable" and psi_status(0.3) == "alerte"


def test_psi_categorical():
    a = pd.Series(["x"] * 80 + ["y"] * 20)
    assert psi_categorical(a, a) < 1e-9
    assert psi_categorical(a, pd.Series(["x"] * 20 + ["y"] * 80)) > 0.25


def test_calibration_table_shape_and_totals():
    rng = np.random.default_rng(2)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    t = calibration_table(y, p, 10)
    assert len(t) == 10 and t["n"].sum() == 1000
    assert abs(t["mean_pd"].mean() - t["observed_dr"].mean()) < 0.06


def test_evaluate_pd_keys():
    m = evaluate_pd([0, 1, 0, 1], [0.1, 0.8, 0.3, 0.6])
    assert {"gini", "ks", "auc", "brier", "mean_pd", "observed_dr"} <= set(m)
