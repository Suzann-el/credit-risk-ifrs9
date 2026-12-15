import numpy as np

from creditrisk.models.ead import balance_after, ead_path, monthly_payment


def test_balance_is_zero_at_maturity():
    assert balance_after(10000, 12.0, 36, 36) < 1e-6
    assert balance_after(10000, 12.0, 36, 0) == 10000


def test_payments_repay_principal_and_interest():
    pmt = float(monthly_payment(10000, 12.0, 36))
    assert abs(pmt - 332.14) < 0.05  # mensualité standard pour 10k / 12 % / 36 mois


def test_zero_rate_is_linear():
    assert abs(float(balance_after(3600, 0.0, 36, 18)) - 1800) < 1e-6


def test_ead_path_is_decreasing_and_zero_after_maturity():
    path = ead_path(np.array([8000.0]), np.array([10.0]), np.array([24]), horizon=60)[0]
    assert path[0] == 8000.0
    assert np.all(np.diff(path[:24]) < 0)
    assert np.all(path[24:] == 0)
