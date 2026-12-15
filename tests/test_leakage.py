import pytest

from creditrisk.features.leakage import FORBIDDEN, assert_no_leakage
from creditrisk.features.prep import CAT_FEATURES, FEATURES, NUM_FEATURES


def test_features_are_clean():
    assert set(FEATURES).isdisjoint(FORBIDDEN)
    assert set(NUM_FEATURES).isdisjoint(CAT_FEATURES)


@pytest.mark.parametrize(
    "col",
    [
        "recoveries",
        "total_rec_prncp",
        "out_prncp",
        "loan_status",
        "grade",
        "int_rate",
        "last_pymnt_date",
    ],
)
def test_leaky_columns_are_rejected(col):
    with pytest.raises(ValueError, match="Fuite de données"):
        assert_no_leakage(["fico_mid", col])


def test_model_never_sees_outcome_columns(pipeline_run):
    from creditrisk.models.pd_scorecard import WoEScorecard

    root, _ = pipeline_run
    sc = WoEScorecard.load(root / "models" / "scorecard.joblib")
    assert set(sc.selected_).isdisjoint(FORBIDDEN)
