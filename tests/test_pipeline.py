import json

import numpy as np
import pandas as pd

from creditrisk.models.pd_scorecard import WoEScorecard


def test_artifacts_are_written(pipeline_run):
    root, _ = pipeline_run
    for name in [
        "metrics.json",
        "meta.json",
        "portfolio_sample.parquet",
        "scorecard_table.parquet",
        "stress_summary.parquet",
        "calibration_oot.parquet",
    ]:
        assert (root / "artifacts" / name).exists(), name
    for name in ["scorecard.joblib", "gbm.joblib", "lgd.joblib"]:
        assert (root / "models" / name).exists(), name
    assert (root / "docs" / "validation_report.md").exists()


def test_models_discriminate_out_of_time(pipeline_run):
    _, m = pipeline_run
    for model in ("scorecard", "gbm"):
        assert m["pd_performance"][model]["oot (hors période)"]["gini"] > 0.10


def test_scorecard_pd_is_calibrated_on_average(pipeline_run):
    _, m = pipeline_run
    oot = m["pd_performance"]["scorecard"]["oot (hors période)"]
    assert abs(oot["mean_pd"] - oot["observed_dr"]) < 0.05


def test_coverage_is_ordered_by_stage(pipeline_run):
    _, m = pipeline_run
    cov = {r["stage"]: r["coverage"] for r in m["ecl_by_stage"]}
    assert cov[3] > cov[2] > cov[1] > 0


def test_stress_ecl_is_ordered_by_severity(pipeline_run):
    _, m = pipeline_run
    ecl = {r["scenario"]: r["ecl"] for r in m["stress"]["scenarios"]}
    assert ecl["baseline"] < ecl["adverse"] < ecl["severe"]


def test_scorecard_points_decrease_with_pd(pipeline_run):
    root, _ = pipeline_run
    sc = WoEScorecard.load(root / "models" / "scorecard.joblib")
    sample = pd.read_parquet(root / "artifacts" / "portfolio_sample.parquet")
    assert sample["score_band"].between(1, 5).all()
    # bande 1 = risque max : PD moyenne décroissante de la bande 1 à la bande 5
    by_band = sample.groupby("score_band")["pd_lifetime"].mean()
    assert by_band.is_monotonic_decreasing
    assert sc.band_edges_ == sorted(sc.band_edges_)


def test_scorecard_grid_is_consistent(pipeline_run):
    """La somme des points par modalité reproduit le score du modèle."""
    from creditrisk.features.prep import ensure_features

    root, _ = pipeline_run
    sc = WoEScorecard.load(root / "models" / "scorecard.joblib")
    df = pd.read_parquet(root / "data" / "processed" / "loans.parquet").head(300)
    X = ensure_features(df)
    total = np.zeros(len(X))
    for f in sc.selected_:
        lookup = sc.table_[sc.table_["feature"] == f].set_index("bin")["points"].to_dict()
        total += np.array([lookup.get(lab, 0.0) for lab in sc._assign(X[f], f)])
    assert np.allclose(total, sc.score_points(X), atol=1e-6)


def test_metrics_json_is_valid(pipeline_run):
    root, _ = pipeline_run
    m = json.loads((root / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assert m["data"]["source"] == "synthetic"
    assert m["ecl_total"] > 0
