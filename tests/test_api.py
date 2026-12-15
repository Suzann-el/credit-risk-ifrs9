import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from creditrisk.api import main  # noqa: E402


@pytest.fixture()
def client(pipeline_run, monkeypatch):
    root, _ = pipeline_run
    monkeypatch.setenv("CREDITRISK_MODELS_DIR", str(root / "models"))
    main._state.clear()
    return TestClient(main.app)


APPLICANT = {
    "loan_amnt": 12000,
    "annual_inc": 65000,
    "dti": 18,
    "fico_mid": 690,
    "home_ownership": "RENT",
    "purpose": "debt_consolidation",
}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_score(client):
    r = client.post("/score", json=APPLICANT)
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["pd_scorecard"] < 1 and 0 < body["pd_gbm"] < 1
    assert 1 <= body["score_band"] <= 5


def test_riskier_applicant_has_higher_pd(client):
    risky = {**APPLICANT, "fico_mid": 665, "dti": 40, "revol_util": 95, "inq_last_6mths": 5}
    safe = {**APPLICANT, "fico_mid": 780, "dti": 8, "revol_util": 15, "inq_last_6mths": 0}
    assert (
        client.post("/score", json=risky).json()["pd_scorecard"]
        > client.post("/score", json=safe).json()["pd_scorecard"]
    )


def test_ecl_stage_follows_status(client):
    base = {**APPLICANT, "ead": 8000, "int_rate": 13.0, "remaining_term": 24}
    s1 = client.post("/ecl", json={**base, "loan_status": "Current"}).json()
    s3 = client.post("/ecl", json={**base, "loan_status": "Default"}).json()
    assert s1["stage"] == 1 and s3["stage"] == 3
    assert s3["ecl"] > s1["ecl"]


def test_validation_error(client):
    assert client.post("/score", json={"loan_amnt": -5, "annual_inc": 1000}).status_code == 422
