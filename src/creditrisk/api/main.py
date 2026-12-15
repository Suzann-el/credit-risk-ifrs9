"""API de scoring et de provisionnement (FastAPI).

Lancer : uvicorn creditrisk.api.main:app --reload   puis ouvrir http://localhost:8000/docs
Les modèles sont lus dans $CREDITRISK_MODELS_DIR (défaut : ./models).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from creditrisk import __version__
from creditrisk.config import ROOT, load_config
from creditrisk.ecl.engine import compute_ecl
from creditrisk.ecl.staging import assign_stage
from creditrisk.features.prep import ensure_features
from creditrisk.models.lgd import LGDModel
from creditrisk.models.pd_gbm import GBMPD
from creditrisk.models.pd_scorecard import WoEScorecard

app = FastAPI(
    title="credit-risk-ifrs9",
    version=__version__,
    description="Scoring PD (scorecard + LightGBM), LGD et provisions IFRS 9 pour un prêt.",
)
_state: dict = {}


def _models() -> dict:
    if not _state:
        d = Path(os.environ.get("CREDITRISK_MODELS_DIR", ROOT / "models"))
        try:
            _state["scorecard"] = WoEScorecard.load(d / "scorecard.joblib")
            _state["gbm"] = GBMPD.load(d / "gbm.joblib")
            _state["lgd"] = LGDModel.load(d / "lgd.joblib")
        except FileNotFoundError as exc:
            raise HTTPException(503, "Modèles introuvables : lancer d'abord le pipeline.") from exc
        _state["cfg"] = load_config()
    return _state


class Applicant(BaseModel):
    loan_amnt: float = Field(..., gt=0, examples=[12000])
    annual_inc: float = Field(..., gt=0, examples=[65000])
    dti: float | None = Field(None, examples=[18.5])
    fico_mid: float | None = Field(None, examples=[690])
    revol_util: float | None = None
    revol_bal: float | None = None
    inq_last_6mths: float | None = None
    delinq_2yrs: float | None = None
    open_acc: float | None = None
    total_acc: float | None = None
    pub_rec: float | None = None
    mort_acc: float | None = None
    pub_rec_bankruptcies: float | None = None
    credit_history_years: float | None = None
    emp_length_years: float | None = None
    home_ownership: str | None = Field(None, examples=["RENT"])
    verification_status: str | None = Field(None, examples=["Verified"])
    purpose: str | None = Field(None, examples=["debt_consolidation"])


class ExposureRequest(Applicant):
    ead: float = Field(..., gt=0, description="Capital restant dû")
    int_rate: float = Field(..., ge=0, description="Taux d'intérêt effectif annuel, en %")
    term_months: int = Field(36, gt=0)
    remaining_term: int = Field(..., gt=0)
    loan_status: str = Field("Current", examples=["Current", "Late (31-120 days)", "Default"])


def _frame(a: Applicant) -> pd.DataFrame:
    return pd.DataFrame([a.model_dump(include=set(Applicant.model_fields))])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/score")
def score(applicant: Applicant) -> dict:
    m = _models()
    X = ensure_features(_frame(applicant))
    points = float(m["scorecard"].score_points(X)[0])
    return {
        "pd_scorecard": float(m["scorecard"].predict_pd(X)[0]),
        "pd_gbm": float(m["gbm"].predict_pd(X)[0]),
        "score_points": round(points, 1),
        "score_band": int(m["scorecard"].score_band(points)),
        "note": "PD sur la durée du prêt (36 mois). Bande 1 = risque le plus élevé, 5 = le plus faible.",
    }


@app.post("/ecl")
def ecl(req: ExposureRequest) -> dict:
    m = _models()
    cfg = m["cfg"]["ecl"]
    X = ensure_features(_frame(req))
    row = pd.DataFrame(
        {
            "pd_lifetime": [float(m["scorecard"].predict_pd(X)[0])],
            "lgd": [float(m["lgd"].predict(X)[0])],
            "term_months": [req.term_months],
            "remaining_term": [req.remaining_term],
            "ead": [req.ead],
            "eir": [req.int_rate],
            "loan_status": [req.loan_status],
        }
    )
    row["stage"] = assign_stage(row["loan_status"], cfg["stage2_statuses"], cfg["stage3_statuses"])
    out = compute_ecl(row, cfg["horizon_months"], cfg["min_pd"], cfg["max_pd"]).iloc[0]
    return {
        "stage": int(out["stage"]),
        "pd_lifetime": float(out["pd_lifetime"]),
        "pd_12m": float(out["pd12"]),
        "lgd": float(out["lgd"]),
        "ecl_12m": float(out["ecl12"]),
        "ecl_lifetime": float(out["ecl_life"]),
        "ecl": float(out["ecl"]),
    }
