"""Dashboard interactif : provisions IFRS 9, stress test, performance des modèles, monitoring.

Lancer : streamlit run app/dashboard.py
Le dashboard lit les agrégats de `artifacts/` (produits par `python -m creditrisk.pipeline`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creditrisk.config import load_config  # noqa: E402
from creditrisk.ecl.engine import compute_ecl, summarize_by_stage  # noqa: E402
from creditrisk.ecl.stress import run_scenario  # noqa: E402
from creditrisk.features.prep import ensure_features  # noqa: E402

ART = ROOT / "artifacts"
MODELS = ROOT / "models"

# Palette « papier & encre » : volontairement éloignée du bleu/teal générique des dashboards BI.
INK, TERRA = "#1F1B16", "#B5482A"
SAGE, OCHRE, OXBLOOD, SLATE = "#6F8461", "#C99A2E", "#7B1E2B", "#5B6B73"
PAPER, PAPER_DARK, GRID = "#FAF6EE", "#F0E9DA", "#E4DCCB"
STAGE_COLORS = {"Stage 1": SAGE, "Stage 2": OCHRE, "Stage 3": OXBLOOD}

pio.templates["credit"] = go.layout.Template(
    layout=dict(
        colorway=[INK, TERRA, SAGE, OCHRE, SLATE, OXBLOOD],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        title=dict(font=dict(size=15), x=0, xanchor="left"),
        xaxis=dict(gridcolor=GRID, linecolor=INK, zeroline=False, ticks="outside", tickcolor=INK),
        yaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False),
        legend=dict(title_text="", bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=50, b=10),
        hoverlabel=dict(bgcolor=PAPER, bordercolor=INK, font=dict(color=INK)),
    )
)
pio.templates.default = "credit"
px.defaults.template = "credit"

st.set_page_config(page_title="Risque de crédit IFRS 9", layout="wide")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@500;600&display=swap');
    h1, h2, h3, [data-testid="stMetricValue"] {{
        font-family: 'Source Serif 4', Georgia, 'Times New Roman', serif !important;
        letter-spacing: -0.01em;
    }}
    h1 {{ font-weight: 600; }}
    [data-testid="stMetric"] {{
        background: {PAPER_DARK}; border-left: 3px solid {TERRA}; padding: 0.7rem 1rem;
        min-height: 6.4rem;
    }}
    .note {{
        border-left: 3px solid {OCHRE}; background: #F3EAD3; padding: 0.7rem 1rem;
        font-size: 0.92rem; margin-bottom: 1rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict:
    d = {p.stem: pd.read_parquet(p) for p in ART.glob("*.parquet")}
    d["metrics"] = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
    d["meta"] = json.loads((ART / "meta.json").read_text(encoding="utf-8"))
    return d


@st.cache_data(show_spinner=False)
def scenario(du: float, lgd_add: float, sicr: float, key: str) -> pd.DataFrame:
    sample = pd.read_parquet(ART / "portfolio_sample.parquet")
    cfg = load_config()
    res = run_scenario(
        sample, cfg["ecl"], cfg["stress"]["beta_per_unemployment_pt"], du, lgd_add, sicr
    )
    return summarize_by_stage(res, weight="weight")


def eur(x: float) -> str:
    return f"{x / 1e6:,.1f} M" if abs(x) >= 1e6 else f"{x:,.0f}"


if not (ART / "metrics.json").exists():
    st.error("Aucun artefact trouvé. Lance d'abord : `python -m creditrisk.pipeline --synthetic`")
    st.stop()

A = load_artifacts()
M, META = A["metrics"], A["meta"]
cfg = load_config()
sample_key = META["generated_at"]

st.title("Risque de crédit : provisions IFRS 9")
if META["data_source"] == "synthetic":
    st.markdown(
        '<div class="note"><b>Données synthétiques de démonstration</b> : les chiffres illustrent la '
        "mécanique du modèle, pas le portefeuille Lending Club. Relancer le pipeline sur les vrais "
        "fichiers pour les remplacer.</div>",
        unsafe_allow_html=True,
    )
else:
    st.caption(
        f"Lending Club 2007-2018Q4 (Kaggle) · portefeuille vivant au {M['data']['reporting_date']} · "
        f"généré le {META['generated_at']}"
    )

tabs = st.tabs(
    [
        "Vue d'ensemble",
        "Stress test interactif",
        "Performance de la PD",
        "Grille de score",
        "Monitoring",
        "Simulateur de prêt",
    ]
)

# ------------------------------------------------------------------ 1. Vue d'ensemble
with tabs[0]:
    by_stage = A["ecl_by_stage"].copy()
    by_stage["Stage"] = by_stage["stage"].map({1: "Stage 1", 2: "Stage 2", 3: "Stage 3"})
    c = st.columns(4)
    c[0].metric("Exposition (EAD)", eur(M["ead_total"]))
    c[1].metric("Provisions ECL", eur(M["ecl_total"]))
    c[2].metric("Taux de couverture", f"{M['coverage_total']:.2%}")
    c[3].metric("ECL pondérée (scénarios)", eur(M["stress"]["weighted_ecl"]))

    left, right = st.columns(2)
    fig = px.bar(
        by_stage,
        x="Stage",
        y="ead",
        color="Stage",
        color_discrete_map=STAGE_COLORS,
        title="Exposition par stage",
        labels={"ead": "EAD"},
    )
    fig.update_layout(showlegend=False)
    left.plotly_chart(fig, width="stretch")
    fig = px.bar(
        by_stage,
        x="Stage",
        y="ecl",
        color="Stage",
        color_discrete_map=STAGE_COLORS,
        title="Provisions par stage",
        labels={"ecl": "ECL"},
    )
    fig.update_layout(showlegend=False)
    right.plotly_chart(fig, width="stretch")

    st.markdown("**Détail par stage**")
    show = by_stage[["Stage", "n", "ead", "ecl", "coverage"]].rename(
        columns={"n": "Prêts", "ead": "EAD", "ecl": "ECL", "coverage": "Couverture"}
    )
    st.dataframe(
        show.style.format(
            {"Prêts": "{:,.0f}", "EAD": "{:,.0f}", "ECL": "{:,.0f}", "Couverture": "{:.2%}"}
        ),
        hide_index=True,
        width="stretch",
    )

    band = A["ecl_by_band"].copy()
    band["Bande"] = band["score_band"].map(
        {1: "1 (risque max)", 2: "2", 3: "3", 4: "4", 5: "5 (risque min)"}
    )
    fig = px.bar(
        band,
        x="Bande",
        y="coverage",
        title="Taux de couverture par bande de score",
        labels={"coverage": "ECL / EAD"},
        text=band["coverage"].map("{:.1%}".format),
    )
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------ 2. Stress test interactif
with tabs[1]:
    st.markdown(
        "Déplace les curseurs : l'ECL et la migration entre stages se **recalculent en direct** "
        "(échantillon pondéré du portefeuille). Les paramètres macro sont *illustratifs*."
    )
    presets = {
        "Personnalisé": None,
        **{k.capitalize(): v for k, v in cfg["stress"]["scenarios"].items()},
    }
    choice = st.selectbox("Scénario prédéfini", list(presets))
    p = presets[choice]
    cc = st.columns(3)
    du = cc[0].slider(
        "Choc de chômage (points)", 0.0, 8.0, float(p["unemployment_delta"]) if p else 2.0, 0.5
    )
    lgd_add = cc[1].slider(
        "Add-on de LGD (points)", 0.0, 0.25, float(p["lgd_addon"]) if p else 0.05, 0.01
    )
    sicr = cc[2].slider(
        "Seuil SICR (hausse relative de PD → stage 2)",
        1.2,
        4.0,
        float(cfg["ecl"]["sicr_relative_pd"]),
        0.1,
    )

    base_df = scenario(0.0, 0.0, float(cfg["ecl"]["sicr_relative_pd"]), sample_key)
    stress_df = scenario(du, lgd_add, sicr, sample_key)
    ecl_b, ecl_s = base_df["ecl"].sum(), stress_df["ecl"].sum()
    ead = stress_df["ead"].sum()

    k = st.columns(4)
    k[0].metric("ECL centrale", eur(ecl_b))
    k[1].metric("ECL stressée", eur(ecl_s), f"{(ecl_s / ecl_b - 1):+.1%}", delta_color="inverse")
    k[2].metric(
        "Couverture stressée",
        f"{ecl_s / ead:.2%}",
        f"{(ecl_s - ecl_b) / ead * 100:+.2f} pt",
        delta_color="inverse",
    )
    mig = (
        stress_df.loc[stress_df["stage"] == 2, "ead"].iloc[0]
        - base_df.loc[base_df["stage"] == 2, "ead"].iloc[0]
    )
    k[3].metric("Migration vers le stage 2 (EAD)", eur(mig))

    st.caption(
        "La migration vers le stage 2 apparaît quand la hausse relative de PD dépasse le seuil SICR : "
        "essaie un choc de chômage plus fort (≥ 5 points) ou un seuil plus bas."
    )
    rows = []
    for label, d in (("Central", base_df), ("Stressé", stress_df)):
        for _, r in d.iterrows():
            rows.append(
                {
                    "Scénario": label,
                    "Stage": f"Stage {int(r['stage'])}",
                    "EAD": r["ead"],
                    "ECL": r["ecl"],
                }
            )
    long = pd.DataFrame(rows)
    left, right = st.columns(2)
    left.plotly_chart(
        px.bar(
            long,
            x="Scénario",
            y="EAD",
            color="Stage",
            color_discrete_map=STAGE_COLORS,
            title="Répartition de l'exposition par stage",
        ),
        width="stretch",
    )
    right.plotly_chart(
        px.bar(
            long,
            x="Scénario",
            y="ECL",
            color="Stage",
            color_discrete_map=STAGE_COLORS,
            title="Provisions par stage",
        ),
        width="stretch",
    )

    st.markdown("**Scénarios prédéfinis et ECL pondérée par les probabilités**")
    sc = A["stress_summary"][
        ["scenario", "weight", "unemployment_delta", "lgd_addon", "ecl", "coverage"]
    ]
    st.dataframe(
        sc.rename(
            columns={
                "scenario": "Scénario",
                "weight": "Poids",
                "unemployment_delta": "Δ chômage",
                "lgd_addon": "Add-on LGD",
                "ecl": "ECL",
                "coverage": "Couverture",
            }
        ).style.format(
            {
                "Poids": "{:.0%}",
                "Δ chômage": "{:.1f}",
                "Add-on LGD": "{:.2f}",
                "ECL": "{:,.0f}",
                "Couverture": "{:.2%}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

# -------------------------------------------------------------- 3. Performance de la PD
with tabs[2]:
    perf = []
    for model, splits in M["pd_performance"].items():
        for split, v in splits.items():
            perf.append(
                {
                    "Modèle": model,
                    "Échantillon": split,
                    "Prêts": v["n"],
                    "Gini": v["gini"],
                    "KS": v["ks"],
                    "Brier": v["brier"],
                    "PD moyenne": v["mean_pd"],
                    "Défaut observé": v["observed_dr"],
                }
            )
    st.dataframe(
        pd.DataFrame(perf).style.format(
            {
                "Prêts": "{:,.0f}",
                "Gini": "{:.3f}",
                "KS": "{:.3f}",
                "Brier": "{:.4f}",
                "PD moyenne": "{:.2%}",
                "Défaut observé": "{:.2%}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption("Validation out-of-time : le jeu OOT est un millésime postérieur à l'entraînement.")
    cal = A["calibration_oot"]
    fig = go.Figure()
    top = float(max(cal["mean_pd"].max(), cal["observed_dr"].max()))
    fig.add_trace(
        go.Scatter(
            x=[0, top],
            y=[0, top],
            mode="lines",
            name="Calibration parfaite",
            line=dict(dash="dash", color=SLATE),
        )
    )
    for model, g in cal.groupby("model"):
        fig.add_trace(
            go.Scatter(
                x=g["mean_pd"],
                y=g["observed_dr"],
                mode="lines+markers",
                name=model,
                line=dict(color={"scorecard": INK, "gbm": TERRA}.get(model, SLATE)),
            )
        )
    fig.update_layout(
        title="Calibration OOT par décile de PD",
        xaxis_title="PD moyenne prédite",
        yaxis_title="Taux de défaut observé",
    )
    left, right = st.columns(2)
    left.plotly_chart(fig, width="stretch")
    bt = A["backtest_vintage"]
    fig = px.line(
        bt.melt(id_vars=["vintage", "model", "n"], value_vars=["mean_pd", "observed_dr"]).replace(
            {"mean_pd": "PD prédite", "observed_dr": "Défaut observé"}
        ),
        x="vintage",
        y="value",
        color="variable",
        color_discrete_map={"PD prédite": INK, "Défaut observé": TERRA},
        line_dash="model",
        markers=True,
        title="Backtest par millésime : PD prédite vs défaut observé",
        labels={"value": "Taux", "vintage": "Millésime", "variable": "", "model": "Modèle"},
    )
    right.plotly_chart(fig, width="stretch")
    lg = M["lgd"]
    st.markdown(
        f"**LGD** : moyenne réalisée {lg['mean_realized_train']:.1%} · MAE OOT modèle {lg['oot_mae_model']:.3f} "
        f"vs constante {lg['oot_mae_constant']:.3f} ({lg['n_defaults_oot']:,} défauts OOT)."
    )

# ------------------------------------------------------------------ 4. Grille de score
with tabs[3]:
    tbl = A["scorecard_table"]
    iv = tbl.drop_duplicates("feature")[["feature", "iv"]].sort_values("iv")
    left, right = st.columns([1, 2])
    left.plotly_chart(
        px.bar(iv, x="iv", y="feature", orientation="h", title="Information Value par variable"),
        width="stretch",
    )
    feat = right.selectbox("Variable", iv.sort_values("iv", ascending=False)["feature"].tolist())
    sub = tbl[tbl["feature"] == feat].sort_values("bin")
    fig = px.bar(
        sub,
        x="bin_label",
        y="points",
        title=f"Points par modalité : {feat}",
        labels={"bin_label": "Modalité", "points": "Points"},
    )
    right.plotly_chart(fig, width="stretch")
    right.dataframe(
        sub[["bin_label", "n", "bad_rate", "woe", "points"]]
        .rename(
            columns={
                "bin_label": "Modalité",
                "n": "Prêts",
                "bad_rate": "Taux de défaut",
                "woe": "WoE",
                "points": "Points",
            }
        )
        .style.format(
            {"Prêts": "{:,.0f}", "Taux de défaut": "{:.1%}", "WoE": "{:.3f}", "Points": "{:.1f}"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Échelle : {cfg['scorecard']['base_score']} points = odds bons/mauvais de "
        f"{cfg['scorecard']['base_odds']}:1 ; +{cfg['scorecard']['pdo']} points = odds ×2."
    )

# -------------------------------------------------------------------- 5. Monitoring
with tabs[4]:
    c = st.columns(2)
    c[0].metric("PSI du score (entraînement vs OOT)", f"{M['psi']['score_oot']:.3f}")
    c[1].metric(
        "PSI du score (entraînement vs portefeuille vivant)", f"{M['psi']['score_live']:.3f}"
    )
    fp = A["feature_psi"].sort_values("psi")
    fig = px.bar(
        fp,
        x="psi",
        y="feature",
        orientation="h",
        color="status",
        color_discrete_map={"stable": SAGE, "à surveiller": OCHRE, "alerte": OXBLOOD},
        title="Dérive des variables (PSI) : portefeuille vivant vs entraînement",
    )
    fig.add_vline(x=0.10, line_dash="dash", line_color=SLATE)
    fig.add_vline(x=0.25, line_dash="dash", line_color=SLATE)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "PSI < 0,10 stable · 0,10-0,25 à surveiller · > 0,25 alerte (ré-estimation à envisager)."
    )

# --------------------------------------------------------------- 6. Simulateur de prêt
with tabs[5]:
    if not (MODELS / "scorecard.joblib").exists():
        st.info("Modèles absents : lance le pipeline pour activer le simulateur.")
    else:
        from creditrisk.models.lgd import LGDModel
        from creditrisk.models.pd_scorecard import WoEScorecard

        @st.cache_resource
        def load_models():
            return WoEScorecard.load(MODELS / "scorecard.joblib"), LGDModel.load(
                MODELS / "lgd.joblib"
            )

        sc_model, lgd_model = load_models()
        st.markdown(
            "Saisis un dossier : PD, score, bande de risque et provision à l'octroi (stage 1, 12 mois)."
        )
        a, b, c3 = st.columns(3)
        loan_amnt = a.number_input("Montant du prêt", 1000, 40000, 12000, 500)
        annual_inc = a.number_input("Revenu annuel", 10000, 400000, 65000, 1000)
        dti = a.slider("Ratio dette/revenu (DTI, %)", 0.0, 50.0, 18.0, 0.5)
        fico = b.slider("Score FICO", 660, 845, 690, 5)
        revol_util = b.slider("Utilisation du crédit renouvelable (%)", 0, 120, 50)
        inq = b.number_input("Demandes de crédit (6 derniers mois)", 0, 10, 1)
        delinq = c3.number_input("Retards de paiement (2 ans)", 0, 10, 0)
        hist = c3.slider("Ancienneté du dossier de crédit (ans)", 1.0, 40.0, 14.0, 0.5)
        home = c3.selectbox("Logement", ["RENT", "MORTGAGE", "OWN"])
        purpose = b.selectbox(
            "Objet du prêt",
            [
                "debt_consolidation",
                "credit_card",
                "home_improvement",
                "other",
                "major_purchase",
                "small_business",
            ],
        )
        verif = c3.selectbox("Revenu vérifié", ["Not Verified", "Verified", "Source Verified"])
        rate = a.slider("Taux du prêt (%)", 5.0, 30.0, 13.0, 0.5)

        row = pd.DataFrame(
            [
                {
                    "loan_amnt": loan_amnt,
                    "annual_inc": annual_inc,
                    "dti": dti,
                    "fico_mid": fico + 2,
                    "revol_util": revol_util,
                    "inq_last_6mths": inq,
                    "delinq_2yrs": delinq,
                    "credit_history_years": hist,
                    "home_ownership": home,
                    "purpose": purpose,
                    "verification_status": verif,
                }
            ]
        )
        X = ensure_features(row)
        pd_life = float(np.clip(sc_model.predict_pd(X)[0], 1e-4, 0.99))
        points = float(sc_model.score_points(X)[0])
        band = int(sc_model.score_band(points))
        lgd = float(lgd_model.predict(X)[0])
        exp = pd.DataFrame(
            {
                "pd_lifetime": [pd_life],
                "lgd": [lgd],
                "term_months": [36],
                "remaining_term": [36],
                "ead": [float(loan_amnt)],
                "eir": [rate],
                "stage": [1],
                "loan_status": ["Current"],
            }
        )
        out = compute_ecl(exp, cfg["ecl"]["horizon_months"]).iloc[0]
        m = st.columns(5)
        m[0].metric("PD sur 36 mois", f"{pd_life:.1%}")
        m[1].metric("Score", f"{points:.0f}")
        m[2].metric("Bande de risque", f"{band} / 5")
        m[3].metric("LGD estimée", f"{lgd:.0%}")
        m[4].metric("ECL 12 mois", f"{out['ecl12']:,.0f}")
        st.caption("Démonstration pédagogique : ne constitue pas une décision d'octroi.")
