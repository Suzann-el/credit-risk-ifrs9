"""Pipeline de bout en bout : données -> PD / LGD / EAD -> ECL IFRS 9 -> stress -> validation.

Usage :
    python -m creditrisk.pipeline --raw data/raw/accepted_2007_to_2018Q4.csv   # vraies données
    python -m creditrisk.pipeline --synthetic                                  # démo sans Kaggle
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from creditrisk import __version__
from creditrisk.config import ROOT, load_config
from creditrisk.data.build import build_dataset, split_datasets
from creditrisk.data.synthetic import generate_raw_csv
from creditrisk.ecl.engine import compute_ecl, summarize_by_stage
from creditrisk.ecl.staging import assign_stage
from creditrisk.ecl.stress import run_all_scenarios
from creditrisk.features.leakage import assert_no_leakage
from creditrisk.features.prep import CAT_FEATURES, FEATURES, NUM_FEATURES, ensure_features
from creditrisk.models.lgd import LGDModel, compute_realized_lgd
from creditrisk.models.pd_gbm import GBMPD
from creditrisk.models.pd_scorecard import WoEScorecard
from creditrisk.monitoring.drift import feature_psi
from creditrisk.validation.metrics import calibration_table, evaluate_pd, psi, vintage_backtest
from creditrisk.validation.report import md_table, write_validation_report

README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    raise TypeError(type(o))


def inject_readme(readme: Path, block: str) -> None:
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.S)
    readme.write_text(pattern.sub(f"{README_START}\n{block}\n{README_END}", text), encoding="utf-8")


def run(
    cfg: dict | None = None,
    root: str | Path | None = None,
    raw_csv: str | Path | None = None,
    synthetic: bool = False,
    n_synthetic: int = 60000,
    use_mlflow: bool = False,
    update_readme: bool = True,
    verbose: bool = True,
) -> dict:
    cfg = cfg or load_config()
    root = Path(root) if root else ROOT
    paths = {k: root / v for k, v in cfg["paths"].items()}
    for k in ("processed", "artifacts", "models", "docs"):
        paths[k].mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        if verbose:
            print(f"[creditrisk] {msg}", flush=True)

    # 1. données ------------------------------------------------------------------
    if synthetic:
        raw = generate_raw_csv(paths["raw_dir"] / "synthetic_lending_club.csv", n=n_synthetic)
        source = "synthetic"
        log(f"Données synthétiques générées : {raw} ({n_synthetic:,} prêts)")
    else:
        raw = Path(raw_csv) if raw_csv else paths["raw_csv"]
        source = "lending_club"
    log("Construction du jeu de données (SQL / DuckDB)…")
    parquet = build_dataset(cfg, raw, paths["processed"] / "loans.parquet")
    df = pd.read_parquet(parquet)
    train, oot, live = split_datasets(df, cfg)
    log(f"train={len(train):,}  oot={len(oot):,}  portefeuille vivant={len(live):,}")
    if len(train) < 500 or len(oot) < 100:
        raise ValueError(
            "Échantillons train/OOT trop petits : vérifie les millésimes dans config.yaml."
        )

    # 2. features ------------------------------------------------------------------
    assert_no_leakage(FEATURES)
    X_train, X_oot, X_live = ensure_features(train), ensure_features(oot), ensure_features(live)
    y_train, y_oot = (
        train["default_flag"].astype(int).to_numpy(),
        oot["default_flag"].astype(int).to_numpy(),
    )

    # 3. PD ------------------------------------------------------------------------
    sc_cfg = cfg["scorecard"]
    log("Entraînement de la scorecard (WoE + régression logistique)…")
    scorecard = WoEScorecard(NUM_FEATURES, CAT_FEATURES, **sc_cfg).fit(X_train, y_train)
    pts_train = scorecard.score_points(X_train)
    scorecard.fit_bands(pts_train)
    log("Entraînement du challenger LightGBM…")
    gbm = GBMPD(NUM_FEATURES, CAT_FEATURES, seed=cfg["sample"]["seed"]).fit(X_train, y_train)

    preds = {
        "scorecard": {"train": scorecard.predict_pd(X_train), "oot": scorecard.predict_pd(X_oot)},
        "gbm": {"train": gbm.predict_pd(X_train), "oot": gbm.predict_pd(X_oot)},
    }
    pd_perf = {
        m: {
            "train (in-time)": evaluate_pd(y_train, preds[m]["train"]),
            "oot (hors période)": evaluate_pd(y_oot, preds[m]["oot"]),
        }
        for m in preds
    }
    for m in preds:
        log(f"PD {m:<9} Gini OOT = {pd_perf[m]['oot (hors période)']['gini']:.3f}")

    calib = pd.concat(
        [calibration_table(y_oot, preds[m]["oot"]).assign(model=m) for m in preds],
        ignore_index=True,
    )
    base_all = pd.concat([train, oot], ignore_index=True)
    X_all = ensure_features(base_all)
    backtest = pd.concat(
        [
            vintage_backtest(base_all.assign(pd_hat=scorecard.predict_pd(X_all)), "pd_hat").assign(
                model="scorecard"
            ),
            vintage_backtest(base_all.assign(pd_hat=gbm.predict_pd(X_all)), "pd_hat").assign(
                model="gbm"
            ),
        ],
        ignore_index=True,
    )

    # 4. LGD ------------------------------------------------------------------------
    log("Entraînement du modèle de LGD…")
    d_train = train[(train["default_flag"] == 1) & train["total_rec_prncp"].notna()]
    d_oot = oot[(oot["default_flag"] == 1) & oot["total_rec_prncp"].notna()]
    lgd_tr = compute_realized_lgd(d_train)
    lgd_model = LGDModel(NUM_FEATURES, CAT_FEATURES).fit(ensure_features(d_train), lgd_tr)
    lgd_oot = compute_realized_lgd(d_oot)
    lgd_pred_oot = lgd_model.predict(ensure_features(d_oot)) if len(d_oot) else np.array([])
    lgd_metrics = {
        "mean_realized_train": float(lgd_tr.mean()),
        "n_defaults_train": int(len(d_train)),
        "n_defaults_oot": int(len(d_oot)),
        "oot_mae_model": float(np.abs(lgd_oot - lgd_pred_oot).mean())
        if len(d_oot)
        else float("nan"),
        "oot_mae_constant": float(np.abs(lgd_oot - lgd_tr.mean()).mean())
        if len(d_oot)
        else float("nan"),
    }

    # 5. Portefeuille vivant : EAD, staging, ECL -----------------------------------
    log("Calcul de l'ECL IFRS 9 sur le portefeuille vivant…")
    ecl_cfg = cfg["ecl"]
    primary = scorecard if ecl_cfg["primary_pd_model"] == "scorecard" else gbm
    p = live.reset_index(drop=True).copy()
    p["pd_lifetime"] = np.clip(primary.predict_pd(X_live), ecl_cfg["min_pd"], ecl_cfg["max_pd"])
    p["lgd"] = lgd_model.predict(X_live)
    p["remaining_term"] = np.maximum(p["term_months"] - p["months_on_book"], 1).astype(int)
    p["ead"] = p["out_prncp"]
    p["eir"] = p["int_rate"]
    p["score_points"] = scorecard.score_points(X_live)
    p["score_band"] = scorecard.score_band(p["score_points"].to_numpy())
    p["stage"] = assign_stage(
        p["loan_status"], ecl_cfg["stage2_statuses"], ecl_cfg["stage3_statuses"]
    )
    base = compute_ecl(p, ecl_cfg["horizon_months"], ecl_cfg["min_pd"], ecl_cfg["max_pd"])
    by_stage = summarize_by_stage(base)
    ecl_total, ead_total = float(base["ecl"].sum()), float(base["ead"].sum())
    log(
        f"ECL = {ecl_total:,.0f} sur EAD = {ead_total:,.0f} (couverture {ecl_total / ead_total:.2%})"
    )

    by_band = (
        base.groupby("score_band")
        .agg(
            n=("ead", "size"),
            ead=("ead", "sum"),
            ecl=("ecl", "sum"),
            mean_pd=("pd_lifetime", "mean"),
        )
        .reset_index()
    )
    by_band["coverage"] = by_band["ecl"] / by_band["ead"]

    # 6. Stress test -----------------------------------------------------------------
    log("Stress test (3 scénarios)…")
    stress = run_all_scenarios(p, cfg)

    # 7. Monitoring ------------------------------------------------------------------
    fpsi = feature_psi(X_train, X_live, NUM_FEATURES, CAT_FEATURES)
    psi_scores = {
        "score_oot": psi(pts_train, scorecard.score_points(X_oot)),
        "score_live": psi(pts_train, p["score_points"]),
    }

    # 8. Export ----------------------------------------------------------------------
    art = paths["artifacts"]
    max_rows = cfg["sample"]["max_portfolio_rows"]
    sample = base.sample(n=min(max_rows, len(base)), random_state=cfg["sample"]["seed"]).copy()
    sample["weight"] = len(base) / len(sample)
    keep = [
        "pd_lifetime",
        "lgd",
        "ead",
        "eir",
        "term_months",
        "remaining_term",
        "loan_status",
        "score_band",
        "purpose",
        "vintage",
        "weight",
    ]
    sample[keep].to_parquet(art / "portfolio_sample.parquet", index=False)
    by_stage.to_parquet(art / "ecl_by_stage.parquet", index=False)
    by_band.to_parquet(art / "ecl_by_band.parquet", index=False)
    stress.to_parquet(art / "stress_summary.parquet", index=False)
    calib.to_parquet(art / "calibration_oot.parquet", index=False)
    backtest.to_parquet(art / "backtest_vintage.parquet", index=False)
    fpsi.to_parquet(art / "feature_psi.parquet", index=False)
    scorecard.table_.to_parquet(art / "scorecard_table.parquet", index=False)
    gbm.feature_importance().to_parquet(art / "gbm_importance.parquet", index=False)

    scorecard.save(paths["models"] / "scorecard.joblib")
    gbm.save(paths["models"] / "gbm.joblib")
    lgd_model.save(paths["models"] / "lgd.joblib")

    metrics = {
        "version": __version__,
        "data": {
            "source": source,
            "term_months": cfg["data"]["term_months"],
            "train_vintages": cfg["data"]["train_vintages"],
            "oot_vintages": cfg["data"]["oot_vintages"],
            "reporting_date": cfg["data"]["reporting_date"],
            "n_train": len(train),
            "n_oot": len(oot),
            "live_loans": len(live),
        },
        "pd_performance": pd_perf,
        "psi": psi_scores,
        "lgd": lgd_metrics,
        "ecl_by_stage": by_stage.to_dict(orient="records"),
        "ecl_total": ecl_total,
        "ead_total": ead_total,
        "coverage_total": ecl_total / ead_total,
        "stress": {
            "scenarios": stress.to_dict(orient="records"),
            "weighted_ecl": stress.attrs["weighted_ecl"],
        },
        "feature_psi_top": fpsi.head(8).to_dict(orient="records"),
        "scorecard": {
            "selected_features": scorecard.selected_,
            "iv": {k: float(v) for k, v in scorecard.iv_.items()},
            "band_edges": scorecard.band_edges_,
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (art / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=_json_default), encoding="utf-8"
    )
    (art / "meta.json").write_text(
        json.dumps(
            {
                "data_source": source,
                "generated_at": metrics["generated_at"],
                "n_portfolio": len(base),
                "n_sample": len(sample),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    write_validation_report(paths["docs"] / "validation_report.md", metrics, source)

    if update_readme:
        o = pd_perf["scorecard"]["oot (hors période)"]
        g = pd_perf["gbm"]["oot (hors période)"]
        tag = (
            "⚠️ Données synthétiques de démonstration (pas Lending Club). "
            if source == "synthetic"
            else ""
        )
        stage_tbl = by_stage.assign(
            stage=lambda d: d["stage"].map({1: "Stage 1", 2: "Stage 2", 3: "Stage 3"}),
            n=lambda d: d["n"].astype(int),
            ead=lambda d: d["ead"].map("{:,.0f}".format),
            ecl=lambda d: d["ecl"].map("{:,.0f}".format),
            coverage=lambda d: d["coverage"].map("{:.2%}".format),
        )
        block = (
            f"{tag}Généré le {datetime.now():%Y-%m-%d}.\n\n"
            f"| Modèle PD | Gini OOT | KS OOT | Brier OOT |\n|---|---|---|---|\n"
            f"| Scorecard (WoE + logistique) | {o['gini']:.3f} | {o['ks']:.3f} | {o['brier']:.4f} |\n"
            f"| LightGBM (challenger) | {g['gini']:.3f} | {g['ks']:.3f} | {g['brier']:.4f} |\n\n"
            f"ECL totale **{ecl_total:,.0f}** pour une EAD de **{ead_total:,.0f}** "
            f"(couverture **{ecl_total / ead_total:.2%}**) ; ECL pondérée par scénarios : "
            f"**{stress.attrs['weighted_ecl']:,.0f}**.\n\n" + md_table(stage_tbl)
        )
        inject_readme(root / "README.md", block)

    if use_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri((root / "mlruns").as_uri())
            mlflow.set_experiment("credit-risk-ifrs9")
            with mlflow.start_run():
                mlflow.log_params(
                    {
                        "source": source,
                        "train": cfg["data"]["train_vintages"],
                        "oot": cfg["data"]["oot_vintages"],
                    }
                )
                for m in preds:
                    for k in ("gini", "ks", "brier"):
                        mlflow.log_metric(f"{m}_oot_{k}", pd_perf[m]["oot (hors période)"][k])
                mlflow.log_metric("ecl_total", ecl_total)
                mlflow.log_artifacts(str(art))
        except ImportError:
            log("mlflow non installé : suivi d'expériences ignoré (pip install '.[tracking]').")

    log("Terminé. Artefacts dans " + str(art))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline risque de crédit IFRS 9")
    ap.add_argument("--raw", help="CSV Lending Club (défaut : configs/config.yaml)")
    ap.add_argument(
        "--synthetic", action="store_true", help="Données synthétiques de démonstration"
    )
    ap.add_argument("--n-synthetic", type=int, default=60000)
    ap.add_argument("--mlflow", action="store_true", help="Journaliser dans MLflow")
    ap.add_argument("--config", help="Chemin d'un config.yaml alternatif")
    ap.add_argument("--no-readme", action="store_true", help="Ne pas mettre à jour le README")
    args = ap.parse_args()
    run(
        cfg=load_config(args.config) if args.config else None,
        raw_csv=args.raw,
        synthetic=args.synthetic,
        n_synthetic=args.n_synthetic,
        use_mlflow=args.mlflow,
        update_readme=not args.no_readme,
    )


if __name__ == "__main__":
    main()
