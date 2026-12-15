"""Construction du jeu de données : exécute les scripts SQL (DuckDB) puis écrit un parquet."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from creditrisk.config import ROOT

SQL_DIR = ROOT / "sql"


def _sql_list(values: list[str]) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def _render(sql: str, params: dict[str, str]) -> str:
    for key, value in params.items():
        sql = sql.replace(f"@@{key}@@", value)
    return sql


def build_dataset(cfg: dict, raw_csv: str | Path, out_parquet: str | Path) -> Path:
    """Lit le CSV brut, applique sql/01..03 et écrit `out_parquet`."""
    raw_csv, out_parquet = Path(raw_csv), Path(out_parquet)
    if not raw_csv.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {raw_csv}\n"
            "Télécharge 'accepted_2007_to_2018Q4.csv(.gz)' depuis Kaggle "
            "(wordsforthewise/lending-club) et place-le dans data/raw/ "
            "ou utilise --synthetic pour la démo."
        )
    d = cfg["data"]
    params = {
        "RAW_CSV": str(raw_csv.resolve()).replace("\\", "/"),
        "DEFAULT_STATUSES": _sql_list(d["default_statuses"]),
        "GOOD_STATUSES": _sql_list(d["good_statuses"]),
        "REPORTING_DATE": d["reporting_date"],
    }
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        for sql_file in sorted(SQL_DIR.glob("0*.sql")):
            con.execute(_render(sql_file.read_text(encoding="utf-8"), params))
        out = str(out_parquet.resolve()).replace("\\", "/")
        con.execute(f"COPY loans_features TO '{out}' (FORMAT PARQUET)")
    finally:
        con.close()
    return out_parquet


def split_datasets(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retourne (train, oot, live).

    - train / oot : prêts de `term_months` dont l'issue est observée (default_flag non nul),
      séparés par millésime (validation out-of-time, jamais aléatoire).
    - live : portefeuille vivant à la date d'arrêté (périmètre de l'ECL).
    """
    d = cfg["data"]
    base = df[(df["term_months"] == d["term_months"]) & df["default_flag"].notna()]
    lo, hi = d["train_vintages"]
    train = base[base["vintage"].between(lo, hi)].copy()
    lo, hi = d["oot_vintages"]
    oot = base[base["vintage"].between(lo, hi)].copy()
    live = df[
        (df["term_months"] == d["portfolio_term"])
        & df["loan_status"].isin(d["live_statuses"])
        & (df["out_prncp"] > 0)
    ].copy()
    return train, oot, live
