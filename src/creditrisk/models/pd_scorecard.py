"""PD : scorecard classique (binning, WoE, régression logistique, grille de points)."""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class WoEScorecard:
    """Scorecard de crédit : discrétisation en quantiles, Weight of Evidence, régression logistique.

    Convention : WoE = ln(part des bons / part des mauvais) ; la PD est la probabilité de défaut.
    Score = offset - factor * logit(PD), avec factor = pdo / ln 2.
    """

    def __init__(
        self,
        num_features: list[str],
        cat_features: list[str],
        n_bins: int = 8,
        min_iv: float = 0.02,
        base_score: float = 600,
        pdo: float = 50,
        base_odds: float = 50,
        min_cat_share: float = 0.01,
        C: float = 1.0,
    ):
        self.num_features = num_features
        self.cat_features = cat_features
        self.n_bins = n_bins
        self.min_iv = min_iv
        self.base_score = base_score
        self.pdo = pdo
        self.base_odds = base_odds
        self.min_cat_share = min_cat_share
        self.C = C
        self.bins_: dict[str, dict] = {}
        self.woe_: dict[str, dict[str, float]] = {}
        self.iv_: dict[str, float] = {}
        self.selected_: list[str] = []
        self.table_: pd.DataFrame | None = None
        self.lr_: LogisticRegression | None = None
        self.band_edges_: list[float] = []

    # ------------------------------------------------------------------ binning
    def _fit_bins(self, s: pd.Series, f: str) -> None:
        if f in self.num_features:
            vals = s.dropna().to_numpy(dtype=float)
            qs = np.quantile(vals, np.linspace(0, 1, self.n_bins + 1)[1:-1]) if len(vals) else []
            self.bins_[f] = {"type": "num", "edges": np.unique(qs).tolist()}
        else:
            share = s.dropna().astype(str).value_counts(normalize=True)
            self.bins_[f] = {
                "type": "cat",
                "keep": share[share >= self.min_cat_share].index.tolist(),
            }

    def _assign(self, s: pd.Series, f: str) -> np.ndarray:
        b = self.bins_[f]
        if b["type"] == "num":
            arr = s.to_numpy(dtype=float)
            idx = np.searchsorted(np.asarray(b["edges"], dtype=float), arr, side="left")
            return np.where(
                np.isnan(arr), "MISSING", np.char.add("b", np.char.zfill(idx.astype(str), 2))
            )
        vals = s.astype("object")
        isna = vals.isna().to_numpy()
        inkeep = vals.astype(str).isin(b["keep"]).to_numpy()
        return np.where(isna, "MISSING", np.where(inkeep, vals.astype(str).to_numpy(), "OTHER"))

    def _bin_text(self, f: str, label: str) -> str:
        b = self.bins_[f]
        if b["type"] == "cat" or label in ("MISSING", "OTHER"):
            return label
        i = int(label[1:])
        edges = b["edges"]
        lo = "-∞" if i == 0 else f"{edges[i - 1]:.4g}"
        hi = "+∞" if i >= len(edges) else f"{edges[i]:.4g}"
        return f"]{lo} ; {hi}]"

    # --------------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y) -> WoEScorecard:
        y = np.asarray(y).astype(int)
        n_good, n_bad = (y == 0).sum(), (y == 1).sum()
        rows = []
        for f in self.num_features + self.cat_features:
            self._fit_bins(X[f], f)
            lab = self._assign(X[f], f)
            tab = pd.crosstab(pd.Series(lab, name="bin"), pd.Series(y, name="y"))
            for col in (0, 1):
                if col not in tab.columns:
                    tab[col] = 0
            good, bad = tab[0].astype(float), tab[1].astype(float)
            woe = np.log(((good + 0.5) / n_good) / ((bad + 0.5) / n_bad))
            iv_terms = ((good / n_good) - (bad / n_bad)) * woe
            self.woe_[f] = woe.to_dict()
            self.iv_[f] = float(iv_terms.sum())
            for lbl in tab.index:
                rows.append(
                    {
                        "feature": f,
                        "bin": lbl,
                        "bin_label": self._bin_text(f, lbl),
                        "n": int(good[lbl] + bad[lbl]),
                        "bad_rate": float(bad[lbl] / max(good[lbl] + bad[lbl], 1)),
                        "woe": float(woe[lbl]),
                    }
                )
        table = pd.DataFrame(rows)

        ranked = sorted(self.iv_, key=self.iv_.get, reverse=True)
        self.selected_ = [f for f in ranked if self.iv_[f] >= self.min_iv] or ranked[:5]
        if len(self.selected_) < 3:
            self.selected_ = ranked[:5]

        W = self._woe_matrix(X)
        self.lr_ = LogisticRegression(C=self.C, max_iter=2000)
        self.lr_.fit(W, y)
        if (self.lr_.coef_ > 0).any():
            warnings.warn(
                "Coefficients positifs sur WoE : vérifier la multicolinéarité.", stacklevel=2
            )

        # points par modalité
        k = len(self.selected_)
        factor, offset = self._factor_offset()
        coef = dict(zip(self.selected_, self.lr_.coef_[0], strict=True))
        const = (offset - factor * self.lr_.intercept_[0]) / k
        table = table[table["feature"].isin(self.selected_)].copy()
        table["iv"] = table["feature"].map(self.iv_)
        table["points"] = table.apply(
            lambda r: factor * (-coef[r["feature"]] * r["woe"]) + const, axis=1
        )
        self.table_ = table.sort_values(
            ["iv", "feature", "bin"], ascending=[False, True, True]
        ).reset_index(drop=True)
        return self

    # ----------------------------------------------------------------- predict
    def _woe_matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for f in self.selected_:
            lab = self._assign(X[f], f)
            m = self.woe_[f]
            cols.append(np.array([m.get(v, 0.0) for v in lab], dtype=float))
        return np.column_stack(cols)

    def _factor_offset(self) -> tuple[float, float]:
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        return float(factor), float(offset)

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr_.predict_proba(self._woe_matrix(X))[:, 1]

    def score_points(self, X: pd.DataFrame) -> np.ndarray:
        factor, offset = self._factor_offset()
        logit = self.lr_.decision_function(self._woe_matrix(X))
        return offset - factor * logit

    def score_band(self, points: np.ndarray) -> np.ndarray:
        """Bande de risque 1 (la plus risquée) à 5 (la moins risquée), seuils fixés à l'entraînement."""
        return np.searchsorted(np.asarray(self.band_edges_), points, side="right") + 1

    def fit_bands(self, points: np.ndarray) -> None:
        self.band_edges_ = np.quantile(points, [0.10, 0.30, 0.60, 0.90]).tolist()

    # -------------------------------------------------------------------- io
    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> WoEScorecard:
        return joblib.load(path)
