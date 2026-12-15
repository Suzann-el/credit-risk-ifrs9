"""LGD : perte en cas de défaut = 1 - taux de recouvrement."""

from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from creditrisk.features.prep import CategoryEncoder


def compute_realized_lgd(df: pd.DataFrame) -> pd.Series:
    """LGD réalisée sur prêts en défaut : 1 - recoveries / capital restant dû au défaut.

    Capital au défaut (EAD observée) = funded_amnt - total_rec_prncp.
    """
    ead = (df["funded_amnt"] - df["total_rec_prncp"]).clip(lower=1.0)
    recovery_rate = (df["recoveries"].fillna(0.0) / ead).clip(0.0, 1.0)
    return (1.0 - recovery_rate).rename("lgd_realized")


class LGDModel:
    """Régression LightGBM de la LGD ; repli sur la moyenne si l'échantillon est trop petit."""

    MIN_ROWS = 150

    def __init__(self, num_features: list[str], cat_features: list[str], seed: int = 42):
        self.num_features = num_features
        self.cat_features = cat_features
        self.features = num_features + cat_features
        self.seed = seed
        self.enc = CategoryEncoder(cat_features)
        self.mean_: float = 0.85
        self.model: lgb.LGBMRegressor | None = None

    def fit(self, X: pd.DataFrame, lgd: pd.Series) -> LGDModel:
        lgd = np.asarray(lgd, dtype=float)
        self.mean_ = float(np.mean(lgd))
        if len(lgd) < self.MIN_ROWS:
            self.model = None
            return self
        self.enc.fit(X)
        self.model = lgb.LGBMRegressor(
            n_estimators=250,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(self.enc.transform(X[self.features]), lgd)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.full(len(X), self.mean_)
        pred = self.model.predict(self.enc.transform(X[self.features]))
        return np.clip(pred, 0.05, 1.0)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> LGDModel:
        return joblib.load(path)
