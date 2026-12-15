"""PD challenger : LightGBM (plus performant, moins lisible que la scorecard)."""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from creditrisk.features.prep import CategoryEncoder


class GBMPD:
    def __init__(self, num_features: list[str], cat_features: list[str], seed: int = 42):
        self.num_features = num_features
        self.cat_features = cat_features
        self.features = num_features + cat_features
        self.seed = seed
        self.enc = CategoryEncoder(cat_features)
        self.model: lgb.LGBMClassifier | None = None
        self.best_iteration_: int | None = None

    def fit(self, X: pd.DataFrame, y) -> GBMPD:
        y = np.asarray(y).astype(int)
        self.enc.fit(X)
        Xe = self.enc.transform(X[self.features])
        # holdout interne (early stopping) ; la validation out-of-time reste intacte
        Xtr, Xva, ytr, yva = train_test_split(
            Xe, y, test_size=0.15, stratify=y, random_state=self.seed
        )
        self.model = lgb.LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        with warnings.catch_warnings():
            # selon la version de LightGBM, `eval_set` est signalé comme déprécié (sans impact)
            warnings.filterwarnings("ignore", message=".*eval_set.*")
            self.model.fit(
                Xtr,
                ytr,
                eval_set=[(Xva, yva)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        self.best_iteration_ = int(self.model.best_iteration_ or self.model.n_estimators)
        return self

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.enc.transform(X[self.features]))[:, 1]

    def feature_importance(self) -> pd.DataFrame:
        imp = self.model.booster_.feature_importance(importance_type="gain")
        return (
            pd.DataFrame({"feature": self.features, "gain": imp})
            .sort_values("gain", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> GBMPD:
        return joblib.load(path)
