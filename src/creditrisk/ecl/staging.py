"""Staging IFRS 9 (stages 1 / 2 / 3).

Limite assumée : Lending Club ne fournit pas d'historique mensuel de retards.
- Stage 3 : statuts de défaut (Default / Charged Off).
- Stage 2 : (a) statuts de retard/grâce (backstop de retard) ; (b) augmentation significative du
  risque de crédit (SICR) = PD actuelle / PD à l'octroi >= seuil relatif, quand `pd_now` est fournie
  (utile en stress test : la PD actuelle est alors la PD stressée).
- Stage 1 : le reste.
Le statut « Late (31-120 days) » mélange 31-90 et 91-120 jours de retard : il est classé en stage 2
(simplification ; une présomption de défaut à 90 jours le basculerait en partie en stage 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def assign_stage(
    loan_status: pd.Series,
    stage2_statuses: list[str],
    stage3_statuses: list[str],
    pd_orig=None,
    pd_now=None,
    rel_threshold: float = 2.0,
) -> np.ndarray:
    status = pd.Series(loan_status).reset_index(drop=True)
    stage = np.ones(len(status), dtype=int)
    if pd_orig is not None and pd_now is not None:
        ratio = np.asarray(pd_now, dtype=float) / np.maximum(
            np.asarray(pd_orig, dtype=float), 1e-12
        )
        stage[ratio >= rel_threshold] = 2
    stage[status.isin(stage2_statuses).to_numpy()] = 2
    stage[status.isin(stage3_statuses).to_numpy()] = 3
    return stage
