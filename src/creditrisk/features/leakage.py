"""Garde-fous anti-fuite de données (data leakage).

Trois familles de colonnes ne doivent JAMAIS entrer dans un modèle de PD d'octroi :
1. les résultats (postérieurs à l'octroi) ;
2. l'évaluation du prêteur (grade, taux) : elle encode le modèle interne de Lending Club ;
3. les identifiants / cibles / dates techniques.
"""

from __future__ import annotations

OUTCOME_COLS = {
    "loan_status",
    "total_rec_prncp",
    "recoveries",
    "out_prncp",
    "last_pymnt_date",
    "months_on_book",
    "default_flag",
}
LENDER_ASSESSMENT_COLS = {"grade", "sub_grade", "int_rate", "installment"}
TECHNICAL_COLS = {"id", "issue_date", "vintage", "funded_amnt", "term_months"}

FORBIDDEN = OUTCOME_COLS | LENDER_ASSESSMENT_COLS | TECHNICAL_COLS


def assert_no_leakage(features: list[str]) -> None:
    """Lève ValueError si une variable interdite figure dans la liste de features."""
    bad = sorted(set(features) & FORBIDDEN)
    if bad:
        raise ValueError(f"Fuite de données : variables interdites dans les features : {bad}")
