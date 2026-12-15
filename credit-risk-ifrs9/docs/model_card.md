# Model card : PD scorecard, LGD, moteur ECL

## Usage prévu
Projet pédagogique / portfolio démontrant une chaîne de modélisation du risque de crédit. **Ne pas utiliser pour octroyer du crédit ni pour une comptabilisation réelle.**

## Données
Lending Club, prêts accordés 2007-2018Q4 (Kaggle), prêts à 36 mois. Données américaines de crédit à la consommation d'une plateforme de prêt entre particuliers, **non représentatives d'une banque de détail française**.

## Modèles
| Modèle | Rôle | Algorithme |
|---|---|---|
| PD scorecard | Référence pour l'ECL | Binning quantiles, WoE, régression logistique |
| PD LightGBM | Challenger / benchmark | Gradient boosting, early stopping |
| LGD | Perte en cas de défaut | LightGBM régression, repli sur la moyenne |
| EAD | Exposition | Échéancier d'amortissement |

## Performance
Voir le tableau de résultats du [README](../README.md) et [`validation_report.md`](validation_report.md), régénérés à chaque exécution.
À titre de repère, les PD de crédit à la consommation sur Lending Club ont un pouvoir discriminant modeste (Gini de l'ordre de 0,25 à 0,45 selon les variables retenues, notamment selon que le grade du prêteur est exclu ou non), très inférieur à celui d'une détection de fraude : le risque de crédit est intrinsèquement moins prévisible.
La **calibration** et la **stabilité** (PSI) comptent autant que la discrimination.

## Limites et risques
- Staging IFRS 9 approximé (pas d'historique mensuel de retards).
- Aléa constant dans le temps ; pas de courbe de survie calibrée.
- Modèle through-the-cycle ; pas de composante macroéconomique estimée.
- Paramètres de stress illustratifs.
- Pas de contrainte de monotonie des bins.
- Biais de sélection : seuls les prêts acceptés sont observés (pas d'inférence des refusés).
- `grade`, `int_rate` exclus volontairement : le modèle n'hérite pas du score interne de Lending Club, mais perd en performance.
- Variables sensibles : `addr_state` exclue ; aucune variable démographique protégée n'est utilisée.

## Pistes d'amélioration
Monotonie des bins ; reject inference ; courbes de survie (hazard par ancienneté) ; modèle macro-conditionnel estimé ; modèle de transition de stages ; recalibration ; analyse d'équité ; suivi MLflow et ré-entraînement planifié.
