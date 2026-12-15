-- 02_default_flag.sql : definition du defaut et du millesime.
-- default_flag = 1 : Charged Off / Default ; 0 : Fully Paid ; NULL : pret en cours (exclu de l'entrainement)
CREATE OR REPLACE TABLE loans_labeled AS
SELECT
    *,
    CAST(year(issue_date) AS INTEGER) AS vintage,
    CASE
        WHEN loan_status IN (@@DEFAULT_STATUSES@@) THEN 1
        WHEN loan_status IN (@@GOOD_STATUSES@@)    THEN 0
        ELSE NULL
    END AS default_flag
FROM loans_staging
WHERE issue_date IS NOT NULL
  AND term_months IS NOT NULL
  AND funded_amnt > 0;
