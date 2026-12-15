-- 03_features.sql : variables derivees a la date d'octroi + anciennete a la date d'arrete.
CREATE OR REPLACE TABLE loans_features AS
SELECT
    *,
    CASE WHEN earliest_cr_line IS NOT NULL
         THEN date_diff('month', earliest_cr_line, issue_date) / 12.0 END AS credit_history_years,
    CASE WHEN annual_inc > 0 THEN loan_amnt / annual_inc END               AS loan_to_income,
    date_diff('month', issue_date, DATE '@@REPORTING_DATE@@')             AS months_on_book
FROM loans_labeled;
