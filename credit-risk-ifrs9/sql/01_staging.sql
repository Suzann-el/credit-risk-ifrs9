-- 01_staging.sql : lecture du CSV Lending Club et typage des colonnes utiles.
-- Tout est lu en VARCHAR puis converti avec TRY_CAST : robuste aux lignes sales du fichier source.
CREATE OR REPLACE TABLE loans_staging AS
WITH raw AS (
    SELECT *
    FROM read_csv('@@RAW_CSV@@', header = true, all_varchar = true,
                  ignore_errors = true, null_padding = true)
)
SELECT
    id,
    TRY_CAST(loan_amnt AS DOUBLE)                                   AS loan_amnt,
    TRY_CAST(funded_amnt AS DOUBLE)                                 AS funded_amnt,
    TRY_CAST(regexp_extract(term, '(\d+)', 1) AS INTEGER)           AS term_months,
    TRY_CAST(replace(int_rate, '%', '') AS DOUBLE)                  AS int_rate,
    TRY_CAST(installment AS DOUBLE)                                 AS installment,
    grade,
    CASE
        WHEN emp_length IS NULL THEN NULL
        WHEN emp_length LIKE '10+%' THEN 10
        WHEN emp_length LIKE '< 1%' THEN 0
        ELSE TRY_CAST(regexp_extract(emp_length, '(\d+)', 1) AS DOUBLE)
    END                                                             AS emp_length_years,
    home_ownership,
    TRY_CAST(annual_inc AS DOUBLE)                                  AS annual_inc,
    verification_status,
    CAST(try_strptime(issue_d, '%b-%Y') AS DATE)                    AS issue_date,
    loan_status,
    purpose,
    TRY_CAST(dti AS DOUBLE)                                         AS dti,
    TRY_CAST(delinq_2yrs AS DOUBLE)                                 AS delinq_2yrs,
    CAST(try_strptime(earliest_cr_line, '%b-%Y') AS DATE)           AS earliest_cr_line,
    (TRY_CAST(fico_range_low AS DOUBLE) + TRY_CAST(fico_range_high AS DOUBLE)) / 2.0 AS fico_mid,
    TRY_CAST(inq_last_6mths AS DOUBLE)                              AS inq_last_6mths,
    TRY_CAST(open_acc AS DOUBLE)                                    AS open_acc,
    TRY_CAST(pub_rec AS DOUBLE)                                     AS pub_rec,
    TRY_CAST(revol_bal AS DOUBLE)                                   AS revol_bal,
    TRY_CAST(replace(revol_util, '%', '') AS DOUBLE)                AS revol_util,
    TRY_CAST(total_acc AS DOUBLE)                                   AS total_acc,
    TRY_CAST(mort_acc AS DOUBLE)                                    AS mort_acc,
    TRY_CAST(pub_rec_bankruptcies AS DOUBLE)                        AS pub_rec_bankruptcies,
    -- colonnes de RESULTAT (posterieures a l'octroi) : jamais utilisees comme features
    TRY_CAST(total_rec_prncp AS DOUBLE)                             AS total_rec_prncp,
    TRY_CAST(recoveries AS DOUBLE)                                  AS recoveries,
    TRY_CAST(out_prncp AS DOUBLE)                                   AS out_prncp,
    CAST(try_strptime(last_pymnt_d, '%b-%Y') AS DATE)               AS last_pymnt_date
FROM raw
WHERE issue_d IS NOT NULL AND loan_status IS NOT NULL;
