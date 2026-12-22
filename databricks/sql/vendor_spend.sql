-- Databricks SQL used on the gold layer; translated to BigQuery by docintel.lakehouse.sql_translate
SELECT date_format(month, 'yyyy-MM') AS month, region, sum(total_amount) AS spend
FROM finance.vendor_spend_gold
WHERE month >= add_months(current_date(), -6)
GROUP BY 1, 2
ORDER BY 1, 2;

SELECT vendor, nvl(region, 'UNKNOWN') AS region, count(*) AS invoices,
       percentile_approx(amount, 0.5) AS median_amount
FROM finance.invoices_silver
WHERE invoice_date BETWEEN '2026-01-01' AND '2026-06-30'
GROUP BY vendor, nvl(region, 'UNKNOWN');

SELECT invoice_id, datediff(current_date(), invoice_date) AS age_days,
       CASE WHEN amount > 100000 THEN 'large' ELSE 'standard' END AS band
FROM finance.invoices_silver
QUALIFY row_number() OVER (PARTITION BY vendor ORDER BY amount DESC) <= 3;

OPTIMIZE finance.invoices_silver ZORDER BY (vendor, invoice_date);

VACUUM finance.invoices_silver RETAIN 168 HOURS
