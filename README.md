# Project 1 — Cohort Retention Analysis

A Streamlit dashboard using the shared synthetic customers and orders from `../seed_data.py`. The seeded business story is that Paid Social customers have faster repeat-purchase decay, while Organic and Referral cohorts are more stable.

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run project1_cohort_retention/app.py
```

## KPI definitions

- **Cohort Month:** the calendar month of the customer's `first_order_date`.
- **Cohort 0 / Order Month:** Cohort 0 is the first-order month; Order Month is the month of the transaction.
- **Cohort Index:** integer month difference, `Order Month - Cohort Month`.
- **Retention:** distinct customers with at least one eligible order in a cohort month divided by all customers in that cohort. Multiple orders by one customer in a month count once.
- **Fully refunded orders:** excluded from monthly activity, returning-customer counts, and revenue.
- **Returning customer:** a customer with at least one eligible order in a month after Cohort 0.
- **Cumulative ARPU:** cumulative non-refunded revenue per customer acquired in that cohort, through the latest transaction month.
- **Minimum sample size:** by default, heatmap cells with fewer than 30 distinct active customers are hidden. The sidebar toggle shows them for inspection. This is a display safeguard, not a statistical confidence interval.

Revenue and ARPU are in arbitrary synthetic demo units, not a real or specified currency. The channel line chart weights cohort-month observations by acquired customer count and includes only cohorts with an observed month at each index. Cohort dates and transaction dates are synthetic.

## Limitations

This is a descriptive teaching example, not a causal analysis. It does not model real payment latency, cross-device attribution, customer identity resolution, or regulatory compliance requirements. Refund treatment is simplified to a single full-refund flag; partial refunds and chargebacks are not modeled.
