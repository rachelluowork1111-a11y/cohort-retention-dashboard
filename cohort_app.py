import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

st.set_page_config(page_title="E-commerce Cohort Analysis", layout="wide")
st.title("E-Commerce Cohort Retention Analysis (Synthetic Dataset)")

np.random.seed(42)
n_customers = 800
start_date = datetime(2024, 1, 1)

customers = []
orders = []

for cid in range(1, n_customers + 1):
    first_day = start_date + timedelta(days=np.random.randint(0, 365))
    channel = np.random.choice(["Google", "Facebook", "TikTok", "Referral"])
    customers.append({"customer_id": cid, "first_order_date": first_day, "channel": channel})

    orders.append({
        "customer_id": cid,
        "order_date": first_day,
        "revenue": round(np.random.uniform(80, 500), 2)
    })
    repeat_count = np.random.poisson(1.2)
    for _ in range(repeat_count):
        gap_days = np.random.randint(30, 270)
        od = first_day + timedelta(days=gap_days)
        if od <= datetime(2024, 12, 31):
            orders.append({
                "customer_id": cid,
                "order_date": od,
                "revenue": round(np.random.uniform(50, 400), 2)
            })

df_cust = pd.DataFrame(customers)
df_order = pd.DataFrame(orders)

df_cust["cohort_month"] = df_cust["first_order_date"].dt.to_period("M")
df_order["order_month"] = df_order["order_date"].dt.to_period("M")

df = df_order.merge(df_cust[["customer_id", "cohort_month"]], on="customer_id")
df["cohort_index"] = (df["order_month"] - df["cohort_month"]).apply(lambda x: x.n)

cohort_sizes = df_cust.groupby("cohort_month")["customer_id"].nunique()
retention = df.groupby(["cohort_month", "cohort_index"])["customer_id"].nunique().unstack()
retention_rate = retention.div(cohort_sizes, axis=0)

st.subheader("Cohort Retention Heatmap")
fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(retention_rate, cmap="Blues")
ax.set_xticks(np.arange(retention_rate.shape[1]))
ax.set_xticklabels(retention_rate.columns)
ax.set_yticks(np.arange(retention_rate.shape[0]))
ax.set_yticklabels(retention_rate.index)
plt.colorbar(im, label="Retention Rate")
plt.title("Cohort Retention Rate")
plt.tight_layout()
st.pyplot(fig)

st.subheader("Retention Rate Table")
st.dataframe(retention_rate.round(3))

st.caption("Data note: Fully synthetic e-commerce data, no real customer records.")
