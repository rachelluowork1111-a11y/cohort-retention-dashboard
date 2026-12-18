import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Cohort Retention Dashboard", layout="wide")

@st.cache_data
def generate_cohort_data():
    np.random.seed(42)
    cohort_months = pd.date_range(start="2024-01-01", end="2024-12-01", freq="MS")
    n_cohorts = len(cohort_months)
    max_lag = 9
    retention = np.zeros((n_cohorts, max_lag + 1))

    for i in range(n_cohorts):
        retention[i, 0] = 1.0
        for lag in range(1, max_lag + 1):
            if i + lag < n_cohorts:
                base = 0.35 - lag * 0.035
                retention[i, lag] = np.clip(base + np.random.normal(0, 0.04), 0, 1)
            else:
                retention[i, lag] = np.nan
    return cohort_months, retention_matrix

cohort_months, retention_matrix = generate_cohort_data()

# 標題與說明
st.title("E‑commerce Cohort Retention Analysis")
st.markdown("""
This dashboard analyzes repeat-purchase customer cohort retention using synthetic e-commerce data.
Each row = customer cohort (grouped by their first purchase month).
Each column = months after the first purchase.
Retention rate = percentage of customers coming back to buy again.
""")

# KPI 卡片
col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
avg_ret = np.nanmean(retention_matrix[:,1:])
with col_kpi1:
    st.metric("Total Cohorts", len(cohort_months))
with col_kpi2:
    st.metric("Average Retention (M1+)", f"{avg_ret:.1%}")
with col_kpi3:
    st.metric("Tracking Window", "0–9 months")

# 熱圖
st.subheader("Cohort Retention Heatmap")
fig, ax = plt.subplots(figsize=(9, 6))
im = ax.imshow(retention_matrix, cmap="Blues", vmin=0, vmax=1)

ax.set_yticks(np.arange(len(cohort_months)))
ax.set_yticklabels([d.strftime("%Y-%m") for d in cohort_months])
ax.set_xticks(np.arange(retention_matrix.shape[1]))
ax.set_xticklabels([f"M{m}" for m in range(retention_matrix.shape[1])])
ax.set_xlabel("Months Since First Purchase")
ax.set_ylabel("Cohort (First Purchase Month)")

for i in range(retention_matrix.shape[0]):
    for j in range(retention_matrix.shape[1]):
        val = retention_matrix[i, j]
        if not np.isnan(val):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)

cbar = ax.figure.colorbar(im, ax=ax)
cbar.set_label("Retention Rate")
plt.tight_layout()
st.pyplot(fig)

# 留存表格
st.subheader("Retention Rate Table")
df_ret = pd.DataFrame(
    retention_matrix,
    index=[d.strftime("%Y-%m") for d in cohort_months],
    columns=[f"M{m}" for m in range(retention_matrix.shape[1])]
)
st.dataframe(df_ret.style.format("{:.2f}"), use_container_width=False)
