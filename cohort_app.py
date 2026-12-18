from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seed_data import generate_synthetic_data  # noqa: E402

st.set_page_config(page_title="Cohort Retention | Synthetic Portfolio", layout="wide")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate_synthetic_data()


def build_cohort_metrics(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cohort_data = customers.copy()
    cohort_data["cohort_month"] = pd.to_datetime(cohort_data["first_order_date"]).dt.to_period("M")
    cohort_sizes = cohort_data.groupby("cohort_month")["customer_id"].nunique()
    eligible_orders = orders.loc[~orders["refund_flag"]].merge(
        cohort_data[["customer_id", "cohort_month", "acquisition_channel"]],
        on="customer_id",
        how="inner",
        validate="many_to_one",
    )
    eligible_orders["order_month"] = pd.to_datetime(eligible_orders["order_date"]).dt.to_period("M")
    eligible_orders["cohort_index"] = (
        eligible_orders["order_month"].map(lambda month: month.ordinal)
        - eligible_orders["cohort_month"].map(lambda month: month.ordinal)
    )
    activity = eligible_orders.groupby(["cohort_month", "cohort_index"])["customer_id"].nunique()
    channel_activity = eligible_orders.groupby(
        ["acquisition_channel", "cohort_month", "cohort_index"]
    )["customer_id"].nunique()
    max_index = int(
        (pd.to_datetime(orders["order_date"]).dt.to_period("M").max().ordinal - cohort_sizes.index.min().ordinal)
    )
    max_index = max(0, max_index)
    latest_order_month = pd.to_datetime(orders["order_date"]).dt.to_period("M").max()

    retention = pd.DataFrame(
        np.nan,
        index=cohort_sizes.index,
        columns=range(max_index + 1),
        dtype=float,
    )
    customer_counts = pd.DataFrame(
        np.nan,
        index=cohort_sizes.index,
        columns=range(max_index + 1),
        dtype=float,
    )
    for cohort_month, size in cohort_sizes.items():
        for index in range(max_index + 1):
            if cohort_month + index > latest_order_month:
                break
            count = int(activity.get((cohort_month, index), 0))
            customer_counts.loc[cohort_month, index] = count
            retention.loc[cohort_month, index] = count / size

    summary_rows: list[dict[str, object]] = []
    for (cohort_month, channel), segment_customers in cohort_data.groupby(
        ["cohort_month", "acquisition_channel"]
    ):
        segment_ids = set(segment_customers["customer_id"])
        size = len(segment_ids)
        cohort_activity = eligible_orders.loc[
            (eligible_orders["cohort_month"] == cohort_month)
            & (eligible_orders["customer_id"].isin(segment_ids))
        ]
        returning = int(
            cohort_activity.loc[cohort_activity["cohort_index"] > 0, "customer_id"].nunique()
        )
        total_revenue = float(cohort_activity["revenue"].sum())
        summary_rows.append(
            {
                "Cohort month": str(cohort_month),
                "Acquisition channel": str(channel),
                "Customers": size,
                "Returning customers": returning,
                "M1 retention": int(channel_activity.get((channel, cohort_month, 1), 0)) / size,
                "Cumulative ARPU": total_revenue / size,
            }
        )
    summary = pd.DataFrame(summary_rows)

    channel_retention = pd.DataFrame(
        np.nan,
        index=sorted(cohort_data["acquisition_channel"].unique()),
        columns=range(max_index + 1),
        dtype=float,
    )
    for channel in channel_retention.index:
        channel_cohorts = cohort_data.loc[
            cohort_data["acquisition_channel"] == channel
        ].groupby("cohort_month")["customer_id"].nunique()
        for index in range(max_index + 1):
            eligible_cohorts = [
                month
                for month in channel_cohorts.index
                if month + index <= latest_order_month
            ]
            denominator = sum(int(channel_cohorts.loc[month]) for month in eligible_cohorts)
            numerator = sum(
                int(channel_activity.get((channel, month, index), 0))
                for month in eligible_cohorts
            )
            if denominator:
                channel_retention.loc[channel, index] = numerator / denominator

    return retention, customer_counts, summary, channel_retention


def contrast_text_color(rgba: tuple[float, float, float, float]) -> str:
    rgb = np.asarray(rgba[:3])
    linear_rgb = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )
    luminance = float(np.dot(linear_rgb, [0.2126, 0.7152, 0.0722]))
    black_contrast = (luminance + 0.05) / 0.05
    white_contrast = 1.05 / (luminance + 0.05)
    return "black" if black_contrast >= white_contrast else "white"


customers, orders = load_data()
retention, customer_counts, summary, channel_retention = build_cohort_metrics(
    customers, orders
)

st.title("Cohort Retention Analysis")
st.caption(
    "This dashboard uses synthetic e-commerce order data to demonstrate cohort retention "
    "analysis, no real customer data is included."
)
st.info(
    "**Definitions:** Cohort Month is the customer's first-order month (Cohort 0). "
    "Cohort Index is Order Month minus Cohort Month. Fully refunded orders are excluded "
    "from retention, returning-customer, and revenue calculations."
)

with st.sidebar:
    st.header("Display options")
    show_small_cells = st.toggle(
        "Show cells with fewer than 30 customers",
        value=False,
        help="When off, cohort cells with fewer than 30 active customers are hidden.",
    )

valid_orders = orders.loc[~orders["refund_flag"]]
total_customers = customers["customer_id"].nunique()
returning_count = int(summary["Returning customers"].sum())
cumulative_arpu_value = float(valid_orders["revenue"].sum() / total_customers)
col1, col2, col3 = st.columns(3)
col1.metric("Customers in cohorts", f"{total_customers:,}")
col2.metric("Returning customers", f"{returning_count:,}")
col3.metric("Cumulative ARPU (demo units)", f"{cumulative_arpu_value:,.2f}")

st.subheader("Cohort retention heatmap")
st.caption(
    "Each cell shows the share of the cohort with at least one non-refunded order "
    "in that cohort month. Cell counts are distinct active customers."
)
display_retention = retention.copy()
if not show_small_cells:
    display_retention = display_retention.mask(customer_counts < 30)

fig, ax = plt.subplots(
    figsize=(min(18, max(9, len(display_retention.columns) * 0.62)), max(5, len(display_retention) * 0.34))
)
cmap = plt.colormaps["Blues"].copy()
cmap.set_bad("#f2f4f7")
image = ax.imshow(
    np.ma.masked_invalid(display_retention.to_numpy()),
    aspect="auto",
    interpolation="nearest",
    cmap=cmap,
    vmin=0,
    vmax=1,
)
ax.set_yticks(range(len(display_retention.index)))
ax.set_yticklabels([str(month) for month in display_retention.index])
ax.set_xticks(range(len(display_retention.columns)))
ax.set_xticklabels([f"M{index}" for index in display_retention.columns])
ax.set_xlabel("Months since first order")
ax.set_ylabel("Cohort month")
for row in range(len(display_retention.index)):
    for column in range(len(display_retention.columns)):
        value = display_retention.iloc[row, column]
        count = customer_counts.iloc[row, column]
        if pd.isna(value) or pd.isna(count):
            continue
        text_color = contrast_text_color(cmap(float(value)))
        ax.text(
            column,
            row,
            f"{value:.0%}\n(n={int(count)})",
            ha="center",
            va="center",
            fontsize=7,
            color=text_color,
        )
fig.colorbar(image, ax=ax, label="Retention rate", fraction=0.025, pad=0.02)
fig.tight_layout()
st.pyplot(fig, width="stretch")
plt.close(fig)
if not show_small_cells:
    st.caption("Cells with fewer than 30 active customers are hidden; enable the sidebar toggle to show them.")

st.subheader("Retention by acquisition channel")
fig, ax = plt.subplots(figsize=(10, 4.5))
for channel, values in channel_retention.iterrows():
    ax.plot(
        list(values.index),
        values.to_numpy(),
        marker="o",
        linewidth=2,
        markersize=4,
        label=channel,
    )
ax.set_xlabel("Months since first order")
ax.set_ylabel("Weighted customer retention")
ax.set_ylim(0, 1.02)
ax.set_xticks(list(channel_retention.columns))
ax.set_xticklabels([f"M{index}" for index in channel_retention.columns])
ax.grid(axis="y", alpha=0.25)
ax.legend(ncol=2, frameon=False)
fig.tight_layout()
st.pyplot(fig, width="stretch")
plt.close(fig)

st.subheader("Cohort summary")
st.dataframe(
    summary.style.format(
        {"M1 retention": "{:.1%}", "Cumulative ARPU": "{:,.2f}"}
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    "Cumulative ARPU is non-refunded revenue per customer acquired in that cohort, "
    "through the latest available synthetic transaction."
)
