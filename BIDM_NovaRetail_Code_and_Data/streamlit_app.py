import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="NovaRetail BIDM Dashboard", layout="wide")

@st.cache_data
def load_data():
    conn = sqlite3.connect("novaretail_dw.db")
    query = """
        SELECT f.transaction_id, f.quantity, f.discount_pct, f.net_revenue,
               f.profit, f.shipping_days, f.is_returned,
               d.full_date, d.year, d.quarter, d.month, d.month_name,
               c.customer_id, c.segment, c.loyalty_tier,
               p.product_name, p.category, p.sub_category,
               r.region_name
        FROM fact_sales f
        JOIN dim_date d ON f.date_key = d.date_key
        JOIN dim_customer c ON f.customer_key = c.customer_key
        JOIN dim_product p ON f.product_key = p.product_key
        JOIN dim_region r ON f.region_key = r.region_key
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    df["full_date"] = pd.to_datetime(df["full_date"])
    return df

df = load_data()

st.title("NovaRetail — Business Intelligence & Data Mining Dashboard")
st.caption("Connected to Star Schema Data Warehouse (novaretail_dw.db)")

# Sidebar Filters
st.sidebar.header("Dynamic Filters")
years = st.sidebar.multiselect("Year", sorted(df["year"].unique()), default=sorted(df["year"].unique()))
regions = st.sidebar.multiselect("Region", sorted(df["region_name"].unique()), default=sorted(df["region_name"].unique()))
categories = st.sidebar.multiselect("Category", sorted(df["category"].unique()), default=sorted(df["category"].unique()))
segments = st.sidebar.multiselect("Customer Segment", sorted(df["segment"].unique()), default=sorted(df["segment"].unique()))

filtered = df[
    df["year"].isin(years) &
    df["region_name"].isin(regions) &
    df["category"].isin(categories) &
    df["segment"].isin(segments)
]

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
total_rev = filtered["net_revenue"].sum()
total_prof = filtered["profit"].sum()
margin = (total_prof / total_rev * 100) if total_rev > 0 else 0
ret_rate = filtered["is_returned"].mean() * 100 if len(filtered) > 0 else 0

k1.metric("Net Revenue (EGP)", f"{total_rev:,.0f}")
k2.metric("Total Profit (EGP)", f"{total_prof:,.0f}")
k3.metric("Profit Margin", f"{margin:.1f}%")
k4.metric("Total Orders", f"{len(filtered):,}")
k5.metric("Return Rate", f"{ret_rate:.1f}%")

tab1, tab2 = st.tabs(["Executive Overview", "OLAP & Return Risk Explorer"])

with tab1:
    c1, c2 = st.columns(2)
    monthly = filtered.groupby(["year", "month", "month_name"], as_index=False)["net_revenue"].sum().sort_values(["year", "month"])
    monthly["period"] = monthly["year"].astype(str) + "-" + monthly["month"].astype(str).str.zfill(2)
    fig_trend = px.line(monthly, x="period", y="net_revenue", title="Monthly Net Revenue Trend", markers=True)
    c1.plotly_chart(fig_trend, use_container_width=True)

    cat_df = filtered.groupby("category", as_index=False)[["net_revenue", "profit"]].sum().sort_values("profit", ascending=True)
    fig_cat = px.bar(cat_df, x="profit", y="category", orientation="h", title="Profit by Product Category", color="net_revenue")
    c2.plotly_chart(fig_cat, use_container_width=True)

    c3, c4 = st.columns(2)
    reg_df = filtered.groupby("region_name", as_index=False)["net_revenue"].sum()
    fig_reg = px.pie(reg_df, names="region_name", values="net_revenue", title="Revenue Share by Region", hole=0.4)
    c3.plotly_chart(fig_reg, use_container_width=True)

    disc_df = filtered.groupby("discount_pct", as_index=False)["is_returned"].mean()
    disc_df["return_pct"] = disc_df["is_returned"] * 100
    fig_disc = px.bar(disc_df, x="discount_pct", y="return_pct", title="Return Rate (%) by Discount Tier")
    c4.plotly_chart(fig_disc, use_container_width=True)

with tab2:
    st.subheader("Dynamic OLAP Pivot Explorer")
    row_dim = st.selectbox("Row Dimension", ["category", "sub_category", "region_name", "segment", "loyalty_tier"])
    col_dim = st.selectbox("Column Dimension", ["region_name", "quarter", "year", "segment"])
    metric = st.selectbox("Metric", ["net_revenue", "profit", "quantity", "is_returned"])
    agg = "mean" if metric == "is_returned" else "sum"
    pivot_tbl = pd.pivot_table(filtered, values=metric, index=row_dim, columns=col_dim, aggfunc=agg, fill_value=0).round(2)
    st.dataframe(pivot_tbl, use_container_width=True)
