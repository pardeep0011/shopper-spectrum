"""Shopper Spectrum: interactive e-commerce analytics."""
from pathlib import Path

import pandas as pd
import streamlit as st

from shopper_spectrum import (
    SEGMENT_DESCRIPTIONS,
    build_rfm,
    dataset_summary,
    load_transactions,
    product_catalog,
    recommend_products,
    sales_transactions,
    segment_customers,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data" / "shopper_spectrum.csv.xz"

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #0b1020; color: #e8edf7; }
    [data-testid="stSidebar"] { background: #10182b; border-right: 1px solid #24314b; }
    [data-testid="stMetric"] { background: #131e33; border: 1px solid #263653; padding: 18px; border-radius: 14px; }
    [data-testid="stMetricLabel"] { color: #9aabc5; }
    [data-testid="stMetricValue"] { color: #f4f7ff; font-family: 'Manrope', sans-serif; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif; letter-spacing: -0.03em; }
    h1 { color: #f5f7ff; font-weight: 800; }
    .hero { padding: 28px 30px; border: 1px solid #2a3c5c; border-radius: 18px;
            background: linear-gradient(120deg,#172644,#142039 58%,#1b2944); margin-bottom: 22px; }
    .eyebrow { color: #82aaff; text-transform: uppercase; letter-spacing: .14em; font-size: 11px; font-weight: 700; }
    .muted { color: #9aabc5; }
    .pill { display:inline-block; padding:5px 10px; border-radius:99px; background:#203657; color:#b9d4ff; font-size:12px; }
    div[data-testid="stDataFrame"] { border: 1px solid #263653; border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading and validating transaction data...")
def load_default_data():
    return load_transactions(DEFAULT_DATA)


@st.cache_data(show_spinner="Processing uploaded transactions...")
def load_uploaded_data(file_bytes: bytes):
    from io import BytesIO
    return load_transactions(BytesIO(file_bytes))


def money(value):
    return f"${value:,.2f}"


st.sidebar.markdown("## 🛍️ Shopper Spectrum")
st.sidebar.caption("E-commerce intelligence workspace")
page = st.sidebar.radio(
    "WORKSPACE",
    ["Overview", "Sales analytics", "Customer segments", "Product discovery", "Data quality"],
    label_visibility="visible",
)
st.sidebar.markdown("---")
uploaded = st.sidebar.file_uploader("Use another CSV", type=["csv"], help="Upload a CSV with the same 14-column transaction schema.")
try:
    if uploaded is not None:
        df = load_uploaded_data(uploaded.getvalue())
        source_label = uploaded.name
    else:
        df = load_default_data()
        source_label = "Bundled benchmark dataset"
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.stop()

summary = dataset_summary(df)
sales = sales_transactions(df)
st.sidebar.caption(f"Data source: {source_label}")
st.sidebar.caption(f"{summary['rows']:,} valid rows · {summary['date_min']:%d %b %Y} to {summary['date_max']:%d %b %Y}")

if page == "Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Retail intelligence / 2024 benchmark</div>
          <h1 style="font-size:38px;margin:8px 0 6px;">Understand every order.<br>See the bigger picture.</h1>
          <p class="muted" style="font-size:16px;max-width:760px;margin:0;">
            A data-led workspace for sales performance, customer value profiles and product discovery.
            Built directly around the transaction data included with this project.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Net sales", money(summary["revenue"]))
    c2.metric("Orders", f"{summary['orders']:,}")
    c3.metric("Customers", f"{summary['customers']:,}")
    c4.metric("Products", f"{summary['products']:,}")
    st.markdown("### Performance snapshot")
    left, right = st.columns([1.25, 1])
    with left:
        monthly = sales.assign(month=sales["date"].dt.to_period("M").astype(str)).groupby("month")["total"].sum()
        st.markdown("#### Monthly net sales")
        st.line_chart(monthly, use_container_width=True)
    with right:
        st.markdown("#### Order status")
        st.bar_chart(df["status"].value_counts(), use_container_width=True)
    st.markdown("### What the dataset tells us")
    a, b, c = st.columns(3)
    a.metric("Countries", summary["countries"])
    b.metric("Returned orders", f"{summary['returned_orders']:,}")
    c.metric("Repeat customers", f"{summary['repeat_customers']:,}")
    st.info(
        "This benchmark contains one order per customer and one product per order. "
        "Customer segments are therefore one-order value/recency profiles, not validated lifetime-value or churn predictions. "
        "Product discovery uses catalog similarity, not co-purchase collaborative filtering."
    )

elif page == "Sales analytics":
    st.title("Sales analytics")
    st.caption("Explore recognized sales. Returned orders remain visible in status and quality views but are excluded from net sales.")
    min_date, max_date = sales["date"].min().date(), sales["date"].max().date()
    date_range = st.date_input("Order date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        filtered = sales[sales["date"].dt.date.between(date_range[0], date_range[1])]
    else:
        filtered = sales.copy()
    countries = sorted(filtered["country"].dropna().unique().tolist())
    chosen = st.multiselect("Countries", countries, default=countries)
    filtered = filtered[filtered["country"].isin(chosen)]
    p1, p2, p3 = st.columns(3)
    p1.metric("Net sales", money(filtered["total"].sum()))
    p2.metric("Orders", f"{filtered['order_id'].nunique():,}")
    p3.metric("Units sold", f"{filtered['qty'].sum():,.0f}")
    x, y = st.columns(2)
    with x:
        st.markdown("#### Revenue by country")
        st.bar_chart(filtered.groupby("country")["total"].sum().sort_values(ascending=False))
    with y:
        st.markdown("#### Revenue by product")
        st.bar_chart(filtered.groupby("product_name")["total"].sum().sort_values(ascending=False))
    st.markdown("#### Payment methods")
    st.bar_chart(filtered["pay"].value_counts())
    st.markdown("#### Transaction records")
    st.dataframe(filtered.sort_values("date", ascending=False), use_container_width=True, hide_index=True)

elif page == "Customer segments":
    st.title("Customer segments")
    st.caption("RFM means Recency, Frequency and Monetary value. The model is fitted from the selected dataset at runtime.")
    rfm = build_rfm(df)
    segmented, metadata = segment_customers(rfm)
    counts = segmented["segment"].value_counts().reindex(["High-Value", "Regular", "Occasional", "At-Risk"]).dropna()
    m1, m2, m3 = st.columns(3)
    m1.metric("Customers analysed", f"{len(segmented):,}")
    m2.metric("Clusters fitted", metadata["n_clusters"])
    m3.metric("Repeat buyers in source", f"{summary['repeat_customers']:,}")
    st.markdown("#### Segment distribution")
    st.bar_chart(counts)
    profile = segmented.groupby("segment").agg(
        Customers=("customer_id", "nunique"),
        **{"Avg. recency (days)": ("recency", "mean"), "Avg. frequency": ("frequency", "mean"), "Avg. spend": ("monetary", "mean")}
    ).reindex(["High-Value", "Regular", "Occasional", "At-Risk"]).dropna()
    st.dataframe(profile.style.format({"Avg. recency (days)": "{:.1f}", "Avg. frequency": "{:.2f}", "Avg. spend": "${:,.2f}"}), use_container_width=True)
    st.markdown("#### Segment interpretation")
    cols = st.columns(2)
    for i, name in enumerate(["High-Value", "Regular", "Occasional", "At-Risk"]):
        if name in counts.index:
            with cols[i % 2]:
                st.markdown(f"**{name}**")
                st.write(SEGMENT_DESCRIPTIONS[name])
    st.warning(
        "Frequency is one for every customer in this file. Consequently, the clustering separates customers mainly by recency and spend. "
        "Do not interpret these labels as repeat-purchase behavior or churn probabilities."
    )
    with st.expander("Inspect customer-level RFM output"):
        st.dataframe(segmented.sort_values(["segment", "monetary"], ascending=[True, False]), use_container_width=True, hide_index=True)
        st.download_button("Download RFM segments", segmented.to_csv(index=False).encode("utf-8"), "rfm_segments.csv", "text/csv")

elif page == "Product discovery":
    st.title("Product discovery")
    st.caption("Find products with a similar category and price profile.")
    catalog = product_catalog(df)
    query = st.selectbox("Choose a product", catalog["product_name"].tolist())
    if st.button("Find similar products", type="primary"):
        matched, recommendations = recommend_products(df, query, top_n=5)
        if matched is None or recommendations.empty:
            st.warning("No similar products were found.")
        else:
            st.markdown(f"#### Alternatives to {matched}")
            st.dataframe(
                recommendations[["product_name", "category", "median_price", "units_sold", "similarity"]].rename(
                    columns={"product_name": "Product", "category": "Category", "median_price": "Median price", "units_sold": "Units sold", "similarity": "Similarity score"}
                ).style.format({"Median price": "${:,.2f}", "Similarity score": "{:.0%}"}),
                use_container_width=True,
                hide_index=True,
            )
    st.markdown("#### Product catalog")
    st.dataframe(catalog, use_container_width=True, hide_index=True)
    st.info("Similarity is a transparent category-and-price heuristic. The source has no multi-item baskets, so collaborative filtering would produce fabricated relationships.")

elif page == "Data quality":
    st.title("Data quality & assumptions")
    st.caption("Validation results for the active dataset.")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rows loaded", f"{summary['rows']:,}")
    q2.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    q3.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    q4.metric("Unique SKUs", f"{summary['products']:,}")
    checks = pd.DataFrame([
        ["Required schema", "14 expected columns", "Passed"],
        ["Missing values after validation", int(df.isna().sum().sum()), "Passed" if not df.isna().any().any() else "Review"],
        ["Duplicate rows", int(df.duplicated().sum()), "Passed" if not df.duplicated().any() else "Review"],
        ["Non-positive quantity/price", int(((df["qty"] <= 0) | (df["price"] <= 0)).sum()), "Passed"],
        ["Returned orders excluded from sales", summary["returned_orders"], "Applied"],
        ["Repeat customers", summary["repeat_customers"], "Limitation"],
        ["Orders with multiple products", summary["multi_product_orders"], "Limitation"],
    ], columns=["Check", "Result", "Status"])
    st.dataframe(checks, use_container_width=True, hide_index=True)
    st.markdown("#### Status breakdown")
    st.bar_chart(df["status"].value_counts())
    st.markdown("#### Dataset fields")
    st.dataframe(pd.DataFrame({"Column": df.columns, "Type": [str(t) for t in df.dtypes]}), use_container_width=True, hide_index=True)
    st.download_button("Download validated transactions", df.to_csv(index=False).encode("utf-8"), "validated_transactions.csv", "text/csv")
