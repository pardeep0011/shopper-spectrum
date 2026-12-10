from pathlib import Path
from io import BytesIO
import pandas as pd
import streamlit as st
from shopper_spectrum import *

st.set_page_config(page_title="Shopper Spectrum",page_icon="🛍️",layout="wide")
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"shopper_spectrum.csv.xz"
st.title("Shopper Spectrum")
st.caption("E-commerce sales intelligence, customer profiles and product discovery")
page=st.sidebar.radio("Workspace",["Overview","Sales analytics","Customer segments","Product discovery","Data quality"])
upload=st.sidebar.file_uploader("Upload transaction CSV",type=["csv"])
try:
    if upload:
        df=load_transactions(BytesIO(upload.getvalue()))
        source=upload.name
    elif DATA.exists():
        df=load_transactions(DATA)
        source="Bundled benchmark"
    else:
        st.warning("Upload the supplied transaction CSV to start. The expected schema has 14 columns.")
        st.stop()
except Exception as error:
    st.error("Could not load dataset: "+str(error))
    st.stop()

summary=dataset_summary(df)
sales=sales_transactions(df)
st.sidebar.caption(source+" · "+str(summary["rows"])+" valid rows")
money=lambda n:"$"+format(n,",.2f")

if page=="Overview":
    st.header("Understand every order. See the bigger picture.")
    a,b,c,d=st.columns(4)
    a.metric("Net sales",money(summary["revenue"]))
    b.metric("Orders",format(summary["orders"],","))
    c.metric("Customers",format(summary["customers"],","))
    d.metric("Products",summary["products"])
    x,y=st.columns(2)
    with x:
        st.subheader("Monthly net sales")
        st.line_chart(sales.assign(month=sales.date.dt.to_period("M").astype(str)).groupby("month").total.sum())
    with y:
        st.subheader("Order status")
        st.bar_chart(df.status.value_counts())
    st.info("This dataset has "+str(summary["repeat_customers"])+" repeat customers and "+str(summary["multi_product_orders"])+" multi-product orders. RFM is a one-order profile; product recommendations use catalog similarity, not collaborative filtering.")

elif page=="Sales analytics":
    st.header("Sales analytics")
    lo,hi=sales.date.min().date(),sales.date.max().date()
    dates=st.date_input("Date range",(lo,hi),min_value=lo,max_value=hi)
    view=sales[sales.date.dt.date.between(dates[0],dates[1])] if isinstance(dates,tuple) and len(dates)==2 else sales
    options=sorted(view.country.unique())
    countries=st.multiselect("Countries",options,default=options)
    view=view[view.country.isin(countries)]
    a,b,c=st.columns(3)
    a.metric("Net sales",money(view.total.sum()))
    b.metric("Orders",view.order_id.nunique())
    c.metric("Units sold",int(view.qty.sum()))
    x,y=st.columns(2)
    with x: st.subheader("Revenue by country"); st.bar_chart(view.groupby("country").total.sum().sort_values(ascending=False))
    with y: st.subheader("Revenue by product"); st.bar_chart(view.groupby("product_name").total.sum().sort_values(ascending=False))
    st.subheader("Payment methods"); st.bar_chart(view.pay.value_counts())
    st.dataframe(view,use_container_width=True,hide_index=True)

elif page=="Customer segments":
    st.header("Customer segments")
    segmented,meta=segment_customers(build_rfm(df))
    st.bar_chart(segmented.segment.value_counts())
    st.dataframe(segmented.groupby("segment").agg(customers=("customer_id","nunique"),avg_recency=("recency","mean"),avg_frequency=("frequency","mean"),avg_spend=("monetary","mean")),use_container_width=True)
    st.warning("Every customer has one recorded order. Frequency is therefore constant; clusters mainly reflect recency and spend. These are not churn or lifetime-value predictions.")
    st.download_button("Download RFM results",segmented.to_csv(index=False).encode(),"rfm_segments.csv","text/csv")

elif page=="Product discovery":
    st.header("Product discovery")
    catalog=product_catalog(df)
    selected=st.selectbox("Select a product",catalog.product_name.tolist())
    if st.button("Find similar products",type="primary"):
        name,recs=recommend_products(df,selected)
        if recs.empty: st.warning("No alternatives found.")
        else: st.dataframe(recs[["product_name","category","median_price","units_sold","similarity"]],use_container_width=True,hide_index=True)
    st.dataframe(catalog,use_container_width=True,hide_index=True)
    st.info("Similarity is based on category and price. The source has no multi-item baskets, so collaborative filtering cannot be estimated.")

else:
    st.header("Data quality")
    a,b,c,d=st.columns(4)
    a.metric("Rows",summary["rows"])
    b.metric("Missing values",int(df.isna().sum().sum()))
    c.metric("Duplicates",int(df.duplicated().sum()))
    d.metric("Unique SKUs",summary["products"])
    st.write("Returned orders excluded from net sales:",summary["returned_orders"])
    st.write("Repeat customers:",summary["repeat_customers"])
    st.write("Multi-product orders:",summary["multi_product_orders"])
    st.bar_chart(df.status.value_counts())
    st.download_button("Download validated CSV",df.to_csv(index=False).encode(),"validated_transactions.csv","text/csv")
