"""Validated analytics logic for Shopper Spectrum."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

REQUIRED = {"order_id","customer_id","date","sku","category","product_name","qty","price","disc","tax","total","pay","country","status"}
SEGMENT_DESCRIPTIONS = {
 "High-Value":"Recent customers with comparatively high recorded spend. This is a one-order profile, not lifetime value.",
 "Regular":"Customers with comparatively recent activity and mid-range recorded spend. Repeat buying is not observable here.",
 "Occasional":"Customers with lower recorded spend or less recent activity. This is descriptive, not predictive.",
 "At-Risk":"Customers whose only recorded order is relatively old. One order cannot establish churn."
}

def load_transactions(source):
    frame = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = sorted(REQUIRED - set(frame.columns))
    if missing: raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("qty","price","disc","tax","total"): df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("order_id","customer_id","sku","category","product_name","pay","country","status"):
        df[c] = df[c].astype("string").str.strip()
    df = df.dropna(subset=["order_id","customer_id","date","sku","product_name","qty","price","total"])
    df = df[(df.qty > 0) & (df.price > 0) & (df.total >= 0)].copy()
    df["status"] = df.status.str.upper()
    for c in ("category","country","pay"): df[c] = df[c].fillna("Unknown")
    return df.reset_index(drop=True)

def sales_transactions(df):
    return df[df.status != "RETURNED"].copy()

def build_rfm(df):
    sales = sales_transactions(df)
    if sales.empty: raise ValueError("No non-returned transactions are available.")
    snap = sales.date.max() + pd.Timedelta(days=1)
    rfm = sales.groupby("customer_id", observed=True).agg(
        last_purchase=("date","max"), frequency=("order_id","nunique"),
        monetary=("total","sum"), order_count=("order_id","nunique"))
    rfm["recency"] = (snap - rfm.last_purchase).dt.days.clip(lower=0)
    return rfm.reset_index()

def segment_customers(rfm, n_clusters=4):
    out = rfm.copy()
    x = out[["recency","frequency","monetary"]].astype(float)
    x["recency"] = np.log1p(x.recency)
    x["frequency"] = np.log1p(x.frequency)
    x["monetary"] = np.log1p(x.monetary.clip(lower=0))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x)
    k = max(1, min(int(n_clusters), len(np.unique(np.round(scaled,10), axis=0)), len(out)))
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    out["cluster"] = model.fit_predict(scaled)
    p = out.groupby("cluster").agg(avg_recency=("recency","mean"),avg_frequency=("frequency","mean"),avg_monetary=("monetary","mean"),customers=("customer_id","nunique"))
    p["value_index"] = (p.avg_recency.rank(pct=True, ascending=False) + p.avg_monetary.rank(pct=True)) / 2
    labels = ["High-Value","Regular","Occasional","At-Risk"]
    mapping = {cluster: labels[min(i,3)] for i,cluster in enumerate(p.sort_values("value_index",ascending=False).index)}
    out["segment"] = out.cluster.map(mapping)
    return out, {"model":model,"scaler":scaler,"cluster_profiles":p.reset_index(),"cluster_mapping":mapping,"n_clusters":k}

def product_catalog(df):
    sales = sales_transactions(df)
    return sales.groupby(["sku","product_name"],as_index=False).agg(
        category=("category","first"),median_price=("price","median"),
        units_sold=("qty","sum"),orders=("order_id","nunique"),revenue=("total","sum")
    ).sort_values(["product_name","sku"]).reset_index(drop=True)

def recommend_products(df, product_name, top_n=5):
    cat = product_catalog(df); q = str(product_name or "").strip().casefold()
    empty = cat.iloc[0:0].copy()
    if not q or cat.empty: return None, empty
    exact = cat[cat.product_name.str.casefold() == q]
    partial = cat[cat.product_name.str.casefold().str.contains(q,regex=False)]
    match = exact.iloc[0] if not exact.empty else (partial.iloc[0] if not partial.empty else None)
    if match is None: return None, empty
    candidates = cat[cat.sku != match.sku].copy()
    if candidates.empty: return str(match.product_name), candidates
    scale = max(float(cat.median_price.median()),1.0)
    candidates["category_match"] = (candidates.category == match.category).astype(int)
    candidates["price_distance"] = (candidates.median_price-float(match.median_price)).abs()/scale
    candidates["similarity"] = (0.65*candidates.category_match+0.35*np.exp(-candidates.price_distance)).clip(0,1)
    candidates = candidates.sort_values(["similarity","orders","product_name"],ascending=[False,False,True]).head(top_n)
    return str(match.product_name), candidates.reset_index(drop=True)

def dataset_summary(df):
    sales = sales_transactions(df)
    return {"rows":len(df),"orders":df.order_id.nunique(),"customers":df.customer_id.nunique(),
      "products":df.sku.nunique(),"countries":df.country.nunique(),"revenue":float(sales.total.sum()),
      "returned_orders":df.loc[df.status=="RETURNED","order_id"].nunique(),
      "date_min":df.date.min(),"date_max":df.date.max(),
      "repeat_customers":int((sales.groupby("customer_id").order_id.nunique()>1).sum()),
      "multi_product_orders":int((sales.groupby("order_id").sku.nunique()>1).sum())}
