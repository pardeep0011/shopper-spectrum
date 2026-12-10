"""Data and modelling logic for Shopper Spectrum."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = {
    "order_id", "customer_id", "date", "sku", "category", "product_name",
    "qty", "price", "disc", "tax", "total", "pay", "country", "status",
}
SEGMENT_DESCRIPTIONS = {
    "High-Value": "Recent customers with comparatively high recorded spend. The dataset does not contain repeat purchases, so this is a one-order value profile.",
    "Regular": "Customers with comparatively recent activity and mid-range recorded spend. Repeat buying cannot be established from this dataset.",
    "Occasional": "Customers with lower recorded spend or less recent activity. This is a descriptive segment, not a prediction of future behavior.",
    "At-Risk": "Customers whose only recorded order is relatively old. A single order cannot establish churn or customer lifetime behavior.",
}


def load_transactions(source: str | Path | object) -> pd.DataFrame:
    """Load and validate the supplied Shopper Spectrum transaction schema."""
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        frame = pd.read_csv(source)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ("qty", "price", "disc", "tax", "total"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("order_id", "customer_id", "sku", "category", "product_name", "pay", "country", "status"):
        df[col] = df[col].astype("string").str.strip()

    df = df.dropna(subset=["order_id", "customer_id", "date", "sku", "product_name", "qty", "price", "total"])
    df = df[(df["qty"] > 0) & (df["price"] > 0) & (df["total"] >= 0)]
    df["status"] = df["status"].str.upper()
    df["category"] = df["category"].fillna("Uncategorised")
    df["country"] = df["country"].fillna("Unknown")
    df["pay"] = df["pay"].fillna("Unknown")
    return df.reset_index(drop=True)


def sales_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude returned orders from recognized sales while retaining them in the source."""
    return df[df["status"] != "RETURNED"].copy()


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Build customer-level RFM from non-returned orders."""
    sales = sales_transactions(df)
    if sales.empty:
        raise ValueError("No non-returned transactions are available for RFM analysis.")
    snapshot = sales["date"].max() + pd.Timedelta(days=1)
    rfm = sales.groupby("customer_id", observed=True).agg(
        last_purchase=("date", "max"),
        frequency=("order_id", "nunique"),
        monetary=("total", "sum"),
        order_count=("order_id", "nunique"),
    )
    rfm["recency"] = (snapshot - rfm["last_purchase"]).dt.days.clip(lower=0)
    return rfm.reset_index()


def segment_customers(rfm: pd.DataFrame, n_clusters: int = 4) -> tuple[pd.DataFrame, dict]:
    """Fit a reproducible KMeans model and assign business-readable labels."""
    result = rfm.copy()
    features = result[["recency", "frequency", "monetary"]].astype(float).copy()
    features["recency"] = np.log1p(features["recency"])
    features["frequency"] = np.log1p(features["frequency"])
    features["monetary"] = np.log1p(features["monetary"].clip(lower=0))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    unique_rows = np.unique(np.round(scaled, 10), axis=0)
    k = max(1, min(int(n_clusters), len(unique_rows), len(result)))
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    result["cluster"] = model.fit_predict(scaled)

    profiles = result.groupby("cluster").agg(
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
        customers=("customer_id", "nunique"),
    )
    # Frequency is constant in this dataset; labels therefore rely on observed recency and spend.
    recency_rank = profiles["avg_recency"].rank(pct=True, ascending=False)
    spend_rank = profiles["avg_monetary"].rank(pct=True)
    profiles["value_index"] = (recency_rank + spend_rank) / 2
    ordered = profiles.sort_values("value_index", ascending=False).index.tolist()
    labels = ["High-Value", "Regular", "Occasional", "At-Risk"]
    mapping = {cluster: labels[min(i, len(labels) - 1)] for i, cluster in enumerate(ordered)}
    result["segment"] = result["cluster"].map(mapping)
    metadata = {
        "model": model,
        "scaler": scaler,
        "cluster_profiles": profiles.reset_index(),
        "cluster_mapping": mapping,
        "n_clusters": k,
    }
    return result, metadata


def product_catalog(df: pd.DataFrame) -> pd.DataFrame:
    sales = sales_transactions(df)
    catalog = sales.groupby(["sku", "product_name"], as_index=False).agg(
        category=("category", "first"),
        median_price=("price", "median"),
        units_sold=("qty", "sum"),
        orders=("order_id", "nunique"),
        revenue=("total", "sum"),
    )
    return catalog.sort_values(["product_name", "sku"]).reset_index(drop=True)


def recommend_products(df: pd.DataFrame, product_name: str, top_n: int = 5) -> tuple[str | None, pd.DataFrame]:
    """Recommend nearest products by category and price; no co-purchase signal exists in this dataset."""
    catalog = product_catalog(df)
    query = str(product_name or "").strip().casefold()
    if not query or catalog.empty:
        return None, catalog.iloc[0:0].copy()
    exact = catalog[catalog["product_name"].str.casefold() == query]
    partial = catalog[catalog["product_name"].str.casefold().str.contains(query, regex=False)]
    match = exact.iloc[0] if not exact.empty else (partial.iloc[0] if not partial.empty else None)
    if match is None:
        return None, catalog.iloc[0:0].copy()
    candidates = catalog[catalog["sku"] != match["sku"]].copy()
    if candidates.empty:
        return str(match["product_name"]), candidates
    scale = max(float(catalog["median_price"].median()), 1.0)
    candidates["category_match"] = (candidates["category"] == match["category"]).astype(int)
    candidates["price_distance"] = (candidates["median_price"] - float(match["median_price"])).abs() / scale
    candidates["similarity"] = (
        0.65 * candidates["category_match"] + 0.35 * np.exp(-candidates["price_distance"])
    ).clip(0, 1)
    candidates = candidates.sort_values(
        ["similarity", "orders", "product_name"], ascending=[False, False, True]
    ).head(top_n)
    return str(match["product_name"]), candidates.reset_index(drop=True)


def dataset_summary(df: pd.DataFrame) -> dict:
    sales = sales_transactions(df)
    return {
        "rows": int(len(df)),
        "orders": int(df["order_id"].nunique()),
        "customers": int(df["customer_id"].nunique()),
        "products": int(df["sku"].nunique()),
        "countries": int(df["country"].nunique()),
        "revenue": float(sales["total"].sum()),
        "returned_orders": int(df.loc[df["status"] == "RETURNED", "order_id"].nunique()),
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "repeat_customers": int((sales.groupby("customer_id")["order_id"].nunique() > 1).sum()),
        "multi_product_orders": int((sales.groupby("order_id")["sku"].nunique() > 1).sum()),
    }
