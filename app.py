"""
🛒 Shopper Spectrum — Customer Segmentation and Product Recommendations
Streamlit application.

Run with:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import joblib
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    scaler = joblib.load(MODELS_DIR / "rfm_scaler.pkl")
    kmeans_model = joblib.load(MODELS_DIR / "kmeans_model.pkl")
    cluster_label_map = joblib.load(MODELS_DIR / "cluster_label_map.pkl")
    similarity_df = joblib.load(MODELS_DIR / "product_similarity.pkl")
    product_list = joblib.load(MODELS_DIR / "product_list.pkl")
    return scaler, kmeans_model, cluster_label_map, similarity_df, product_list


SEGMENT_COLORS = {
    "High-Value": "#2E7D32",
    "Regular": "#1565C0",
    "Occasional": "#F9A825",
    "At-Risk": "#C62828",
}

SEGMENT_DESCRIPTIONS = {
    "High-Value": "Recent, frequent, and big-spending customers. Your best customers — reward and retain them.",
    "Regular": "Steady purchasers who buy fairly often but aren't top spenders. Nurture towards High-Value.",
    "Occasional": "Rare, occasional buyers. Good candidates for engagement campaigns to increase frequency.",
    "At-Risk": "Haven't purchased in a long time. Prioritize for win-back / retention campaigns.",
}


def get_recommendations(product_name, similarity_df, product_list, top_n=5):
    """Return top_n similar products for a given product name (case-insensitive, fuzzy fallback)."""
    if product_name in similarity_df.index:
        matched_name = product_name
    else:
        upper_query = product_name.strip().upper()
        exact = [p for p in product_list if p.upper() == upper_query]
        partial = [p for p in product_list if upper_query in p.upper()]
        if exact:
            matched_name = exact[0]
        elif partial:
            matched_name = partial[0]
        else:
            return None, None

    scores = similarity_df.loc[matched_name].drop(matched_name)
    top_matches = scores.sort_values(ascending=False).head(top_n)
    return matched_name, top_matches


def predict_segment(recency, frequency, monetary, scaler, kmeans_model, cluster_label_map):
    """Predict the customer segment from raw RFM inputs."""
    rfm_log = pd.DataFrame(
        np.log1p([[recency, frequency, monetary]]),
        columns=["Recency", "Frequency", "Monetary"],
    )
    rfm_scaled = scaler.transform(rfm_log)
    cluster = kmeans_model.predict(rfm_scaled)[0]
    segment = cluster_label_map.get(cluster, f"Cluster {cluster}")
    return segment


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🛒 Shopper Spectrum")
st.sidebar.caption("Customer Segmentation & Product Recommendations")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "🎯 Product Recommendation", "🧩 Customer Segmentation"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**About**\n\n"
    "This app uses:\n"
    "- Item-based **Collaborative Filtering** (cosine similarity) for product recommendations\n"
    "- **RFM Analysis + KMeans Clustering** for customer segmentation"
)

try:
    scaler, kmeans_model, cluster_label_map, similarity_df, product_list = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)


# ---------------------------------------------------------------------------
# Home page
# ---------------------------------------------------------------------------
if page == "🏠 Home":
    st.title("🛒 Shopper Spectrum")
    st.subheader("Customer Segmentation and Product Recommendations in E-Commerce")

    st.markdown(
        """
        Welcome! This app has two modules, available from the sidebar:

        ### 🎯 Product Recommendation Module
        Enter a product name and get **5 similar products** based on collaborative filtering
        computed over real customer purchase patterns.

        ### 🧩 Customer Segmentation Module
        Enter a customer's **Recency, Frequency, and Monetary** values and instantly get their
        predicted customer segment: **High-Value, Regular, Occasional,** or **At-Risk**.
        """
    )

    if not artifacts_loaded:
        st.error(
            "⚠️ Model artifacts not found. Please run the Jupyter notebook "
            "(`Shopper_Spectrum.ipynb`) first to generate the `models/` folder."
        )
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Products in Catalog", f"{len(product_list):,}")
        col2.metric("Customer Segments", len(cluster_label_map))
        col3.metric("Clustering Algorithm", "KMeans")
        col4.metric("Similarity Metric", "Cosine")


# ---------------------------------------------------------------------------
# Product recommendation page
# ---------------------------------------------------------------------------
elif page == "🎯 Product Recommendation":
    st.title("🎯 Product Recommendation")
    st.write("Enter a product name to get the **top 5 similar products** based on customer purchase behavior.")

    if not artifacts_loaded:
        st.error(f"⚠️ Could not load model artifacts: {load_error}")
    else:
        product_input = st.text_input(
            "Product Name",
            placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER",
        )

        if st.button("Get Recommendations", type="primary"):
            if not product_input.strip():
                st.warning("Please enter a product name.")
            else:
                matched_name, recs = get_recommendations(
                    product_input, similarity_df, product_list, top_n=5
                )
                if matched_name is None:
                    st.error(
                        f"No product matching '{product_input}' was found in the catalog. "
                        "Try a different keyword."
                    )
                else:
                    if matched_name.upper() != product_input.strip().upper():
                        st.info(f"Closest match found: **{matched_name}**")

                    st.success(f"Top 5 products similar to **{matched_name}**:")
                    cols = st.columns(5)
                    for i, (col, (name, score)) in enumerate(zip(cols, recs.items())):
                        with col:
                            st.markdown(
                                f"""
                                <div style="border:1px solid #ddd; border-radius:10px; padding:14px;
                                            text-align:center; height:170px; background:#fafafa;">
                                    <div style="font-size:26px;">🛍️</div>
                                    <div style="font-weight:600; font-size:13px; margin-top:8px;">{name}</div>
                                    <div style="color:#2E7D32; font-weight:700; margin-top:8px;">
                                        {score:.2f} similarity
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

        with st.expander("💡 Not sure what to search? See a few example products"):
            st.write(", ".join(product_list[:20]))


# ---------------------------------------------------------------------------
# Customer segmentation page
# ---------------------------------------------------------------------------
elif page == "🧩 Customer Segmentation":
    st.title("🧩 Customer Segmentation")
    st.write("Enter a customer's RFM values to predict their segment.")

    if not artifacts_loaded:
        st.error(f"⚠️ Could not load model artifacts: {load_error}")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=1000, value=30)
        with col2:
            frequency = st.number_input("Frequency (number of purchases)", min_value=1, max_value=1000, value=5)
        with col3:
            monetary = st.number_input("Monetary (total spend)", min_value=0.0, max_value=1_000_000.0, value=500.0, step=10.0)

        if st.button("Predict Cluster", type="primary"):
            segment = predict_segment(recency, frequency, monetary, scaler, kmeans_model, cluster_label_map)
            color = SEGMENT_COLORS.get(segment, "#444")
            description = SEGMENT_DESCRIPTIONS.get(segment, "")

            st.markdown(
                f"""
                <div style="border-left: 8px solid {color}; border-radius:8px; padding:20px;
                            background:#fafafa; margin-top:10px;">
                    <div style="font-size:14px; color:#666;">Predicted Segment</div>
                    <div style="font-size:32px; font-weight:800; color:{color};">{segment}</div>
                    <div style="margin-top:8px; color:#333;">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Input Summary")
            st.table(
                pd.DataFrame(
                    {
                        "Metric": ["Recency (days)", "Frequency (purchases)", "Monetary (spend)"],
                        "Value": [recency, frequency, monetary],
                    }
                ).set_index("Metric")
            )
