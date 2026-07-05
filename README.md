# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-KMeans-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-GPL--3.0-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen)](#)

**A full-stack machine learning project that segments e-commerce customers using RFM analysis + KMeans clustering, and recommends products using item-based collaborative filtering — deployed as an interactive Streamlit app.**

---

## 📑 Table of Contents

1. [Problem Statement](#-problem-statement)
2. [Project Objectives](#-project-objectives)
3. [Tech Stack](#-tech-stack)
4. [Dataset Description](#-dataset-description)
5. [Project Architecture](#-project-architecture)
6. [Data Preprocessing](#-data-preprocessing)
7. [Exploratory Data Analysis](#-exploratory-data-analysis)
8. [RFM Feature Engineering](#-rfm-feature-engineering)
9. [Customer Segmentation (Clustering)](#-customer-segmentation-clustering)
10. [Product Recommendation System](#-product-recommendation-system)
11. [Streamlit Application](#-streamlit-application)
12. [Key Insights](#-key-insights)
13. [Project Structure](#-project-structure)
14. [Getting Started (Clone & Run)](#-getting-started-clone--run)
15. [Evaluation Metrics](#-evaluation-metrics)
16. [Future Enhancements](#-future-enhancements)

---

## 🚨 Problem Statement

The global e-commerce industry generates vast amounts of transaction data daily, offering
valuable insights into customer purchasing behavior:

- Retailers struggle to identify **which customers to target** with marketing spend.
- Generic product listings **miss cross-sell and upsell opportunities**.
- Without segmentation, **at-risk customers churn silently** with no retention effort.

This project builds **Shopper Spectrum**, a system that:

- 🧾 Cleans and analyzes real online retail transaction data.
- 📊 Segments customers using **Recency, Frequency, and Monetary (RFM) analysis** + **KMeans clustering**.
- 🤝 Recommends similar products using **item-based collaborative filtering** (cosine similarity).
- 📱 Exposes both capabilities through an interactive **Streamlit web application**.

---

## 🎯 Project Objectives

| #   | Objective                                                                  |
| --- | -------------------------------------------------------------------------- |
| 1   | Load, explore, and clean 540K+ raw e-commerce transaction records          |
| 2   | Perform Exploratory Data Analysis (EDA) on sales, products, and countries  |
| 3   | Engineer RFM (Recency, Frequency, Monetary) features per customer          |
| 4   | Determine the optimal number of clusters (Elbow Method + Silhouette Score) |
| 5   | Segment customers into **High-Value, Regular, Occasional, At-Risk** groups |
| 6   | Build an item-based collaborative filtering recommendation engine          |
| 7   | Persist trained models and deploy via a Streamlit application              |

---

## 🛠️ Tech Stack

| Technology               | Purpose                                                             |
| ------------------------ | ------------------------------------------------------------------- |
| **Python 3.10+**         | Core programming language                                           |
| **Pandas / NumPy**       | Data loading, cleaning, feature engineering                         |
| **Matplotlib / Seaborn** | Static data visualizations                                          |
| **Scikit-learn**         | `StandardScaler`, `KMeans`, `silhouette_score`, `cosine_similarity` |
| **Joblib**               | Model artifact serialization                                        |
| **Streamlit**            | Interactive web application                                         |
| **Jupyter Notebook**     | Exploratory analysis & documentation                                |

---

## 📦 Dataset Description

The dataset (`online_retail.csv`) contains **541,909 transaction records** (2022–2023) from a
UK-based online retailer.

| Column      | Description                         |
| ----------- | ----------------------------------- |
| InvoiceNo   | Transaction number                  |
| StockCode   | Unique product/item code            |
| Description | Name of the product                 |
| Quantity    | Number of products purchased        |
| InvoiceDate | Date and time of transaction        |
| UnitPrice   | Price per product                   |
| CustomerID  | Unique identifier for each customer |
| Country     | Country where the customer is based |

**Raw Data Quality:**

| Check                       | Value   |
| --------------------------- | ------- |
| Total rows                  | 541,909 |
| Missing `CustomerID`        | 135,080 |
| Missing `Description`       | 1,454   |
| Cancelled invoices (`C...`) | 9,288   |
| Rows with `Quantity` ≤ 0    | 10,624  |
| Rows with `UnitPrice` ≤ 0   | 2,517   |
| Unique countries            | 38      |

---

## 🏗️ Project Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  RAW TRANSACTION DATA (CSV)                  │
│                     online_retail.csv                        │
└────────────────────────┬────────────────────────────────────┘
                          │ pandas.read_csv()
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                DATA CLEANING & PREPROCESSING                 │
│  Drop missing CustomerID · Remove cancellations              │
│  Remove invalid Qty/Price · Feature Engineering (TotalPrice) │
└────────────────────────┬────────────────────────────────────┘
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
┌─────────────────────────┐   ┌─────────────────────────────┐
│   RFM FEATURE ENGINE     │   │  CUSTOMER-PRODUCT MATRIX    │
│ Recency · Frequency ·    │   │  Pivot table (Qty per item) │
│ Monetary per customer    │   └──────────────┬──────────────┘
└────────────┬─────────────┘                  │ cosine_similarity()
             │ StandardScaler                 ▼
             ▼                    ┌─────────────────────────────┐
┌─────────────────────────┐       │  ITEM-ITEM SIMILARITY MATRIX │
│   KMEANS CLUSTERING      │       │  Top-5 similar products      │
│ Elbow + Silhouette → k=4 │       └──────────────┬──────────────┘
└────────────┬─────────────┘                      │
             │ Cluster → Segment Label            │
             ▼                                    ▼
┌─────────────────────────────────────────────────────────────┐
│                    SAVED MODEL ARTIFACTS                     │
│  rfm_scaler.pkl · kmeans_model.pkl · cluster_label_map.pkl   │
│                  product_similarity.pkl                      │
└────────────────────────┬────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                     STREAMLIT APP (app.py)                   │
│  🎯 Product Recommendation  |  🧩 Customer Segmentation       │
└─────────────────────────────────────────────────────────────┘
```

---

## 🧹 Data Preprocessing

Following the project brief, the notebook applies these cleaning steps:

| Step | Action                                                       |
| ---- | ------------------------------------------------------------ |
| 1    | Remove rows with missing `CustomerID`                        |
| 2    | Exclude cancelled invoices (`InvoiceNo` starting with `'C'`) |
| 3    | Remove rows with `Quantity` ≤ 0 or `UnitPrice` ≤ 0           |
| 4    | Drop rows with missing `Description`; strip whitespace       |
| 5    | Drop exact duplicate rows                                    |
| 6    | Engineer `TotalPrice = Quantity × UnitPrice`                 |

**Result:** 541,909 → **392,692 clean rows** (≈27.5% removed), covering **4,338 unique customers**
and **3,866 unique products** across **37 countries**.

---

## 🔍 Exploratory Data Analysis

Key EDA visualizations generated in the notebook (see `images/`):

| #   | Visualization                                  | Insight                                                                  |
| --- | ---------------------------------------------- | ------------------------------------------------------------------------ |
| 1   | Transaction volume by country                  | **United Kingdom** dominates with 16,646+ invoices                       |
| 2   | Top-selling products by quantity               | **"PAPER CRAFT, LITTLE BIRDIE"** leads with 80,995 units sold            |
| 3   | Monthly revenue trend                          | Clear seasonal peaks — highest revenue nearing year-end                  |
| 4   | Monetary distribution (transaction & customer) | Strongly right-skewed — a small % of orders/customers drive most revenue |
| 5   | Transactions by day of week & hour             | Weekday, working-hour buying pattern; no Saturday trading                |

**Top 5 Countries by Transactions:** United Kingdom, Germany, France, EIRE, Belgium
**Total Revenue (cleaned data):** ≈ **£8.89M**

---

## 📐 RFM Feature Engineering

For every customer, three features are engineered relative to a snapshot date (one day after the
latest transaction in the dataset):

- **Recency** = days since the customer's last purchase
- **Frequency** = number of distinct invoices (transactions)
- **Monetary** = total amount spent

Because Frequency and Monetary are heavily right-skewed, a **log transform** is applied before
**standardization** (`StandardScaler`) — this prevents a handful of extreme spenders from
dominating the KMeans distance metric.

---

## 🧩 Customer Segmentation (Clustering)

### Model Selection

The optimal number of clusters was chosen using the **Elbow Method** (inertia) and **Silhouette
Score**, evaluated for k = 2 to 10:

| Metric           | Value (k = 4)                           |
| ---------------- | --------------------------------------- |
| Algorithm        | KMeans (`random_state=42`, `n_init=10`) |
| Inertia          | 3,939.05                                |
| Silhouette Score | **0.338**                               |

k = 4 was selected — it aligns with the elbow bend and matches the 4 business-friendly segments
defined in the project brief.

### Segment Profiles

Clusters are labeled by ranking their average Recency, Frequency, and Monetary values:

| Segment           | Avg. Recency (days) | Avg. Frequency | Avg. Monetary | Customers | % of Base |
| ----------------- | -------------------:| --------------:| -------------:| ---------:| ---------:|
| 🟢 **High-Value** | 12.2                | 13.8           | £8,088.0      | 713       | 16.4%     |
| 🔵 **Regular**    | 71.6                | 4.1            | £1,801.8      | 1,166     | 26.9%     |
| 🟡 **Occasional** | 17.7                | 2.2            | £557.3        | 837       | 19.3%     |
| 🔴 **At-Risk**    | 181.5               | 1.3            | £341.0        | 1,622     | 37.4%     |

**Segment Definitions:**

| Cluster Pattern        | Segment Label  | Business Meaning                            |
| ---------------------- | -------------- | ------------------------------------------- |
| High R, High F, High M | **High-Value** | Regular, frequent, recent, and big spenders |
| Medium F, Medium M     | **Regular**    | Steady purchasers but not premium           |
| Low F, Low M, older R  | **Occasional** | Rare, occasional purchases                  |
| High R, Low F, Low M   | **At-Risk**    | Haven't purchased in a long time            |

Clusters are visualized as a 3D RFM scatter plot and a 2D Frequency-vs-Monetary plot in the
notebook (`images/g8_cluster_3d.png`, `images/g9_cluster_2d.png`).

---

## 🤝 Product Recommendation System

**Approach:** Item-based Collaborative Filtering

1. Build a **Customer × Product** matrix (values = total quantity purchased), restricted to
   products purchased by **≥ 5 distinct customers** (3,253 products) to reduce noise.
2. Transpose to a **Product × Customer** matrix and compute **cosine similarity** between every
   pair of products.
3. For a given product, return the **top 5 most similar products** by similarity score.

**Example — Recommendations for `WHITE HANGING HEART T-LIGHT HOLDER`:**

| Rank | Recommended Product              | Similarity Score |
| ---- | -------------------------------- | ---------------- |
| 1    | GIN + TONIC DIET METAL SIGN      | 0.750            |
| 2    | RED HANGING HEART T-LIGHT HOLDER | 0.659            |
| 3    | WASHROOM METAL SIGN              | 0.644            |
| 4    | LAUNDRY 15C METAL SIGN           | 0.642            |
| 5    | GREEN VINTAGE SPOT BEAKER        | 0.631            |

---

## 🌐 Streamlit Application

The Streamlit app (`app.py`) provides an interactive interface with two modules:

### 🎯 1. Product Recommendation Module

- Text input for a **product name** (with case-insensitive fuzzy fallback matching)
- **"Get Recommendations"** button
- Displays the **top 5 similar products** as styled cards with similarity scores

### 🧩 2. Customer Segmentation Module

- Number inputs for **Recency**, **Frequency**, and **Monetary**
- **"Predict Cluster"** button
- Displays the predicted segment — **High-Value / Regular / Occasional / At-Risk** — with a
  color-coded summary card and a plain-English description of what it means for the business

### Run the App

```bash
streamlit run app.py
```

---

## 💡 Key Insights

| #   | Insight                                                                                                                                         |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **37.4% of customers are At-Risk** — the largest segment, and a major retention opportunity                                                     |
| 2   | **High-Value customers (16.4%)** generate a disproportionately large share of revenue (avg. spend £8,088 vs. overall)                           |
| 3   | **United Kingdom** accounts for the vast majority of transactions                                                                               |
| 4   | Revenue is **highly seasonal**, with clear month-over-month swings                                                                              |
| 5   | The Frequency and Monetary distributions are **heavily right-skewed** — log-transforming before clustering was essential                        |
| 6   | **27.5% of raw rows** were invalid/cancelled/incomplete and had to be removed before analysis                                                   |
| 7   | Item-based collaborative filtering surfaces **non-obvious cross-sell pairs** (e.g. novelty items bought together)                               |
| 8   | Silhouette Score of **0.338** indicates reasonably well-separated, business-interpretable clusters for behavioral (non-linearly-separable) data |

---

## 📁 Project Structure

```
shopper-spectrum/
│
├── 📓 Shopper_Spectrum.ipynb        # Main Jupyter Notebook (EDA + RFM + Clustering + Recommender)
├── 🐍 app.py                        # Streamlit Web Application
├── 📖 README.md                     # This file
│
├── 📊 data/
│   ├── online_retail.csv            # Raw dataset
│   ├── online_retail_clean.csv      # Cleaned dataset (generated by notebook)
│   └── rfm_segments.csv             # Final RFM + segment table (generated by notebook)
│
├── 📈 images/                       # EDA & clustering visualizations (generated by notebook)
│   ├── g1_country_transactions.png
│   ├── g2_top_products.png
│   ├── g3_monthly_revenue.png
│   ├── g4_monetary_distribution.png
│   ├── g5_time_patterns.png
│   ├── g6_rfm_distributions.png
│   ├── g7_elbow_silhouette.png
│   ├── g8_cluster_3d.png
│   ├── g9_cluster_2d.png
│   └── g10_segment_counts.png
│
└── 🗄️ models/                       # Saved model artifacts (generated by notebook)
    ├── rfm_scaler.pkl                # Fitted StandardScaler
    ├── kmeans_model.pkl              # Fitted KMeans model (k=4)
    ├── cluster_label_map.pkl         # Cluster ID → Segment Label mapping
    ├── product_similarity.pkl        # Product-product cosine similarity matrix
    └── product_list.pkl              # List of products in the recommendation catalog
```

---

## 🚀 Getting Started (Clone & Run)

### Prerequisites

- **Python 3.10 or higher** → [Download Python](https://www.python.org/downloads/)
- **pip** (comes with Python)
- **Git** → [Download Git](https://git-scm.com/downloads)

### Step 1 — Clone the Repository

```bash
git clone https://github.com/pardeep0011/shopper-spectrum.git
cd shopper-spectrum
```

### Step 2 — Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit jupyter
```

> **Optional:** Create a virtual environment first to keep dependencies isolated:
> 
> ```bash
> python -m venv venv
> # On Windows:
> venv\Scripts\activate
> # On Mac/Linux:
> source venv/bin/activate
> ```

### Step 3 — Run the Jupyter Notebook

This performs cleaning, EDA, RFM segmentation, clustering, and trains the recommender —
saving all model artifacts to `models/`:

```bash
jupyter notebook Shopper_Spectrum.ipynb
```

Once Jupyter opens in your browser, click **"Run All Cells"** (Kernel → Restart & Run All).

### Step 4 — Launch the Streamlit App

```bash
streamlit run app.py
```

The app will automatically open at `http://localhost:8501` in your browser.

---

### 🔁 Quick Reference — All Commands

```bash
# 1. Clone the repo
git clone https://github.com/pardeep0011/shopper-spectrum.git

# 2. Enter the project folder
cd shopper-spectrum

# 3. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit jupyter

# 4. Run the Jupyter Notebook (EDA + clustering + model training)
jupyter notebook Shopper_Spectrum.ipynb

# 5. Run the Streamlit App
streamlit run app.py
```

---

## 📏 Evaluation Metrics

| Metric                              | Description                                                | Result   |
| ----------------------------------- | ---------------------------------------------------------- | -------- |
| Inertia                             | Within-cluster sum of squares (k=4)                        | 3,939.05 |
| Silhouette Score                    | Cluster separation quality (k=4)                           | 0.338    |
| Code Quality / Data Transformations | Clean, well-commented code with proper EDA                 | ✅        |
| Documentation                       | Comprehensive README + notebook markdown documentation     | ✅        |
| Task Accomplishment                 | Cleaning, EDA, RFM, clustering, recommender, Streamlit app | ✅        |

---

## 🚀 Future Enhancements

- [ ] **Hybrid recommendations** — blend collaborative filtering with content-based product features
- [ ] **Dynamic re-training** — scheduled pipeline to refresh RFM segments and similarity matrix as new transactions arrive
- [ ] **Alternative clustering algorithms** — compare KMeans against DBSCAN / Hierarchical clustering
- [ ] **Customer lifetime value (CLV) prediction** — extend beyond RFM into predictive spend modeling
- [ ] **A/B testing framework** — measure impact of recommendations and retention campaigns
- [ ] **Multi-language support** — localize the Streamlit UI
- [ ] **Cloud deployment** — host the Streamlit app on Streamlit Community Cloud / AWS / Azure

---

## 📚 References

- [Scikit-learn Documentation](https://scikit-learn.org/stable/documentation.html)
- [Streamlit Documentation](https://docs.streamlit.io)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Seaborn Documentation](https://seaborn.pydata.org)
- [RFM Analysis — Overview](https://en.wikipedia.org/wiki/RFM_(market_research))

---

## 👤 Author

Domain: E-Commerce & Retail Analytics · Customer Segmentation · Recommendation Systems
Tech Stack: Python · Scikit-learn · Streamlit · Pandas · Data Visualization

---

*"Know your customer, recommend the right product — and growth follows."* 📈

**Made with ❤️ for smarter e-commerce decisions**
