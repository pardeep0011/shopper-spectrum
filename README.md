<div align="center">

# 🛍️ Shopper Spectrum

### E-Commerce Intelligence & Analytics

**An interactive workspace for understanding transactions, measuring customer value, exploring products, and validating retail data.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-3.x-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-10%20passing-success)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Contents

- [Overview](#overview)
- [Product Preview](#product-preview)
- [Capabilities](#capabilities)
- [Application Architecture](#application-architecture)
- [Data Pipeline](#data-pipeline)
- [Analytics and Modeling](#analytics-and-modeling)
- [Dataset](#dataset)
- [Technology Stack](#technology-stack)
- [Getting Started](#getting-started)
- [Using the Dashboard](#using-the-dashboard)
- [Testing and Code Quality](#testing-and-code-quality)
- [Project Structure](#project-structure)
- [Data Handling and Privacy](#data-handling-and-privacy)
- [Known Limitations](#known-limitations)
- [Development Roadmap](#development-roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Shopper Spectrum is a Python-based e-commerce analytics application built with Streamlit. It transforms transaction-level data into an interactive dashboard for examining sales performance, customer profiles, product catalog relationships, and data quality.

The application is organized around five workspaces:

1. **Overview** gives a high-level view of business performance.
2. **Sales Analytics** explores recognized sales and transaction details.
3. **Customer Segments** applies Recency, Frequency, and Monetary analysis with clustering.
4. **Product Discovery** identifies comparable catalog products using category and price.
5. **Data Quality** reports validation outcomes and makes source-data limitations visible.

The project is designed as a reproducible analytics application: the bundled benchmark data is included in the repository, the processing logic is separated from the Streamlit interface, and automated tests run through GitHub Actions.

## Product Preview

The interface uses a dark workspace layout with a persistent navigation sidebar, focused analytical pages, KPI summaries, charts, filters, and inspectable data tables.

### Overview

A consolidated view of net sales, order volume, customers, products, monthly performance, and order status.

![Shopper Spectrum overview](assets/01-overview.webp)

### Sales Analytics

Filter recognized sales by date range and country. Compare revenue across countries and products, review payment methods, and inspect the underlying transactions.

![Sales analytics](assets/02-sales-analytics.webp)

### Transaction Records

Explore transaction-level fields, including order and customer identifiers, product information, quantities, pricing, discounts, tax, totals, payment method, country, and status.

![Transaction records](assets/03-transaction-records.webp)

### Customer Segments

Build customer-level RFM features and fit a four-cluster K-Means model on the active dataset.

![Customer segments](assets/04-customer-segments.webp)

Segment interpretation explains the business-readable labels and calls out the limits of the benchmark data.

![Customer segment interpretation](assets/05-segment-interpretation.webp)

### Product Discovery

Select a product and calculate similarity scores for alternative products using category match and normalized price distance.

![Product discovery](assets/06-product-discovery.webp)

### Data Quality

Inspect validation results, missing values, duplicate rows, non-positive quantities or prices, returned orders, and source-data limitations.

![Data quality](assets/07-data-quality.webp)

The field inventory exposes the columns and data types in the validated dataset.

![Dataset fields and status breakdown](assets/08-dataset-fields.webp)

---

## Capabilities

| Workspace | Functionality |
|---|---|
| Overview | Net sales, orders, customers, products, monthly sales, order status, and dataset summary |
| Sales analytics | Date filter, country filter, revenue by country, revenue by product, payment method breakdown, transaction table |
| Customer segments | RFM feature generation, K-Means clustering, segment distribution, segment profiles, explanations, downloadable RFM output |
| Product discovery | Product catalog, product selection, category-and-price similarity ranking |
| Data quality | Required-schema validation, null and duplicate checks, positive quantity/price checks, status breakdown, field/type inventory, validated CSV download |

### Dataset input

- Loads the bundled compressed CSV benchmark by default.
- Accepts a user-supplied CSV through the sidebar.
- Validates required columns and normalizes supported field types.
- Removes invalid rows that do not meet the loader's required transaction fields and numeric constraints.
- Keeps returned transactions in the validated dataset while excluding them from recognized sales calculations.

### Outputs

- Interactive charts and summary metrics.
- Customer-level RFM segment table.
- CSV download of RFM segment output.
- CSV download of validated transactions.

---

## Application Architecture

The codebase separates the user interface from the core data and modeling operations.

```text
                 ┌──────────────────────────┐
                 │       app.py             │
                 │ Streamlit user interface│
                 └────────────┬─────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │   shopper_spectrum.py   │
                 │ Data and analytics logic│
                 └────────────┬─────────────┘
                              │
             ┌────────────────┼─────────────────┐
             ▼                ▼                 ▼
      Data validation    RFM / K-Means    Product similarity
             │                │                 │
             └────────────────┼─────────────────┘
                              ▼
                 ┌──────────────────────────┐
                 │ Pandas DataFrames        │
                 │ Metrics, charts, tables  │
                 └──────────────────────────┘
```

### `app.py` — Presentation layer

Responsible for:

- Streamlit page configuration and visual styling.
- Sidebar navigation and CSV upload.
- Loading the bundled or uploaded dataset.
- Rendering KPIs, filters, charts, and tables.
- Triggering analytics functions.
- Providing downloadable CSV outputs.

### `shopper_spectrum.py` — Analytics layer

Contains reusable functions for:

- Required-column validation and data normalization.
- Recognized-sales filtering.
- Customer-level RFM feature construction.
- K-Means customer segmentation and readable label assignment.
- Product catalog aggregation.
- Category-and-price product similarity.
- Dataset-level summary metrics.

### Caching

The Streamlit application uses `st.cache_data` for the bundled dataset and uploaded file processing. Uploaded file bytes are used as the cache input for the upload loader.

---

## Data Pipeline

The application follows a consistent sequence from input to dashboard output.

1. **Load** the bundled benchmark or an uploaded CSV.
2. **Normalize** column names and supported string, date, and numeric fields.
3. **Validate** the required 14-column transaction schema.
4. **Filter invalid records** that are missing required values or contain invalid quantities, prices, or totals.
5. **Separate recognized sales** from returned transactions for sales and customer analysis.
6. **Build analytical datasets** for summary metrics, RFM profiles, and product catalog aggregates.
7. **Render results** through charts, tables, and downloadable CSV files.

### Returned transactions

Returned orders remain part of the validated source data and are visible in status and data-quality views. The `sales_transactions()` function excludes rows whose normalized status is `RETURNED` from recognized-sales calculations.

---

## Analytics and Modeling

### 1. RFM customer analysis

RFM stands for:

| Dimension | Meaning | Implementation |
|---|---|---|
| Recency | How recently the customer ordered | Days between the customer's latest order and the dataset snapshot date |
| Frequency | Number of distinct recorded orders | Distinct `order_id` count per customer |
| Monetary | Recorded customer spend | Sum of transaction `total` values |

The snapshot date is calculated as one day after the latest recognized transaction date.

Before clustering, the application applies `log1p` transformations to the RFM features and standardizes them with `StandardScaler`.

### 2. Customer clustering

The segmentation function uses **K-Means** with:

- Four requested clusters by default.
- `random_state=42` for reproducible initialization.
- `n_init=10`.
- A cluster count adjusted to the number of unique feature rows available.

Cluster profiles are ordered using recency and monetary rankings, then mapped to the descriptive labels:

- High-Value
- Regular
- Occasional
- At-Risk

These labels are interpretation aids, not supervised customer classifications.

### 3. Product similarity

The product catalog aggregates recognized sales by SKU and product name. It calculates category, median price, units sold, order count, and revenue.

For a selected product, candidate products are scored using:

- **Category match:** 65% of the score.
- **Price similarity:** 35% of the score, based on normalized absolute price distance and an exponential similarity function.

The highest-scoring alternatives are returned, with order count and product name used as tie-breakers.

This is a catalog similarity heuristic. It does not use user behavior, embeddings, basket affinity, or collaborative filtering.

---

## Dataset

The repository includes a compressed benchmark file:

`data/shopper_spectrum.csv.xz`

The bundled dataset profile:

| Measure | Value |
|---|---:|
| Valid transaction rows | 5,000 |
| Unique orders | 5,000 |
| Unique customers | 5,000 |
| Unique products / SKUs | 13 |
| Countries | 10 |
| Date coverage | 1 Jan 2024 – 28 Dec 2024 |
| Missing values after validation | 0 |
| Duplicate rows | 0 |

### Required schema

| Column | Purpose |
|---|---|
| `order_id` | Transaction identifier |
| `customer_id` | Customer identifier |
| `date` | Transaction date |
| `sku` | Product SKU |
| `category` | Product category |
| `product_name` | Product name |
| `qty` | Quantity |
| `price` | Unit price |
| `disc` | Discount |
| `tax` | Tax |
| `total` | Transaction total |
| `pay` | Payment method |
| `country` | Transaction country |
| `status` | Order status |

Uploaded files must provide these required columns. Column names are normalized to lowercase and surrounding whitespace is stripped.

---

## Technology Stack

| Component | Technology | Responsibility |
|---|---|---|
| Language | Python 3.12 | Application and analytics logic |
| Web application | Streamlit 1.68 | Interactive dashboard |
| Data manipulation | Pandas 3.1 | Tabular data processing |
| Numerical computing | NumPy 2.5 | Numerical operations |
| Machine learning | Scikit-learn 1.10 | Scaling and K-Means clustering |
| Testing | Pytest 9.2 | Automated test suite |
| Coverage | pytest-cov 7.1 | Test coverage reporting |
| CI | GitHub Actions | Automated compile and test checks |

Exact dependency versions are pinned in `requirements.txt` and `requirements-dev.txt`.

---

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Internet access for the initial dependency installation

### 1. Clone the repository

```bash
git clone https://github.com/pardeep0011/shopper-spectrum.git
cd shopper-spectrum
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade pip and install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Streamlit prints the local address in the terminal and opens the dashboard in a browser when possible.

### 5. Stop the application

Use `Ctrl+C` in the terminal running Streamlit.

---

## Using the Dashboard

### Use the bundled dataset

Start the application without uploading a file. Shopper Spectrum loads the bundled benchmark automatically.

### Upload a custom dataset

1. Open the sidebar.
2. Select **Upload** under **Use another CSV**.
3. Choose a CSV file with the required 14-column schema.
4. Wait for the application to validate and process it.
5. Navigate through the workspaces to explore the uploaded data.

The application reports a loading error if the file cannot be processed or does not satisfy the required schema.

### Export analytical results

- Use the customer-level RFM expander to download `rfm_segments.csv`.
- Use the Data Quality page to download `validated_transactions.csv`.

---

## Testing and Code Quality

Development dependencies include the application requirements, Pytest, and pytest-cov.

Install them with:

```bash
python -m pip install -r requirements-dev.txt
```

Run the test suite:

```bash
python -m pytest -v
```

Run coverage for the core analytics module:

```bash
python -m pytest --cov=shopper_spectrum --cov-report=term-missing
```

### Current verification

The verified local test result for this project is:

- **10 tests passed**
- **100% statement coverage** for `shopper_spectrum.py`

The coverage figure applies to the core analytics module. It should not be interpreted as complete coverage of the Streamlit UI or every runtime interaction.

### Continuous integration

The GitHub Actions workflow at `.github/workflows/python-checks.yml`:

1. Checks out the repository.
2. Sets up Python 3.12 on Ubuntu.
3. Installs project dependencies and Pytest.
4. Compiles the application and test modules.
5. Runs the automated test suite.

The workflow is configured for pushes to `main`, `portfolio/**`, and `fix/**`, and for pull requests targeting `main`.

---

## Project Structure

```text
shopper-spectrum/
│
├── .github/
│   └── workflows/
│       └── python-checks.yml
│
├── assets/
│   ├── 01-overview.webp
│   ├── 02-sales-analytics.webp
│   ├── 03-transaction-records.webp
│   ├── 04-customer-segments.webp
│   ├── 05-segment-interpretation.webp
│   ├── 06-product-discovery.webp
│   ├── 07-data-quality.webp
│   └── 08-dataset-fields.webp
│
├── data/
│   └── shopper_spectrum.csv.xz
│
├── tests/
│
├── app.py
├── shopper_spectrum.py
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

---

## Data Handling and Privacy

Shopper Spectrum is designed to process the bundled dataset or a CSV selected through the Streamlit interface.

- The application does not require an external database service.
- The analytics functions operate on Pandas DataFrames.
- The upload loader receives the selected file's bytes and processes them through the same transaction-validation path.
- CSV export is initiated by the user through Streamlit download controls.

Do not upload confidential, regulated, or personally identifiable production data to an environment unless that environment has been approved for that data. The repository's benchmark dataset should be used for evaluation and demonstration.

---

## Known Limitations

The benchmark is intentionally documented with its constraints so the dashboard is not mistaken for a production-grade predictive system.

1. **One order per customer:** The bundled source contains 5,000 unique customers and 5,000 unique orders. Frequency is therefore one for every customer.
2. **Single-product orders:** The source does not contain multi-item baskets, so co-purchase relationships cannot be learned.
3. **Descriptive segmentation:** With frequency constant, the clustering is driven mainly by recency and spend. Segment labels are not churn probabilities or validated lifetime-value predictions.
4. **Heuristic product similarity:** Product alternatives are based on category and price, not collaborative filtering or customer behavior.
5. **Benchmark data:** The bundled data covers a fixed 2024 period and is not a live store integration.
6. **Schema requirement:** Custom CSV files must contain the required 14 columns.

---

## Development Roadmap

Potential future improvements, not claims about currently implemented functionality:

- Add richer analytical tests and UI-level integration tests.
- Support configurable dataset schemas and explicit column mapping.
- Add customer cohort and retention analysis when repeat-purchase data is available.
- Add basket analysis when multi-product order data is available.
- Add exportable reports for sales and segment summaries.
- Improve deployment documentation and operational configuration.

---

## Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a focused feature branch.
3. Keep data-processing and modeling logic in `shopper_spectrum.py` where practical.
4. Add or update tests for behavior changes.
5. Run the test suite locally.
6. Open a pull request with a clear description of the change and its verification.

For substantial changes, explain the problem being solved and any effect on dataset assumptions or analytical interpretation.

---

## License

Shopper Spectrum is distributed under the **MIT License**. See [`LICENSE`](LICENSE) for the full license text.

---

<div align="center">

**Shopper Spectrum**  
*Explore transactions. Understand customers. Make data visible.*

Built with Python and Streamlit.

</div>
