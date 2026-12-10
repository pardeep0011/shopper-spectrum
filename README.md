# Shopper Spectrum

**A Streamlit analytics workspace for e-commerce sales, customer value profiles, and product discovery.**

Shopper Spectrum loads the benchmark transaction dataset bundled in `data/`, validates it, and calculates its analytics at runtime. It does not depend on stale, pre-trained pickle files.

## Features

- **Sales analytics:** revenue trends, country and product breakdowns, payment methods, date filtering, and transaction inspection.
- **Customer segmentation:** customer-level Recency, Frequency, Monetary (RFM) features and reproducible KMeans clustering.
- **Product discovery:** transparent category-and-price similarity recommendations.
- **Data quality:** schema checks, missing/duplicate checks, return handling, and CSV export.
- **Custom data:** upload another CSV using the same transaction schema in the sidebar.

## Dataset

The bundled benchmark is the file shared for this project, stored losslessly as `data/shopper_spectrum.csv.xz` to reduce repository size. Pandas reads the XZ-compressed CSV directly.

| Field | Meaning |
|---|---|
| `order_id` | Order identifier |
| `customer_id` | Customer identifier |
| `date` | Order date |
| `sku` | Product identifier |
| `category` | Dataset-provided category |
| `product_name` | Product name |
| `qty` | Quantity |
| `price` | Unit price |
| `disc` | Discount |
| `tax` | Tax |
| `total` | Order total |
| `pay` | Payment method |
| `country` | Customer country |
| `status` | Order status |

### Observed dataset profile

The bundled file contains **5,000 rows**, **5,000 unique orders**, **5,000 unique customers**, **13 products**, and **10 countries**, dated **2024-01-01 through 2024-12-28**. There are no missing values or exact duplicate rows in the supplied file.

Returned orders are retained in the dataset and status analysis, but excluded from net sales, RFM, and the product catalog. Net sales are calculated from the supplied `total` field; the supplied totals reconcile with `qty × price − disc + tax` within floating-point precision.

### Important modelling limitations

The source data has one order per customer and one product per order:

- Every customer has a recorded frequency of one. The RFM clustering therefore distinguishes one-order recency/spend profiles; it cannot learn repeat-customer behavior, lifetime value, or churn.
- No order contains multiple products, so item-to-item co-purchase collaborative filtering cannot be estimated. Product discovery instead uses an explicit category-and-price similarity heuristic. It is not presented as collaborative filtering.
- The source category values are used as supplied. Their business taxonomy should be validated before using category-based recommendations in a production store.
- The source contains benchmark data, not a live commerce feed. Results describe only the included records.

These constraints are shown in the application rather than hidden behind misleading model claims.

## Quick start

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
git clone https://github.com/pardeep0011/shopper-spectrum.git
cd shopper-spectrum

py -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

### macOS / Linux

```bash
git clone https://github.com/pardeep0011/shopper-spectrum.git
cd shopper-spectrum

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

Streamlit opens the application at `http://localhost:8501`.

## Run tests

```bash
pip install pytest
python -m pytest -q
```

The test suite covers schema validation, returned-order treatment, RFM segmentation, product recommendations, and the bundled benchmark dataset.

## Project structure

```text
shopper-spectrum/
├── app.py                         # Streamlit user interface
├── shopper_spectrum.py            # Data validation and analytics logic
├── data/
│   └── shopper_spectrum.csv.xz    # Uploaded benchmark CSV, XZ-compressed
├── tests/
│   └── test_shopper_spectrum.py   # Automated tests
├── .github/
│   └── workflows/
│       └── python-checks.yml      # CI checks
├── Shopper_Spectrum.ipynb         # Updated exploratory notebook
├── requirements.txt
└── README.md
```

## How the pipeline works

1. Load the bundled or user-uploaded CSV.
2. Normalize column names, parse dates and numeric fields, and remove invalid transaction rows.
3. Keep returned orders for data-quality/status reporting while excluding them from recognized sales.
4. Aggregate customer-level RFM features.
5. Log-transform and standardize RFM features, then fit deterministic KMeans (`random_state=42`, `n_init=10`).
6. Build a product catalog and rank alternatives using category match and normalized price distance.

## Technology

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Pytest

## License

This project is distributed under the license in [`LICENSE`](LICENSE).
