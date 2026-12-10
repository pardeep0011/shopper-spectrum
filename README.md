# Shopper Spectrum

<p align="center">
  <strong>An e-commerce intelligence workspace for understanding sales, customer value, and product similarity.</strong>
  <br />
  Built with Python, Streamlit, Pandas, NumPy, and scikit-learn.
</p>

<p align="center">
  <a href="https://github.com/pardeep0011/shopper-spectrum/actions/workflows/python-checks.yml"><img src="https://github.com/pardeep0011/shopper-spectrum/actions/workflows/python-checks.yml/badge.svg?branch=main" alt="Python checks" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/tests-10%20passing-2ea44f" alt="10 passing tests" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License" /></a>
</p>

---

## The project

Shopper Spectrum turns transaction-level retail data into an interactive analytics workspace. It brings sales performance, customer segmentation, product discovery, and data-quality checks into one Streamlit application.

The application processes the bundled dataset at runtime. Its analytics are implemented in a separate Python module, making the core logic testable independently from the interface.

## Explore the workspace

| Workspace | What it does |
| --- | --- |
| **Overview** | Summarises net sales, orders, customers, products, monthly sales, and order status. |
| **Sales analytics** | Filters recognised sales by date and country, then explores revenue, products, payment methods, and transactions. |
| **Customer segments** | Builds customer-level Recency, Frequency, and Monetary (RFM) features and groups customers with KMeans. |
| **Product discovery** | Finds alternatives using a transparent category-and-price similarity score. |
| **Data quality** | Surfaces validation results, transaction status, schema information, and downloadable data. |

Additional capabilities include CSV upload using the expected transaction schema, cached data loading, and CSV exports for analysis outputs.

## A closer look at the data

The bundled benchmark is stored as the losslessly compressed file `data/shopper_spectrum.csv.xz`. It contains:

| Dataset characteristic | Observed value |
| --- | ---: |
| Transaction rows | 5,000 |
| Unique orders | 5,000 |
| Unique customers | 5,000 |
| Products / SKUs | 13 |
| Countries | 10 |
| Date coverage | 1 Jan 2024 – 28 Dec 2024 |
| Missing values in supplied file | 0 |
| Exact duplicate rows in supplied file | 0 |

### Transaction schema

| Column | Description |
| --- | --- |
| `order_id`, `customer_id` | Order and customer identifiers |
| `date` | Order date |
| `sku`, `product_name` | Product identifiers and names |
| `category` | Dataset-provided product category |
| `qty`, `price` | Quantity and unit price |
| `disc`, `tax`, `total` | Discount, tax, and recorded order total |
| `pay` | Payment method |
| `country` | Customer country |
| `status` | Order status |

## Analytical approach

### 1. Validate and prepare

The data layer normalises column names, parses dates and numeric fields, checks the required schema, removes unusable transaction rows, and standardises status values. Returned orders remain available for status and quality reporting but are excluded from recognised sales.

### 2. Build customer profiles

For each customer, the RFM pipeline calculates:

- **Recency:** days since the customer's most recent recognised order.
- **Frequency:** number of distinct recognised orders.
- **Monetary:** total recognised order value.

The features are log-transformed and standardised before deterministic KMeans clustering. The model uses a fixed random seed for repeatable results.

### 3. Discover similar products

Product discovery ranks alternatives using category agreement and relative price distance. The score is explicit and inspectable rather than presented as a trained recommendation model.

## Important limitations

The benchmark is intentionally small and has structural limits that affect what can be inferred:

- **One order per customer:** frequency is one for every customer. RFM segments therefore describe one-order recency and spend profiles, not repeat-purchase patterns, customer lifetime value, or churn.
- **One product per order:** the data has no multi-item baskets. Item-to-item co-purchase collaborative filtering cannot be learned from it.
- **Heuristic recommendations:** product suggestions use category and price similarity. They are not collaborative filtering or personalised purchase predictions.
- **Benchmark, not live data:** results describe the supplied records and should not be interpreted as a live business feed.
- **Category taxonomy:** category values are used as supplied and should be validated before production use.

These are properties of the source data, not problems that a more complicated algorithm can magically solve.

## Run it locally

### Requirements

- Python 3.10 or newer
- Git

### Windows PowerShell

```powershell
git clone https://github.com/pardeep0011/shopper-spectrum.git
cd shopper-spectrum

py -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m streamlit run app.py
```

### macOS / Linux

```bash
git clone https://github.com/pardeep0011/shopper-spectrum.git
cd shopper-spectrum

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m streamlit run app.py
```

The app will be available at **http://localhost:8501**.

## Run the tests

Install the development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the suite with coverage:

```bash
python -m pytest --cov=shopper_spectrum --cov-report=term-missing
```

The current suite contains 10 tests and has achieved 100% statement coverage for `shopper_spectrum.py` in the verified local run. Coverage of the analytics module does not mean every Streamlit interaction or browser workflow is covered.

## Project layout

```text
shopper-spectrum/
├── .github/
│   └── workflows/
│       └── python-checks.yml      # GitHub Actions validation
├── data/
│   └── shopper_spectrum.csv.xz    # Compressed benchmark dataset
├── tests/
│   └── test_shopper_spectrum.py   # Analytics and validation tests
├── app.py                         # Streamlit application
├── shopper_spectrum.py            # Data and modelling logic
├── Shopper_Spectrum.ipynb          # Exploratory notebook
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Test and development dependencies
└── LICENSE                         # MIT License
```

## Engineering notes

- Analytics logic is kept outside the Streamlit UI in `shopper_spectrum.py`.
- The default dataset path is resolved relative to the application, not the shell's current working directory.
- Streamlit caches data loading to avoid repeating work on every interaction.
- KMeans uses a fixed `random_state` and `n_init` for reproducibility.
- GitHub Actions compiles the application and test files, then runs the automated test suite on pushes to `main` and pull requests targeting `main`.

## License

Released under the [MIT License](LICENSE).
