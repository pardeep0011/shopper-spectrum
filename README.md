# Shopper Spectrum

A Streamlit workspace for e-commerce sales analytics, customer value profiles, and product discovery.

## What changed

- Replaced the old application that depended on missing or stale pickle artifacts.
- Added a validated data pipeline in shopper_spectrum.py.
- Added sales, customer segmentation, product discovery, and data-quality pages.
- Added CSV upload and downloadable analysis results.
- Added automated tests and GitHub Actions checks.
- Reworked the project to use the 14-column transaction schema supplied with this update.

## Dataset schema

The CSV must contain: order_id, customer_id, date, sku, category, product_name, qty, price, disc, tax, total, pay, country, status.

Place the supplied dataset at data/shopper_spectrum.csv.xz (lossless XZ-compressed CSV), or upload the original CSV using the sidebar uploader.

## Important data limitations

The supplied benchmark has 5,000 rows, 5,000 unique orders, 5,000 unique customers, 13 products, and 10 countries. It covers 2024-01-01 through 2024-12-28. It has no missing values or exact duplicate rows. There are 1,000 returned orders, which remain visible in status analysis but are excluded from net sales and customer/product modelling. Net sales from non-returned orders total $1,489,604.90.

Every customer has one order, and every order contains one product. Frequency is consequently one for all customers, so RFM clustering is driven mainly by recency and spend. These are descriptive one-order profiles, not repeat-customer, churn, or lifetime-value predictions. Item-to-item collaborative filtering cannot be learned from single-product baskets; product discovery uses a transparent category-and-price similarity heuristic instead. Validate the source category taxonomy before using it commercially.

## Run locally

Python 3.10+:

```powershell
git clone https://github.com/pardeep0011/shopper-spectrum.git
cd shopper-spectrum
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
python -m pytest -q
```

## Structure

- app.py: Streamlit interface
- shopper_spectrum.py: validation, RFM, clustering, and product similarity
- data/: benchmark dataset
- tests/: automated tests
- Shopper_Spectrum.ipynb: exploratory analysis notebook
- .github/workflows/: CI

## License

See LICENSE.
