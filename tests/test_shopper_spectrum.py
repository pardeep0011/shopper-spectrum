import pandas as pd
import pytest

from shopper_spectrum import (
    build_rfm, dataset_summary, load_transactions, product_catalog,
    recommend_products, sales_transactions, segment_customers,
)


@pytest.fixture
def sample():
    rows = [
        [1, "A", "2024-01-01", "P1", "Home", "Lamp", 1, 100, 0, 10, 110, "Card", "IN", "DELIVERED"],
        [2, "B", "2024-02-01", "P2", "Home", "Chair", 2, 200, 0, 20, 420, "Card", "IN", "SHIPPED"],
        [3, "C", "2024-03-01", "P3", "Tech", "Mouse", 1, 50, 0, 5, 55, "PayPal", "US", "RETURNED"],
        [4, "D", "2024-04-01", "P4", "Tech", "Keyboard", 1, 75, 0, 7.5, 82.5, "Card", "US", "DELIVERED"],
        [5, "E", "2024-05-01", "P5", "Home", "Desk", 1, 150, 0, 15, 165, "Wire", "GB", "DELIVERED"],
    ]
    cols = ["order_id","customer_id","date","sku","category","product_name","qty","price","disc","tax","total","pay","country","status"]
    return load_transactions(pd.DataFrame(rows, columns=cols))


def test_schema_validation(sample):
    assert len(sample) == 5
    assert sample["date"].dtype.kind == "M"


def test_returned_orders_excluded_from_sales(sample):
    assert len(sales_transactions(sample)) == 4
    assert dataset_summary(sample)["returned_orders"] == 1


def test_rfm_and_segmentation(sample):
    rfm = build_rfm(sample)
    assert set(["recency", "frequency", "monetary"]).issubset(rfm.columns)
    segmented, metadata = segment_customers(rfm)
    assert len(segmented) == 4
    assert segmented["segment"].notna().all()
    assert metadata["n_clusters"] >= 1


def test_product_recommendations(sample):
    matched, recs = recommend_products(sample, "Lamp", top_n=3)
    assert matched == "Lamp"
    assert not recs.empty
    assert "similarity" in recs.columns


def test_unknown_product(sample):
    matched, recs = recommend_products(sample, "not-a-product")
    assert matched is None
    assert recs.empty


def test_bundled_benchmark_dataset():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "shopper_spectrum.csv.xz"
    frame = load_transactions(path)
    summary = dataset_summary(frame)
    assert summary["rows"] == 5000
    assert summary["orders"] == 5000
    assert summary["customers"] == 5000
    assert summary["products"] == 13
    assert summary["repeat_customers"] == 0
    assert summary["multi_product_orders"] == 0


def test_missing_required_column_rejected(sample):
    broken = sample.drop(columns=["customer_id"])
    with pytest.raises(ValueError, match="customer_id"):
        load_transactions(broken)


def test_all_returned_orders_rejected(sample):
    returned = sample.copy()
    returned["status"] = "RETURNED"
    with pytest.raises(ValueError, match="No non-returned transactions"):
        build_rfm(returned)


def test_empty_product_query(sample):
    matched, recs = recommend_products(sample, "")
    assert matched is None
    assert recs.empty


def test_single_product_catalog(sample):
    single = sample[sample["sku"] == "P1"].copy()
    matched, recs = recommend_products(single, "Lamp")
    assert matched == "Lamp"
    assert recs.empty
