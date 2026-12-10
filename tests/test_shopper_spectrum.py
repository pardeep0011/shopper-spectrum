import pandas as pd
import pytest
from shopper_spectrum import load_transactions, sales_transactions, build_rfm, segment_customers, recommend_products, dataset_summary

@pytest.fixture
def sample():
    rows=[
      [1,"A","2024-01-01","P1","Home","Lamp",1,100,0,10,110,"Card","IN","DELIVERED"],
      [2,"B","2024-02-01","P2","Home","Chair",2,200,0,20,420,"Card","IN","SHIPPED"],
      [3,"C","2024-03-01","P3","Tech","Mouse",1,50,0,5,55,"PayPal","US","RETURNED"],
      [4,"D","2024-04-01","P4","Tech","Keyboard",1,75,0,7.5,82.5,"Card","US","DELIVERED"],
      [5,"E","2024-05-01","P5","Home","Desk",1,150,0,15,165,"Wire","GB","DELIVERED"]]
    cols=["order_id","customer_id","date","sku","category","product_name","qty","price","disc","tax","total","pay","country","status"]
    return load_transactions(pd.DataFrame(rows,columns=cols))

def test_validation(sample):
    assert len(sample)==5 and sample.date.dtype.kind=="M"

def test_returned_excluded(sample):
    assert len(sales_transactions(sample))==4
    assert dataset_summary(sample)["returned_orders"]==1

def test_rfm_kmeans(sample):
    segmented,meta=segment_customers(build_rfm(sample))
    assert len(segmented)==4 and segmented.segment.notna().all()
    assert meta["n_clusters"]>=1

def test_recommendations(sample):
    name,recs=recommend_products(sample,"Lamp",3)
    assert name=="Lamp" and not recs.empty and "similarity" in recs

def test_unknown_product(sample):
    name,recs=recommend_products(sample,"missing")
    assert name is None and recs.empty
