from ml.validation.metrics import metrics

def test_metrics_zero_error():
    m = metrics([10, 20], [10, 20])
    assert m["WAPE_pct"] == 0
    assert m["MAE"] == 0
