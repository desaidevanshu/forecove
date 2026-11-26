import numpy as np
from ml.validation.v2_metrics import regression_metrics

def test_v2_metrics_perfect_forecast():
    m = regression_metrics([10, 20, 30], [10, 20, 30])
    assert m["WAPE_pct"] == 0
    assert m["Bias_pct"] == 0
    assert m["MAE"] == 0
    assert m["RMSE"] == 0

def test_v2_metrics_nonnegative_predictions():
    m = regression_metrics([0, 10], [-5, 10])
    assert m["WAPE_pct"] == 0
