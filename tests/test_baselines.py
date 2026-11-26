from ml.models.baselines import seasonal_naive, croston_sba

def test_seasonal_naive_nonnegative():
    p = seasonal_naive([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 19)
    assert len(p) == 19
    assert (p >= 0).all()

def test_croston_all_zero():
    p = croston_sba([0, 0, 0], 5)
    assert len(p) == 5
    assert (p == 0).all()
