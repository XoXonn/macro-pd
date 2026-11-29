import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from macro_pd.features import load_training_data
from macro_pd.search import RESULTS_DIR, fast_search, fit_batch, prepare

def test_fit_batch_matches_statsmodels():
    y, x = load_training_data()
    data = prepare(y, x)
    for model in pd.read_csv(RESULTS_DIR / "naive_k3.csv")["model"].head(20):
        names = model.split(" + ")
        cols = np.array([[x.columns.get_loc(c) + 1 for c in names]])
        beta, t, adj_r2 = fit_batch(cols, *data)
        fit = sm.OLS(y, sm.add_constant(x[names])).fit()
        assert np.allclose(beta[0], fit.params.iloc[1:])
        assert np.allclose(t[0], fit.tvalues.iloc[1:])
        assert np.isclose(adj_r2[0], fit.rsquared_adj)

@pytest.mark.parametrize("k", [2, 3])
def test_fast_search_matches_naive(k):
    y, x = load_training_data()
    fast, _, _ = fast_search(y, x, k)
    naive = pd.read_csv(RESULTS_DIR / f"naive_k{k}.csv")
    assert fast["model"].tolist() == naive["model"].tolist()
    assert np.allclose(fast["adj_r2"], naive["adj_r2"])