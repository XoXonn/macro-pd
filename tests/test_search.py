"""The fast search must give the same answers as the slow statsmodels one."""

import numpy as np
import pytest
import statsmodels.api as sm

from macro_pd.features import VARIABLES, load_training_data
from macro_pd.search import fast_search, fit_batch, naive_search, prepare, variable_of


def random_models(X, k, n, seed=0):
    """n random models with k candidates, one per group, as column numbers in Z."""
    rng = np.random.default_rng(seed)  # fixed seed: the same models every run
    groups = {}
    for j, col in enumerate(X.columns, start=1):
        groups.setdefault(VARIABLES[variable_of(col)][0], []).append(j)
    names = sorted(groups)
    models = []
    for _ in range(n):
        picked = sorted(rng.choice(len(names), size=k, replace=False))
        models.append([rng.choice(groups[names[g]]) for g in picked])
    return np.array(models)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_fit_batch_matches_statsmodels(k):
    """500 random models fitted both ways: same coefficients, t and adjusted R2."""
    y, X = load_training_data()
    cols = random_models(X, k, 500)
    beta, t, adj_r2 = fit_batch(cols, *prepare(y, X))
    for i, row in enumerate(cols):
        fit = sm.OLS(y, sm.add_constant(X.iloc[:, row - 1])).fit()  # -1: Z's column 0 is the intercept
        assert np.allclose(beta[i], fit.params.iloc[1:])
        assert np.allclose(t[i], fit.tvalues.iloc[1:])
        assert np.isclose(adj_r2[i], fit.rsquared_adj)


@pytest.mark.parametrize("k", [2, 3])
def test_fast_search_matches_naive(k):
    """Both searches on every 8th candidate: same counts and the same top models."""
    y, X = load_training_data()
    X = X.iloc[:, ::8]  # every 8th candidate, so the slow search takes seconds
    slow, slow_models = naive_search(y, X, k)
    fast, fast_models, fast_passed = fast_search(y, X, k)
    assert fast_models == slow_models
    assert fast_passed == len(slow)
    top = slow[:1000]
    assert fast["model"].tolist() == [" + ".join(cols) for _, cols, _ in top]
    assert np.allclose(fast["adj_r2"], [adj for adj, _, _ in top])
