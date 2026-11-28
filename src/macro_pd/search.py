import itertools
import time
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from macro_pd.data import ROOT
from macro_pd.features import VARIABLES, load_training_data

RESULTS_DIR = ROOT / "results"

def variable_of(col: str) -> str:
    return col.split(".")[0]

def naive_search(y: pd.Series, x: pd.DataFrame, k:int) -> tuple[list,int]:
    groups = {}
    for col in x.columns:
        group = VARIABLES[variable_of(col)][0]
        groups.setdefault(group, []).append(col)

    t_crit = stats.t.ppf(0.975, df=len(y) - k - 1)
    results = []
    n_models = 0
    for group_combo in itertools.combinations(sorted(groups), k):
        for cols in itertools.product(*(groups[g] for g in group_combo)):
            n_models += 1
            if n_models % 200_000 == 0:
                print(f" {n_models:,} models, {time.perf_counter() - start:.0f}s", flush=True)
            fit = sm.OLS(y, sm.add_constant(x[list(cols)])).fit()
            b = fit.params.iloc[1:].to_numpy()
            t = fit.tvalues.iloc[1:].to_numpy()
            expected = np.array([VARIABLES[variable_of(c)][2] for c in cols])
            if (np.sign(b) == expected).all() and (np.abs(t) > t_crit).all():
                results.append((fit.rsquared_adj, cols, t))
    results.sort(key=lambda r: r[0], reverse=True)
    return results, n_models

if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    y, x = load_training_data()
    start = time.perf_counter()
    results, n_models = naive_search(y, x, k)
    seconds = time.perf_counter() - start
    print(f"{n_models:,} models in {seconds:.0f}s, {len(results):,} passed the filters")
    for adj_r2, cols, t in results[:10]:
        print(f"{adj_r2:.3f} {' + '.join(cols)} t={t.round(1).tolist()}")

    top = results[:1000]
    table = pd.DataFrame(
        {
            "adj_r2": [r[0] for r in top],
            "model": [" + ".join(r[1]) for r in top],
            "t": [str(r[2].round(2).tolist()) for r in top],
        }
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"naive_k{k}.csv", index=False)
    print(f"saved the top {len(table)} to results/naive_k{k}.csv")