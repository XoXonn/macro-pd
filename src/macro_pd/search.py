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
    start = time.perf_counter()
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

def prepare(y: pd.Series, x: pd.DataFrame) -> tuple:
    Z = np.column_stack([np.ones(len(x)), x.to_numpy()])
    yv = y.to_numpy()
    tss = ((yv - yv.mean()) ** 2).sum()
    return Z.T @ Z, Z.T @ yv, yv @ yv, tss, len(yv)

def fit_batch(cols: np.ndarray, ZZ, Zy, yy, tss, n) -> tuple:
    idx = np.column_stack([np.zeros(len(cols), dtype=int), cols])
    A = ZZ[idx[:, :, None], idx[:, None, :]]
    b = Zy[idx]
    A_inv = np.linalg.inv(A)
    beta = (A_inv @ b[:, :, None])[:, :, 0]
    ssr = yy - (beta * b).sum(axis=1)
    dof = n - idx.shape[1]
    se = np.sqrt(ssr[:, None] / dof * np.diagonal(A_inv, axis1=1, axis2=2))
    t = beta / se
    adj_r2 = 1 - (ssr / dof) / (tss / (n - 1))
    return beta[:, 1:], t[:, 1:], adj_r2

def model_chunks(groups: dict[str, list[int]], k: int):
    for group_combo in itertools.combinations(sorted(groups), k):
        first, *rest = group_combo
        for col in groups[first]:
            grids = np.meshgrid(*(groups[g] for g in rest), indexing="ij")
            models = np.column_stack([np.full(grids[0].size, col)] + [g.ravel() for g in grids])
            for start in range(0, len(models), 100_000):
                yield models[start : start + 100_000]

def fast_search(y: pd.Series, x: pd.DataFrame, k: int, top: int= 1000):
    data = prepare(y,x)
    groups = {}
    for j, col in enumerate(x.columns, start=1):
        groups.setdefault(VARIABLES[variable_of(col)][0], []).append(j)
    expected = np.array([0] + [VARIABLES[variable_of(c)][2] for c in x.columns])
    t_crit = stats.t.ppf(0.975, df=len(y) - k - 1)

    best_adj, best_cols, best_t = np.empty(0), np.empty((0,k), dtype=int), np.empty((0,k))
    n_models = n_passed = 0
    start = time.perf_counter()
    for i, cols in enumerate(model_chunks(groups, k)):
        if i % 2000 == 0 and i:
            print(f"  {n_models:,} models, {time.perf_counter() - start:.0f}s", flush=True)
        beta, t, adj_r2 = fit_batch(cols, *data)
        ok = (np.sign(beta) == expected[cols]).all(axis=1) & (np.abs(t) > t_crit).all(axis=1)
        n_models += len(cols)
        n_passed += ok.sum()
        best_adj = np.concatenate([best_adj, adj_r2[ok]])
        best_cols = np.concatenate([best_cols, cols[ok]])
        best_t = np.concatenate([best_t, t[ok]])
        keep = np.argsort(-best_adj)[:top]
        best_adj, best_cols, best_t = best_adj[keep], best_cols[keep], best_t[keep]

    names = np.array(["const", *x.columns])
    table = pd.DataFrame(
        {
            "adj_r2": best_adj,
            "model": [" + ".join(names[c]) for c in best_cols],
            "t": [str(row.round(2).tolist()) for row in best_t],
        }
    )
    return table, n_models, n_passed

if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    naive = "--naive" in sys.argv
    y, x = load_training_data()
    start = time.perf_counter()

    if naive:
        results, n_models = naive_search(y, x, k)
        n_passed = len (results)
        top = results[:1000]
        table = pd.DataFrame(
            {
                "adj_r2": [r[0] for r in top],
                "model": [" + ".join(r[1]) for r in top],
                "t": [str(r[2].round(2).tolist()) for r in top],
            }
        )

    else:
        table, n_models, n_passed = fast_search(y, x, k)
    seconds = time.perf_counter() - start
    print(f"{n_models:,} models in {seconds:.1f}s, {n_passed:,} passed the filters")
    print(table.head(10).to_string())

    name = "naive" if naive else "fast"
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"{name}_k{k}.csv", index=False)
    print(f"saved the top {len(table)} to results/{name}_k{k}.csv")