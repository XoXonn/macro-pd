import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from macro_pd.data import PROCESSED_DIR
from macro_pd.features import TRAIN_END, TRAIN_START, make_candidates, make_target
from macro_pd.search import RESULTS_DIR

TEST_START = "2020-01-01"
POST_COVID = "2022-01-01"

def load_all() -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    df = pd.read_csv(PROCESSED_DIR / "quarterly.csv", index_col=0, parse_dates=True)
    return make_target(df), make_candidates(df), df["chargeoff_rate"]

def to_rate(z: pd.Series):
    return 100 / (1 + np.exp(-z))

def mape(pred: pd.Series, actual: pd.Series) -> float:
    return float((abs(pred-actual) / actual).mean() * 100)

def check_model(cols: list[str], y, x, rate) -> tuple[dict, pd.Series]:
    x_train = sm.add_constant(x.loc[TRAIN_START:TRAIN_END, cols])
    ols = sm.OLS(y.loc[TRAIN_START:TRAIN_END], x_train)
    fit = ols.fit()
    nw = ols.fit(cov_type="HAC", cov_kwds={"maxlags": 4})

    pred = to_rate(fit.params["const"] + x[cols] @ fit.params[cols])
    train = rate.loc[TRAIN_START:TRAIN_END]
    test = rate.loc[TEST_START:].dropna()
    post_covid = test.loc[POST_COVID:]

    stats = {
        "adj_r2": fit.rsquared_adj,
        "max_vif": max(variance_inflation_factor(x_train, i) for i in range(1, len(cols) + 1)),
        "bp_p": het_breuschpagan(fit.resid, x_train)[1],
        "dw": durbin_watson(fit.resid),
        "jb_p": jarque_bera(fit.resid)[1],
        "min_t_nw": nw.tvalues[cols].abs().min(),
        "mape_train": mape(pred[train.index], train),
        "mape_test": mape(pred[test.index], test),
        "mape_post_covid": mape(pred[post_covid.index], post_covid),
    }
    return stats, pred[test.index]

if __name__ == "__main__":
    y, x, rate = load_all()
    path = pd.DataFrame({"actual": rate.loc[TEST_START:].dropna()})
    rows = []
    for k in (2,3,4,5):
        top = pd.read_csv(RESULTS_DIR / f"fast_k{k}.csv").head(10)
        for i, model in enumerate(top["model"]):
            stats, pred = check_model(model.split(" + "), y, x, rate)
            rows.append({"k": k, **stats, "models":model})
            if i == 0:
                path[f"best_k{k}"] = pred

    table  = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "validation.csv", index=False)
    print(table.round(2).to_string())
    print(path.round(2).to_string())