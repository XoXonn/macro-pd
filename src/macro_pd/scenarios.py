from urllib.request import Request, urlopen

import pandas as pd
import statsmodels.api as sm

from macro_pd.data import PROCESSED_DIR, RAW_DIR
from macro_pd.features import make_candidates, make_target
from macro_pd.search import RESULTS_DIR
from macro_pd.validate import to_rate

FED_URL = "https://www.federalreserve.gov/supervisionreg/files/2026_Final_{}_Domestic.csv"
FED_FILES = {
    "history": "Historic",
    "baseline": "Supervisory_Baseline",
    "severe": "Supervisory_Severely_Adverse",
}

JUMP_OFF = "2025-10-01"
PANDEMIC = ("2020-01-01", "2021-10-01")
CRISIS = ("2008-07-01", "2010-07-01")
BUFFER = ("2007-07-01", "2011-07-01")

FED_LOSS_RATE = 6.9
SEVERE_WEIGHTS = (0.05, 0.10)
STRESS_MODEL = "unemployment.lvl.lag0 + prime_rate.lvl.lag4 + stock_prices.g8.lag4 + vix.ma4.lag0"

SAME_UNITS = {
    "Unemployment rate": "unemployment",
    "3-month Treasury rate": "tbill_3m",
    "5-year Treasury yield": "treasury_5y",
    "10-year Treasury yield": "treasury_10y",
    "Mortgage rate": "mortgage_rate",
    "Prime rate": "prime_rate",
    "Market Volatility Index (Level)": "vix",
}

INDEXES = {
    "Dow Jones Total Stock Market Index (Level)": "stock_prices",
    "House Price Index (Level)": "house_prices",
    "Commercial Real Estate Price Index (Level)": "cre_prices",
}

def load_fed(name: str) -> pd.DataFrame:
    path = RAW_DIR / f"fed_2026_{name}.csv"
    if not path.exists():
        request = Request(FED_URL.format(FED_FILES[name]), headers={"User-Agent":"macro-pd"})
        path.write_bytes(urlopen(request).read())
    df = pd.read_csv(path)
    df.index = pd.PeriodIndex(df["Date"].str.replace(" ", ""), freq="Q").to_timestamp()
    return df

def with_scenario(history: pd.DataFrame, name: str) -> pd.DataFrame:
    path = load_fed(name)
    jump = load_fed("history").loc[JUMP_OFF]
    future = pd.DataFrame(index=path.index)
    for fed_col, col in SAME_UNITS.items():
        future[col] = path[fed_col]
    for fed_col, col in INDEXES.items():
        future[col] = history.loc[JUMP_OFF, col] * path[fed_col] / jump[fed_col]
    return pd.concat([history.loc[:JUMP_OFF], future])

def refit(cols: list[str], history: pd.DataFrame, drop=(PANDEMIC,)): 
    y, x = make_target(history), make_candidates(history)
    train = y.loc["1987-01-01":JUMP_OFF].index
    for start, end in drop:
        train = train[(train < start) | (train > end)]
    return sm.OLS(y.loc[train], sm.add_constant(x.loc[train, cols])).fit()

def project(cols: list[str], history: pd.DataFrame) -> pd.DataFrame:
    fit = refit(cols, history)
    out = {}
    for name in ("baseline", "severe"):
        x = make_candidates(with_scenario(history, name)).loc["2026-01-01":, cols]
        out[name] = to_rate(fit.params["const"] + x @ fit.params[cols])
    return pd.DataFrame(out)

def nine_quarter_loss(rates: pd.Series) -> float:
    return rates.loc["2026-01-01":"2028-01-01"].sum() / 4

def replay(cols: list[str], history: pd.DataFrame) -> float:
    fit = refit(cols, history, drop=(PANDEMIC, BUFFER))
    x = make_candidates(history).loc[CRISIS[0]:CRISIS[1], cols]
    return to_rate(fit.params["const"] + x @ fit.params[cols]).sum() / 4

def expected_loss(baseline, severe, w: float):
    return baseline * (1 - w) + severe * w

def average_economy(cols: list[str], history: pd.DataFrame, w: float) -> float:
    fit = refit(cols, history)
    mixed = (1 - w) * with_scenario(history, "baseline") + w * with_scenario(history, "severe")
    x = make_candidates(mixed).loc["2026-01-01":, cols]
    return nine_quarter_loss(to_rate(fit.params["const"] + x @ fit.params[cols]))




if __name__ == "__main__":
    history = pd.read_csv(PROCESSED_DIR / "quarterly.csv", index_col=0, parse_dates=True)
    models = pd.read_csv(RESULTS_DIR / "validation.csv")
    models = models[models["k"] <= 4]
    rows = []
    for k, model in zip(models["k"], models["models"]):
        cols = model.split(" + ")
        rates = project(cols, history)
        if not rows:
            print(rates.round(2))
        loss = {name: nine_quarter_loss(rates[name]) for name in rates}
        rows.append({"k": k, **loss, "replay": replay(cols, history), "model": model})
    table = pd.DataFrame(rows)
    actual = history["chargeoff_rate"].loc[CRISIS[0]:CRISIS[1]].sum() / 4
    table["vs_fed_pct"] = (table["severe"] / FED_LOSS_RATE - 1) * 100
    table["replay_miss_pct"] = (table["replay"] / actual - 1) * 100
    for w in SEVERE_WEIGHTS:
        table[f"expected_{round(w * 100)}pct"] = expected_loss(table["baseline"], table["severe"], w)
    table.to_csv(RESULTS_DIR / "scenarios.csv", index=False)
    print(table.round(2).to_string())

    best = table.set_index("model").loc[STRESS_MODEL]
    top = table.loc[table["k"] == best["k"], "model"].iloc[0]
    if top != STRESS_MODEL:
        print(f"\nNote: the top {best['k']:.0f}-variable model is now {top}. Review STRESS_MODEL.")
    print(f"\nStress model: {STRESS_MODEL}")
    print(f"Severe scenario, 9 quarters: Fed {FED_LOSS_RATE}% (32 big banks) | ours {best['severe']:.2f}% (all banks)")
    print(f"2008 crisis, 2008Q3-2010Q3: real {actual:.2f}% | ours {best['replay']:.2f}%")
    for w in SEVERE_WEIGHTS:
        print(f"Expected loss, {w:.0%} chance of severe: {best[f'expected_{round(w * 100)}pct']:.2f}%")
