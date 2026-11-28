import numpy as np
import pandas as pd

from macro_pd.data import PROCESSED_DIR

TRAIN_START, TRAIN_END = "1987-01-01", "2019-10-01"

VARIABLES = {
    "real_gdp": ("output", "growth", -1),
    "nominal_gdp": ("output", "growth", -1),
    "real_income": ("income", "growth", -1),
    "nominal_income": ("income", "growth", -1),
    "unemployment": ("labor", "level", +1),
    "cpi": ("prices", "growth", +1),
    "tbill_3m": ("short_rates", "level", +1),
    "prime_rate": ("short_rates", "level", +1),
    "treasury_5y": ("long_rates", "level", +1),
    "treasury_10y": ("long_rates", "level", +1),
    "baa_yield": ("credit", "level", +1),
    "mortgage_rate": ("mortgage", "level", +1),
    "house_prices": ("housing", "growth", -1),
    "cre_prices": ("cre", "growth", -1),
    "stock_prices": ("stocks", "growth", -1),
    "vix": ("volatility", "level", +1),
}

LAGS = range(5)

def base_forms(s: pd.Series, kind: str) -> dict[str, pd.Series]:
    if kind == "growth":
        return {
            "g1": s.pct_change(1) * 100,
            "g4": s.pct_change(4) * 100,
            "g8": s.pct_change(8) * 100,
        }
    return {
        "lvl": s,
        "d1": s.diff(1),
        "d4": s.diff(4),
        "ma4": s.rolling(4).mean()
    }

def make_candidates(df: pd.DataFrame) -> pd.DataFrame:
    columns = {}
    for var, (group, kind, sign) in VARIABLES.items():
        for form, s in base_forms(df[var], kind).items():
            for lag in LAGS:
                columns[f"{var}.{form}.lag{lag}"] = s.shift(lag)
    return pd.DataFrame(columns)

def make_target(df: pd.DataFrame) -> pd.Series:
    p = df["chargeoff_rate"] / 100
    return np.log(p / (1-p))

def load_training_data() -> tuple[pd.Series, pd.DataFrame]:
    df = pd.read_csv(PROCESSED_DIR / "quarterly.csv", index_col=0, parse_dates=True)
    y = make_target(df).loc[TRAIN_START:TRAIN_END]
    x = make_candidates(df).loc[TRAIN_START:TRAIN_END]
    x = x.dropna(axis=1)
    return y, x

if __name__ == "__main__":
    y, x = load_training_data()
    print(f"y: {len(y)} quarters, {y.index[0].date()} to {y.index[-1].date()}")
    print(f"x: {x.shape[1]} candidates")
    groups = pd.Series([VARIABLES[col.split(".")[0]][0] for col in x.columns])
    print(groups.value_counts().sort_index())