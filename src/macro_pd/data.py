"""Download FRED series and line them up as one quarterly table."""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

SERIES = {
    #targets
    "CORALACBS": "chargeoff_rate",
    "DRALACBS": "delinquency_rate",

    #macro : 16 US variables in the Fed's stress test scnearios (excluding 12 international var)
    "GDPC1": "real_gdp",
    "GDP": "nominal_gdp",
    "DSPIC96": "real_income",
    "DSPI": "nominal_income",
    "UNRATE": "unemployment",
    "CPIAUCSL": "cpi",
    "TB3MS": "tbill_3m",
    "GS5": "treasury_5y",
    "GS10": "treasury_10y",
    "BAA": "baa_yield",
    "MORTGAGE30US": "mortgage_rate",
    "MPRIME": "prime_rate",
    "BOGZ1FL075035243Q": "house_prices",
    "BOGZ1FL075035503Q": "cre_prices",
    "SPASTT01USM661N": "stock_prices",
    "VIXCLS": "vix",
    "VXOCLS": "vxo",
}

QUARTERLY_RULE = {
    "VIXCLS": "max", 
    "VXOCLS": "max",
    "SPASTT01USM661N": "last",
}

def load_series(series_id: str) -> pd.Series:
    path = RAW_DIR / f"{series_id}.csv"
    if not path.exists():
        urlretrieve(FRED_URL.format(series_id), path)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.iloc[:, 0].dropna()

def to_quarterly(s: pd.Series, how: str = "mean") -> pd.Series:
    quarters = s.resample("QS")
    values = quarters.agg(how)
    counts = quarters.count()
    if counts.iloc[-1] < counts.median():
        values = values.iloc[:-1]
    return values

def build_dataset() -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    columns = {}
    for series_id, name in SERIES.items():
        how = QUARTERLY_RULE.get(series_id, "mean")
        columns[name] = to_quarterly(load_series(series_id), how)
    df = pd.DataFrame(columns)
    df["vix"] = df["vix"].fillna(df.pop("vxo"))
    df = df.loc["1980":]
    df.index.name = "date"
    return df

if __name__ == "__main__":
    df = build_dataset()
    PROCESSED_DIR.mkdir(parents=True,exist_ok=True)
    df.to_csv(PROCESSED_DIR / "quarterly.csv")
    print(df.tail(3).T)
    print(df.notna().sum())