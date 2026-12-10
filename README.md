# macro-pd

Which US economic variables predict bank loan losses, and how large would those losses be under the Federal Reserve's 2026 stress-test scenarios?

This project answers that from free public data. It searches billions of regression models of the US bank charge-off rate, checks the best ones the way a model validation team would, and runs them through the Fed's baseline and severely adverse scenarios. The framing is forward-looking credit loss, as in CECL and IFRS 9.

## Results

Losses over the Fed's 9-quarter horizon (2026Q1–2028Q1), as % of loans, for the 10 best models of each size:

| Models | Baseline | Severely adverse |
|---|---|---|
| Unemployment + an interest rate | 1.2–1.3% | 3.9–4.1% |
| + VIX | 1.2–1.3% | 5.6–5.8% |
| + VIX + 2-year stock price growth | 1.2–1.3% | **6.8–7.0%** |
| *The Fed's own projection (32 largest banks)* | | *6.9%* |

- **Stress model:** unemployment now, the prime rate a year earlier, 2-year stock price growth a year earlier, and VIX's 4-quarter average. It projects **6.8%** in the severe scenario, against the Fed's 6.9%.
- **Calm-years model:** unemployment now and the prime rate's 4-quarter average from a year earlier. It predicts 2022–2026 best (20% average miss), but it is the mildest under stress (4.1%).
- **Every model predicts too little for a crisis the size of 2008.** Trained on all data except 2008Q3–2010Q3 (and 4 quarters on each side), then given that period's real economy, the stress model misses the real 5.6% loss by 22%, and the calm-years model by 48%.
- **Expected loss (CECL / IFRS 9): 1.50% over the 9 quarters** with a 5% chance of the severe scenario, or 1.78% with a 10% chance (stress model). The losses of the two scenarios are weighted. Running one blended economy through the model instead would give 12–20% less, because losses grow faster than the economy worsens.

The severe scenario is about as harsh as 2008: unemployment rises from 4.5% to 10.0%, house prices fall 30%, commercial real estate falls 39% and stocks fall 58%.

## How it works

| Step | File | What it does |
|---|---|---|
| 1. Data | `src/macro_pd/data.py` | Downloads 19 FRED series and turns each into one value per quarter, using the Fed's own rules (average; highest close for VIX; end of quarter for stocks). |
| 2. Features | `src/macro_pd/features.py` | The target is the logit of the charge-off rate on all loans at US commercial banks (`CORALACBS`). The candidates are 272 versions of the 16 US variables in the Fed's scenarios: levels, changes, growth rates and 4-quarter averages, lagged 0 to 4 quarters, in 12 groups. |
| 3. Search | `src/macro_pd/search.py` | Fits every model with 2 to 5 candidates, one per group, on 1987–2019. Keeps those with the expected signs and every \|t\| above 1.98, ranked by adjusted R². |
| 4. Validation | `src/macro_pd/validate.py` | VIF, Breusch–Pagan, Durbin–Watson, Jarque–Bera, Newey–West t-statistics, and an out-of-time test on 2020–2026. |
| 5. Scenarios | `src/macro_pd/scenarios.py` | Refits each model on 1987–2025 without 2020–21, joins the Fed's scenario paths to real history, and adds up the projected losses over 9 quarters. Then replays 2008: trains without 2007Q3–2011Q3 and predicts 2008Q3–2010Q3 from the real economy. Last, weights the two scenarios into one expected loss. |

### The fast search

Fitting models one by one with statsmodels takes about 1.4 ms each. The fast search computes ZᵀZ for all 272 candidates once; each model's XᵀX is a small piece of it. It then solves 100,000 models per numpy call and keeps only the best 1,000 as it goes, so memory stays flat.

| Variables | Models | statsmodels | Fast search |
|---|---|---|---|
| 2 | 33,370 | 42 s | under 1 s |
| 3 | 2,442,500 | 56 min | 4 s |
| 4 | 118,839,625 | about 2 days (estimated) | 2 min |
| 5 | 4,051,002,500 | about 2 months (estimated) | 90 min |

`tests/test_search.py` checks the fast search against statsmodels without any saved files. It fits 500 random models of each size both ways, and it runs the slow and fast searches side by side on a smaller candidate set and compares the results model for model.

## Key decisions

Every choice, with its reason and the number behind it, is in [`docs/decisions.md`](docs/decisions.md). The main ones:

- **Only variables the Fed gives a path for.** A model is used by feeding in the scenario's values, so a variable without a path can't be used. This is also why PCE and the 2-year yield are left out.
- **The target is modelled as a logit,** so predictions always stay between 0% and 100%.
- **The pandemic quarters (2020–21) are left out of the final refit.** Unemployment hit 13% while losses fell, because of stimulus and loan payment pauses. Keeping them would teach the model that unemployment matters less, and shrink the stress losses. They stay in the out-of-time test.
- **More variables fit the past better but predicted 2020–2026 worse.** Five variables were tried and dropped: they fit slightly better and forecast worse, with weaker t-statistics.
- **The expected loss weights the two scenarios' losses**, with 5% on the severe one (one crisis this size in about 40 years of data) and 10% as a cautious case. It doesn't run one blended economy, which would understate the loss by up to 20%.
- **The stress model is pinned by name.** It was chosen by judgment, so a rerun can't swap it silently: the run flags any other model that moves to first place.

## Limitations

- The charge-off rate is roughly PD × LGD, not a probability of default.
- It covers all US commercial banks, while the Fed's 6.9% covers its 32 largest banks, so the comparison is a ballpark.
- 132 training quarters is little data, and model errors carry over from quarter to quarter. Newey–West t-statistics are used for that reason.
- The search that chose the variables had seen 2008, so the 2008 replay flatters every model a little.
- The expected loss covers the Fed's 9 quarters. A CECL reserve covers each loan's remaining life, and IFRS 9 uses 12 months for loans whose risk hasn't risen much.

## Run it

```
uv sync
uv run python -m macro_pd.data        # download and build the quarterly table
uv run python -m macro_pd.search 3    # fast search with 3 variables (add --naive for statsmodels)
uv run python -m macro_pd.validate    # tests and the out-of-time check
uv run python -m macro_pd.scenarios   # the Fed's 2026 scenarios, the 2008 replay and the expected loss
uv run pytest
```

Raw data is committed in `data/raw` as a dated snapshot (FRED revises past values).

## Next

- A write-up of the method and results.
- Version 2: separate models for credit cards, mortgages, commercial real estate and business loans.

## Data

- [FRED](https://fred.stlouisfed.org), Federal Reserve Bank of St. Louis: charge-off and delinquency rates and the macro series.
- [Federal Reserve 2026 stress test](https://www.federalreserve.gov/supervisionreg/dfa-stress-tests-2026.htm): the final supervisory scenarios and the published results.
