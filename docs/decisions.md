# Decisions

What we chose, why, and the number behind it. Updated after each lesson.

## Lesson 1: data (2026-11-28)

**Target (Y): charge-off rate on all loans at US commercial banks** (`CORALACBS`, quarterly, from 1985).
It's the loss measure the Fed's stress test projects, so our scenario results can be compared with the Fed's. It equals net charge-offs × 4 / average loans: a yearly rate, roughly PD × LGD, not a PD. The delinquency rate (`DRALACBS`, loans 30+ days late) is kept as a second check.

**Candidate X: the 16 US variables in the Fed's 2026 stress-test scenarios.**
The model is used by feeding in the Fed's future path for each X, so a variable without a path can't be used. Two are stand-ins: Moody's Baa yield for the BBB yield (FRED's BBB series only starts in 2023), and the OECD broad US share price index for the Dow Jones total market index (not on FRED).

**Left out: PCE, the 2-year yield, industrial production, consumer sentiment, and the 12 international variables.**
The Fed gives no path for the first four, and little is lost: the 2-year yield is 0.995 correlated with a blend of the 3-month and 5-year yields, and real PCE growth is 0.92 correlated with real GDP growth. International was tested: on top of unemployment and house prices (R² 0.74, 1991–2019), UK GDP growth adds 0.03 and exchange rates 0 to 0.01. Euro area and Japan data on FRED start in the mid-1990s, and developing Asia isn't on FRED.

**House prices: the Fed's own index** (`BOGZ1FL075035243Q`, CoreLogic national, seasonally adjusted by Fed staff), not Case-Shiller.
It's the index the scenario is written in, and it starts in 1975 instead of 1987.

**Stocks: a broad index, not NASDAQ.**
NASDAQ is about half tech. Its yearly moves are 1.56× those of a broad index (correlation 0.74), and in the dot-com crash it fell 74% against 33%. The Fed's path is for the whole market.

**VIX: highest close in each quarter, VXO before 1990, 1987 spike kept.**
The Fed defines a quarter's VIX as its highest daily close. VXO, the older version, is 0.99 correlated with VIX and about 2% higher (1990–2021), so it fills 1986–89 without scaling. Black Monday (VXO 150 in 1987Q4) stays in: a year later the charge-off rate was 0.95%, below the 1.04% at the time, and 2020 repeated this (VIX 82.7, losses fell). Removing the spike almost doubles the VIX effect (0.0076 to 0.0143), which would push scenario projections too high.

**Training window: 1987Q1 to 2019Q4.**
VXO starts in 1986 and models use VIX from a year earlier. Losing 1985–86 costs little (charge-offs 0.80–1.14%, no recession), while starting in 1991 would lose the build-up to the 1990–91 recession. 2020 onward is kept back for the out-of-time test.

**Quarterly values: average by default, highest value for VIX, end of quarter for stocks** (the Fed's rules).
The last quarter is dropped if it has fewer data points than a normal quarter, so a partial quarter (like October 2026 alone) can't pass as a full one. 2025Q4 unemployment and CPI are November–December averages, because October 2025 was never published (government shutdown).

**Raw data is committed** (downloaded 2026-11-28).
FRED revises past data, so the raw CSVs are a dated snapshot that keeps results reproducible.

## Lesson 2: candidates and the slow search (2026-11-28)

**Target as a logit:** y = log(p / (1 − p)), with p the charge-off rate as a fraction.
Converted back, predictions always fall between 0% and 100%, and a shock adds more losses when losses are already high. In the training window y runs from −5.62 to −3.47, which is 0.36% (2006Q1) to 3.02% (2010Q1).

**Candidates: 272 versions of the 16 variables, in 12 groups.**
Series that keep growing (GDP, income, CPI, house, CRE and stock prices) enter only as % growth over 1 quarter, 1 year or 2 years, never as levels: their levels trend up and would fit losses by accident. Unemployment, rates and VIX enter as the level, the change over 1 quarter or 1 year, and the 4-quarter average. Each comes at lags of 0 to 4 quarters. 280 were built; 8 VIX versions were dropped because they'd need VIX before 1986.

**One candidate per group.**
Groups hold near-duplicates (real and nominal GDP, the 3-month and prime rates, the 5- and 10-year yields), so no model contains two of them. This avoids the worst multicollinearity before any VIF test.

**Expected signs.**
Growth in GDP, income, house prices, CRE prices and stocks lowers losses. Unemployment, inflation, interest rates, the Baa yield, mortgage rates and VIX raise them. A model with any coefficient of the wrong sign is dropped.

**Significance: |t| > 1.979** (5% two-sided, 129 degrees of freedom).
Comparing t with a cutoff gives the same answer as p < 0.05, and it's cheaper when fitting 100 million models. The intercept is always included and isn't filtered.

**No spreads yet.** Candidates are transforms of the 16 Fed variables only. A credit spread (Baa − 10-year) or term spread (10-year − 3-month) could be added later, since both can be built from scenario paths.

**Slow search, pairs:** 33,370 models in about 42 s (1.3 ms each), and 10,926 pass the filters.
Best: unemployment now + the prime rate's 4-quarter average from a year earlier, adjusted R² 0.762, t 19.1 and 10.6. At this speed, 3 variables (2,442,500 models) would take about an hour and 4 variables (118,839,625) about 2 days.

**Slow search, triples:** 2,442,500 models in 56 minutes (1.4 ms each), and 354,072 pass the filters.
Best: unemployment now + the prime rate from a year earlier + VIX's 4-quarter average, adjusted R² 0.834, t 20.1, 10.3 and 8.1. All of the top 10 follow the same pattern: unemployment now, a short-term rate (prime or 3-month) from 2 to 4 quarters earlier, and VIX's 4-quarter average. The best 1,000 of each search are saved in `results/`, so the searches don't have to be rerun.

## Watch for later

- 2020: unemployment averaged 13% in Q2 and VIX hit 82.7, but charge-offs stayed around 0.5% and then fell. Expect models to over-predict 2020–21 in the out-of-time test.
- t-stats near 19 are inflated: losses move slowly, so errors are correlated from quarter to quarter. Check in Lesson 3 (Durbin-Watson), and consider Newey-West standard errors.
