# Decisions

What we chose, why, and the number behind it. Updated after each step.

## Step 1: data (2026-11-28)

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

## Step 2: candidates and the slow search (2026-11-28)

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

## Step 3: checking the best models (2026-11-28)

**Shortlist: the top 10 models of each size, 20 in all** (`src/macro_pd/validate.py`, results in `results/validation.csv`).
Each top 10 is one family: the same variables at different lags and forms. Checking 10 shows whether a result holds across the family or only for one member.

**Classical assumption tests, on the 1987–2019 errors:**
- VIF at most 1.25, under both the usual cutoff of 5 and the strict one of 2.5. One candidate per group already kept overlapping variables apart. A strict cutoff suits this project: 132 quarters is little data, and stress scenarios move the variables in combinations history hasn't shown.
- Breusch–Pagan: 19 of 20 pass (p > 0.05). One pair fails at p = 0.04.
- Jarque–Bera: all 20 pass.
- Durbin–Watson: 0.17 to 0.38 in every model (rule: near 2). The errors are strongly autocorrelated: for the best pair, one quarter's error is 0.9 correlated with the next, because losses move slowly.

**Newey–West t-stats (4 lags) for significance.**
The usual t-stats treat each of the 132 quarters as new information, so at 0.9 correlation they're far too confident. For the best pair, t falls from 19.1 and 10.6 to 9.3 and 6.2, and stays above 5 when 12 quarters of correlation are allowed (7.2 and 5.4). Every variable in all 20 models stays significant (smallest t 3.6). Newey–West also covers the one failed Breusch–Pagan.

**Out-of-time test: fit on 1987–2019, predict 2020Q1–2026Q2, score with MAPE.**

| MAPE | 1987–2019 (training) | 2020Q1–2026Q2 | 2022Q1–2026Q2 |
|---|---|---|---|
| Best pair | 21.8% | 84.0% | 20.3% |
| Best triple | 17.4% | 106.8% | 23.2% |

- 2020–21 is 83% of the pair's test error. In 2020Q2 unemployment averaged 13% and the model predicted 5.33% against an actual 0.55%. Stimulus checks, extra unemployment benefits and loan payment pauses broke the usual link between job losses and loan losses. Any model built on 1987–2019 makes this mistake. Banks' CECL models, also built on history, called for big losses too: the big banks built large reserves in early 2020 and released most of them in 2021. Banks handle cases like this with adjustments outside the model (qualitative factors under CECL, post-model adjustments under IFRS 9).
- 2022 onward is also scored on its own, because most pandemic support had ended by the end of 2021. There the pair misses by 20% on average, about the same as on its training years (22%), so there's no sign of overfitting.
- Losses rose from 0.19% (2021Q4) to 0.68% (2024Q3). The model saw the rise coming but about a year late, since it uses the prime rate from a year earlier: it was too low 10 quarters in a row (2022Q4 to 2025Q1). Since 2024Q4 it has been within 0.08 points of the actual rate.

**Champion: the best pair, unemployment now + the prime rate's 4-quarter average from a year earlier. Challenger: the best triple, which adds VIX.**
VIX improves the fit on 1987–2019 but worsens both test scores. It spiked in 2020Q1 (82.7) and 2025Q2 (52.3) without losses following, as after 1987. Within the pairs, the champion is the one with the best training fit. Their test scores differ mostly through one episode (shorter rate lags caught the 2022 rise sooner; the best scores 14.2% from 2022), and choosing by test score would make the test part of the training. The test made one decision, pairs over triples, so its scores are slightly optimistic. The challenger stays for the scenarios step, to show how much the choice of model changes the stress losses.

**Tried, not adopted:**
- Last quarter's loss rate as an extra input, the usual fix when errors carry over. It removes most of the carry-over (Durbin–Watson 1.62), but in our pair it takes over unemployment's role: unemployment's coefficient drops to −0.006 (t −0.4). In a pair search with it built in, the best models miss by 31% or more from 2022, against 20%. A model where unemployment barely matters can't turn a stress scenario into losses.
- Spreads as candidates (Baa − 10-year and 10-year − 3-month). The best spread pair fits worse (adjusted R² 0.70 vs 0.76) and misses by 30–56% from 2022.

**Stable with more data.** Refitted on 1987–2025 without 2020–21 (148 quarters), the champion barely moves: unemployment 0.286 → 0.278, prime rate 0.101 → 0.099, Newey–West t 9.6 and 6.7. The relationship held over four years the model never saw, so the scenarios step can use this refit.

## Step 4: the fast search (2026-11-28)

**Same models and filters as the slow search, fitted in batches with numpy** (`fast_search` in `src/macro_pd/search.py`).
OLS is β = (XᵀX)⁻¹Xᵀy, and every model's XᵀX is a small piece of one 273 × 273 table: ZᵀZ for the intercept and all 272 candidates. That table is computed once. The search cuts out each model's piece, fits 100,000 models per numpy call, and keeps only the best 1,000 as it goes, so memory stays flat (about 330 MB at 4 variables).

| Variables | Models | Slow (statsmodels) | Fast (numpy) |
|---|---|---|---|
| 2 | 33,370 | 42 s | 0.1 s |
| 3 | 2,442,500 | 56 min | 2 s |
| 4 | 118,839,625 | about 2 days (estimated) | about 2 min |

**Identical results.** For 2 and 3 variables, the fast search returns the same top 1,000 as the slow one, in the same order, and adjusted R² agrees to about 12 decimal places.

**Tests** (`uv run pytest`, about 12 seconds, no saved files needed).
- 500 random models each for 2, 3 and 4 variables, fitted with `fit_batch` and with statsmodels: coefficients, t and adjusted R² agree.
- Both searches run live on every 8th candidate (34 of 272) for 2 and 3 variables: the same number of models and of passes, and the same top models in the same order.

A formula bug breaks every model, so random samples catch it as well as all 119 million would, and the slow search on all candidates would take an hour per test run. The first test alone isn't enough: on its first run the suite caught a bug in the search loop (a function used a variable that only existed when `search.py` was run directly, so earlier results were right only by luck), and only the search test could see it. Breaking adjusted R² on purpose (n − 1 → n) fails all 5 tests, and the loop bug fails the 2 search tests. An earlier version compared against the saved slow results; it was replaced so the tests can't go stale when the data changes.

**Best number of variables: 2.** More variables fit the training years better but do worse on the exam (best model of each size):

| Variables | MAPE 1987–2019 | MAPE 2020Q1–2026Q2 | MAPE 2022Q1–2026Q2 |
|---|---|---|---|
| 2 | 21.8% | 84.0% | 20.3% |
| 3 | 17.4% | 106.8% | 23.2% |
| 4 | 13.8% | 106.5% | 22.9% |

Across each top 10, the pairs score 83–85% and 14–20%, against 101–107% and 19–27% for 3 and 4 variables. The extra variables (VIX, then 2-year stock price growth) are market measures that swung in 2020 and 2025 without losses following. Out of 119 million models, the best forecaster has two variables, and the champion stays the best pair.

## Step 5: the Fed's 2026 scenarios (2026-11-30 to 2026-12-10)

**Inputs: the Fed's final 2026 scenario files** (baseline and severely adverse, 2026Q1–2029Q1), saved in `data/raw` like the FRED files.
Unemployment, interest rates and VIX are in the same units as ours and are copied in. Stock, house and CRE prices are on a different base (the Fed's stock index is the Dow Jones Total Market, about 67,500; ours is the OECD index, about 205), so the Fed's % change since 2025Q4 is applied to our own index. The Fed's site refuses Python's default user agent, so downloads send `macro-pd`.

**Each of the 30 validated models is refitted on 1987–2025 without 2020–21, then run through both paths.** The loss rate is added up over 2026Q1–2028Q1, the 9 quarters the Fed uses: each quarter's annual rate ÷ 4.

| Models | Baseline | Severe | Severe vs the Fed's 6.9% |
|---|---|---|---|
| Pairs (unemployment + a rate) | 1.2–1.3% | 3.9–4.1% | about −41% |
| + VIX | 1.2–1.3% | 5.6–5.8% | about −16% |
| + VIX + 2-year stock growth | 1.2–1.3% | 6.8–7.0% | about 0% |

The Fed's 6.9% is its own models' projection for the 32 largest banks (per bank from 0.7% to 20.7%; JPMorgan 6.7%), not a true value: a made-up scenario has none. The severe path is a 2008 replay in size (unemployment 4.5% to 10.0% vs 4.4% to 9.9%; house prices −30% vs −31%; CRE −39% vs −39%; stocks −58% vs −52%).

**Why 2020–21 stays out of the refit.** Unemployment hit 13% in 2020Q2 while losses stayed at 0.55%: stimulus, extra unemployment benefits and loan payment pauses kept borrowers paying. Kept in, those quarters teach the model that unemployment matters less. The pair's unemployment coefficient falls from 0.278 to 0.231 and its severe loss from 4.09% to 3.33%. The stress model's severe loss falls from 6.83% to 4.36%, partly because VIX's coefficient also shrinks (0.017 to 0.010) after its 2020 spike. The severe path is a 2008-style recession, not a pandemic with stimulus. The pandemic quarters stay in the out-of-time test.

**What drives the severe projection.** In the stress model's worst quarter (2027Q1) its loss rate is 4.50% a year, against 0.68% in 2025Q4. Roughly, unemployment (4.5% to 9.5%) multiplies losses by 3.4, VIX's 4-quarter average (32 to 68) by 1.9, and 2-year stock growth a year earlier (+28% to −25%) by 1.4. The prime rate a year earlier (7.8% to 5.5%) multiplies them by 0.8: the Fed cuts rates in a recession, and the model links lower past rates to lower losses. A coefficient's size says little on its own. VIX's is only 0.017 per point, but VIX moves 36 points here.

**2008 replay: every model predicts too little for a crisis of this size.** Fed the real 2008Q3–2010Q3 economy (unemployment 6.0% to 9.9% to 9.5%, the shape of the severe path), the best model of each size misses the real 5.6% loss by:

| How it was trained | Champion pair | Best + VIX | Best + VIX + stocks |
|---|---|---|---|
| Only before 2008 (to 2008Q2) | −53% | −30% | −26% |
| Everything except the 9 quarters | −40% | −29% | −16% |
| Same, plus 4 quarters dropped on each side | −48% | −37% | −22% |
| Everything, including 2008 | −29% | −18% | −9% |

Dropping 4 quarters on each side matters: losses are sticky, so the neighbouring quarters leak part of the crisis.

**The replay is in the code** (`replay` in `src/macro_pd/scenarios.py`). `refit` takes the windows to leave out (by default only 2020–21). `replay` trains without 2020–21 and 2007Q3–2011Q3, 131 quarters in all, then predicts 2008Q3–2010Q3 from the real economy. All 30 models are replayed, and `results/scenarios.csv` has each one's replayed loss and miss:

| Variables | Share of the real 5.62% predicted |
|---|---|
| 2 | 47–52% |
| 3 | 58–64% |
| 4 | 71–81% |

Without 2008, the pair's unemployment coefficient falls from 0.278 to 0.202: a model that hasn't seen a big crisis underrates how bad one gets.

**Why 2008Q3–2010Q3.** The recession officially ran from December 2007 to June 2009, but losses lag. A loan is charged off only after months of missed payments, and unemployment kept rising until late 2009, so losses peaked in 2010Q1 (3.02%). The window starts with unemployment at 6.0% and rising, the shape of the severe path. The worst 9 quarters on record, 2009Q1–2011Q1 (5.81%), start with unemployment already at 8.3%.

**Dropped: comparing the severe projection with the worst 9 quarters** (the `vs_2008_pct` column). It set losses projected for 2026–28 against real losses from 2009–11, a size check rather than a test, and its 5.81% sat next to the replay's 5.62% as a second "2008" number. The replay answers the question directly, with the same quarters on both sides.

**5 variables: tried, not adopted.** 4,051,002,500 models in 90 minutes (49.6 million pass). Every top-10 model is the 4-variable champion plus inflation or 2-year GDP growth, and adjusted R² rises only from 0.885 to 0.893. They score worse everywhere new data is involved: 104–119% on 2020–26 and 22–39% from 2022, against 104–107% and 19–27% for 4 variables. With Newey–West, the GDP term falls below 1.98 in 3 of the top 10 (smallest t 1.58), and VIF reaches 4.1. Inflation's 2022 surge pushed predictions to 0.50–0.55% while real losses were 0.21–0.33%. The search stops at 4 variables; 6 would mean 99 billion models for even less data per variable.

**Stress champion: the best 4-variable model**, unemployment now + the prime rate a year earlier + 2-year stock growth a year earlier + VIX's 4-quarter average (adjusted R² 0.885, smallest Newey–West t 5.17). It matches the Fed (6.8%) and comes closest to the real 2008 losses in every version of the replay. Its weakness is normal years: from 2022 it misses by 23% against the pair's 20%. For a stress test, the crisis checks weigh more, so the pair stays as the challenger and as the better model for calm years. The search that picked these variables saw 2008, so the replay flatters every model a little.

**Expected loss: the two scenarios weighted by probability** (CECL and IFRS 9; `expected_loss` in `src/macro_pd/scenarios.py`). A reserve covers the losses a bank expects, so each scenario's 9-quarter loss is weighted by how likely it is. IFRS 9 asks for an unbiased, probability-weighted amount, so the weight is a best guess of the odds, not a safety margin. The severe case gets 5%: our data hold one crisis of this size in about 40 years, roughly a 5% chance that one starts within 9 quarters. 10% is shown as a cautious alternative.

| Variables | Baseline | Severe | Expected, 5% severe | Expected, 10% severe |
|---|---|---|---|---|
| 2 | 1.21–1.34% | 3.87–4.09% | 1.35–1.48% | 1.48–1.61% |
| 3 | 1.20–1.32% | 5.60–5.83% | 1.43–1.54% | 1.66–1.75% |
| 4 | 1.16–1.29% | 6.81–6.95% | 1.45–1.57% | 1.74–1.84% |

The stress model expects 1.50% at 5% and 1.78% at 10%, against 1.22% in the baseline alone: a 1-in-10 chance of the severe case adds almost half. At 5% the three model sizes nearly agree. The choice of model matters more as the weight rises.

**Weight the losses, not the economy.** Running one blended economy (for example 95% baseline + 5% severe) through the model gives less:

| Model | Severe weight | Losses weighted | Economy blended | Blended is lower by |
|---|---|---|---|---|
| Pair | 5% | 1.48% | 1.41% | 5% |
| Pair | 10% | 1.61% | 1.49% | 7% |
| Stress model | 5% | 1.50% | 1.32% | 12% |
| Stress model | 10% | 1.78% | 1.43% | 20% |

The model is a straight line in the logit, so blending the economy blends the logits. That gives roughly a weighted geometric mean of the two losses (for the stress model at 10%, 1.22^0.9 × 6.83^0.1 ≈ 1.45), which is always below the weighted average. The gap grows with the distance between the two scenarios, so it is largest for the stress model. This is why IFRS 9 practice runs several scenarios and weights their losses: when losses respond non-linearly, one central scenario understates them. The check is `average_economy` in `scenarios.py`.

**The stress model is pinned by name** (`STRESS_MODEL`). It was chosen by judgment, from the Fed comparison and the 2008 replay, so a rerun shouldn't swap it silently. If another model of the same size moves to first place, the run prints a note. If the pinned model drops out of the top 10, the run stops with an error.

## Watch for later

- **Crisis backtest (2008).** Trained only on 1987–2006 and given the real 2007–2012 economy, the champion predicts 3.3% of losses over 2008–2010 against an actual 6.7% (peak 1.43% vs 3.02%). Even a search run only on pre-2007 data catches about two-thirds at best: 1987–2006 held only mild recessions. Expect stress projections on the low side for a crisis worse than anything in the data; the comparison with the Fed's own loss rate will show how far.
- Shorter rate lags did better from 2022 on (14% vs 20%). One rate-hiking cycle isn't enough to tell whether the rate effect really comes sooner.
- **Horizon.** The expected loss uses the Fed's 9 quarters. A CECL reserve covers each loan's remaining life, and IFRS 9 uses the next 12 months for loans whose risk hasn't risen much, so the numbers here are a simplification.
- Version 2: separate models per loan type (credit cards, business loans, commercial real estate, mortgages), as the Fed does. FRED has a charge-off rate for each.
