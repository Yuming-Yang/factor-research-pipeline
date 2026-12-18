# Risk model stress tests

Reproduce with `uv run python scripts/risk_stress_report.py`, which rewrites this file (about 40 seconds, no network or data files). The code is `src/factorpipe/stress.py`; the tests are `tests/test_stress.py`.

Every panel is synthetic and generated from a seed. Each run uses the causal build: decisions on `Panel.tradable`, as-of industry labels with a declared label set, and `gap_execution="liquidate_at_last_close"`. The panels have no delisting, so the gap rule is stated but never applied. The legacy default and the files under `results/` are not involved.

Timing: a row for decision date `t` pairs the variance forecast `w[t]' Sigma[t] w[t]` with the return `w[t] . r[t+1]`. `Sigma[t]` is built from exposures at `t` and from factor and specific returns realized in months up to `t`. Two books are measured on the same risk models: `mvo`, the optimizer's target weights, and fixed probe books that the optimizer does not choose.

These are single-seed results on one generator. They show how the model behaves in constructed cases and are not estimates of its behaviour on market data.

## (a) Regime shift

From month 96 of 156 all return volatilities are multiplied by 2.5 and the correlation between industry returns goes from 0 to 0.85. The calm panel uses the same draws without the shift. Volatilities are annualized; a ratio above 1 means risk was understated.

| panel | book | phase | months | ex-ante vol | realized vol | realized / ex-ante |
| --- | --- | --- | --- | --- | --- | --- |
| calm | mvo | before the shift | 71 | 5.3% | 4.4% | 0.83 |
| calm | mvo | months 1-12 after | 12 | 5.5% | 4.7% | 0.86 |
| calm | mvo | months 13-36 after | 24 | 5.5% | 4.1% | 0.74 |
| calm | mvo | months 37+ after | 24 | 5.4% | 3.9% | 0.73 |
| calm | equal_weight | before the shift | 71 | 8.6% | 9.1% | 1.06 |
| calm | equal_weight | months 1-12 after | 12 | 7.6% | 7.9% | 1.04 |
| calm | equal_weight | months 13-36 after | 24 | 7.6% | 9.8% | 1.28 |
| calm | equal_weight | months 37+ after | 24 | 7.8% | 9.3% | 1.19 |
| shift | mvo | before the shift | 71 | 5.3% | 4.4% | 0.83 |
| shift | mvo | months 1-12 after | 12 | 7.1% | 12.0% | 1.69 |
| shift | mvo | months 13-36 after | 24 | 10.4% | 9.6% | 0.92 |
| shift | mvo | months 37+ after | 24 | 10.9% | 8.4% | 0.77 |
| shift | equal_weight | before the shift | 71 | 8.6% | 9.1% | 1.06 |
| shift | equal_weight | months 1-12 after | 12 | 10.3% | 34.6% | 3.37 |
| shift | equal_weight | months 13-36 after | 24 | 20.3% | 33.2% | 1.64 |
| shift | equal_weight | months 37+ after | 24 | 29.9% | 37.8% | 1.27 |

| panel | book | max drawdown | forecast / true vol, first stressed month | stressed months to adapt | stressed months in sample |
| --- | --- | --- | --- | --- | --- |
| calm | mvo | -4.0% | n/a | n/a | 60 |
| calm | equal_weight | -14.0% | n/a | n/a | 60 |
| shift | mvo | -5.8% | 0.56 | 10 | 60 |
| shift | equal_weight | -58.8% | 0.21 | 47 | 60 |

Time to adapt is the number of stressed months a decision has seen when its forecast volatility first reaches 80% of the true volatility of the same weights, which the generator knows. The threshold is a choice.

## (b) Estimation window and shrinkage

A calm panel with 12 industries. The factor covariance is estimated over 60 or 24 months, with the pipeline's shrunk estimate or the sample covariance of the same rows. Condition number and minimum eigenvalue are those of the factor covariance. Turnover is one-way, per month, on target weights. Distance to reference is half the mean absolute weight difference from the standard-window shrunk run. `default` is the optimizer's default settings; `risk_sensitive` is {'gamma': 50.0, 'max_position': 0.05}.

| optimizer | window | covariance | condition number, median | condition number, max | min eigenvalue | turnover | distance to reference | gross exposure | realized / ex-ante | max solve level |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | standard | shrunk | 311 | 517 | 1.35e-05 | 0.492 | 0.000 | 2.00 | 0.83 | 0 |
| default | standard | sample | 558 | 936 | 9.47e-06 | 0.492 | 0.054 | 2.00 | 0.87 | 0 |
| default | short | shrunk | 208 | 529 | 1.34e-05 | 0.494 | 0.047 | 2.00 | 0.83 | 0 |
| default | short | sample | 1467 | 4363 | 1.26e-06 | 0.497 | 0.132 | 2.00 | 0.97 | 0 |
| risk_sensitive | standard | shrunk | 311 | 517 | 1.35e-05 | 0.173 | 0.000 | 0.66 | 0.79 | 0 |
| risk_sensitive | standard | sample | 558 | 936 | 9.47e-06 | 0.182 | 0.038 | 0.70 | 0.87 | 0 |
| risk_sensitive | short | shrunk | 208 | 529 | 1.34e-05 | 0.174 | 0.034 | 0.66 | 0.80 | 0 |
| risk_sensitive | short | sample | 1467 | 4363 | 1.26e-06 | 0.231 | 0.159 | 0.89 | 1.14 | 0 |

## (c) Thin and late-entering industries

An industry of 3 assets is present throughout, and one of 8 assets has no members until month 72. Bars count months from 0.

| fact | value |
| --- | --- |
| decision dates | 108 |
| late industry: first month listed (bar) | 72 |
| late industry: first decision offered to the optimizer (bar) | 96 |
| late industry: decisions listed but not offered | 24 |
| late industry: largest absolute weight once offered | 0.02 |
| thin industry: decisions offered | 108 |
| thin industry: largest absolute weight | 0.02 |
| factors in the model: fewest | 10 |
| factors in the model: most | 11 |
| factor-covariance window: months asked for | 60 |
| factor-covariance window: fewest months used | 24 |
| factor-covariance window: decisions with fewer months than asked | 36 |
| non-finite ex-ante variances | 0 |
| smallest eigenvalue of the asset covariance | 0.00117959 |
| smallest eigenvalue of the factor covariance | 2.19337e-05 |
| largest solve degradation level | 0 |
| positions with no return in the next month | 0 |

The risk model estimates the factor covariance from months in which every factor in the model has a return. The late industry's factor has none before its entry, so from the first decision that offers it the window holds only the months since the entry, for every book, and grows back to full length month by month. The ex-ante figures of this scenario include that shorter window. The same panel is not rerun here with a full window for comparison.

Prefix invariance: each row truncates the panel right after the cut-off bar, reruns, and compares every decision up to the cut-off with the full run. The differences are exact, not rounded.

| cut-off | bar | decisions compared | max weight difference | max ex-ante variance difference |
| --- | --- | --- | --- | --- |
| before the entry | 70 | 47 | 0 | 0 |
| late industry listed, not yet offered | 90 | 67 | 0 | 0 |
| late industry in the model | 102 | 79 | 0 | 0 |

## (d) Concentrated factor shock

In month 96 every asset of industry I00 gets an extra -25% return. `industry_tilt` is long that industry and short the rest. The forecast is the one made at the last decision before the shock month; the next column is the forecast one decision later.

| book | monthly ex-ante vol before | factor share | specific share | monthly ex-ante vol after |
| --- | --- | --- | --- | --- |
| mvo | 1.64% | 52.1% | 47.9% | 1.67% |
| industry_tilt | 5.21% | 92.3% | 7.7% | 6.19% |
| equal_weight | 2.21% | 94.3% | 5.7% | 2.19% |

The return of the shock month, split ex post with that month's cross-sectional regression into a factor part and a specific part that add up to it:

| book | shock-month return | in ex-ante vols | factor part | specific part |
| --- | --- | --- | --- | --- |
| mvo | 1.64% | 1.00 | 1.71% | -0.06% |
| industry_tilt | -26.25% | -5.04 | -26.25% | 0.00% |
| equal_weight | -2.78% | -1.26 | -2.78% | 0.00% |

No lookahead: over the 72 decisions before the shock month, the largest difference from a run on the same panel without the shock is 0 in weights and 0 in ex-ante variances.

## Known behaviour of the risk model

These come from the pipeline's risk model, which this stress test runs as it is.

- A factor that enters late shortens the factor-covariance window for every book, as measured in (c).
- The trailing beta is undefined for the first 11 months, so the beta factor's return in those months is zero, not missing, and those months count in the window of the earliest decisions. This lowers the beta factor's estimated volatility there. Its effect on the tables above was not measured.
