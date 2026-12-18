# Trading costs: deducted afterwards or seen by the optimizer

`factorpipe.costs.cost_study` compares two ways of charging a linear fee on the same
signal, on a synthetic panel with decisions formed on `Panel.tradable`. It is opt-in:
nothing in the default (`mode="legacy"`) path, the published results or `results/` uses it.

    uv run python scripts/cost_study.py

- **posthoc (A).** The optimizer runs once with no trading cost. The holdings are kept
  and the fee is deducted afterwards: `net = gross - fee * traded notional`. This is
  first order in the fee: a book that paid it would have a lower NAV and slightly
  different drifted weights. The size of that difference is not measured here.
- **cost_aware (B).** The optimizer runs again at each fee with
  `fee * sum(|w - w_pretrade|)` in its objective, and the engine charges the same fee on
  what it trades.

All other settings are equal in A and B and at every fee. They are the defaults of
`MvoPortfolio` and were not chosen from these results.

## Conventions

**Timing.** The decision at the close of month `t` reads rows dated `t` or earlier.
`w_pretrade[t]` is the book at that close as fractions of NAV, after the returns of
month `t` (drifted weights; `BacktestRun.weights.loc[t]`). The order moves the book to
`w_target[t]` at the close-of-`t` price and the position earns the returns of `t+1`.
The engine books the trade, its turnover and its fee in bar `t+1`, so the fee of the
rebalance decided at `t` comes out of the return of month `t+1`.

**Turnover and fee units.** For one rebalance, summing over assets (cash is not one):

| quantity | definition |
| --- | --- |
| traded notional / NAV (two-way) | `sum(abs(w_target - w_pretrade))` |
| one-way turnover | `0.5 * sum(abs(w_target - w_pretrade))` |
| cost of the rebalance / NAV | `fee per dollar traded * two-way` = `2 * fee per dollar traded * one-way` |

Fees are quoted in **basis points per dollar traded**. A fee of `x` bps per dollar traded
is `2x` bps per unit of one-way turnover; every table carries both. The grid is 0, 5,
10, 20, 40, 80 bps per dollar traded (0 to 160 bps per unit of one-way turnover).

**First trade.** The entry out of cash is charged on its whole notional,
`sum(abs(w_target))`, and counts as half of that in one-way turnover.

**Annual figures** are 12 times a monthly arithmetic mean, so `gross - cost drag = net`
exactly; Sharpe ratios are multiplied by `sqrt(12)`. Every series covers the same
months, from the first fill of the zero-cost run to the end of the panel.

**Break-even** is the lowest fee at which net return (or net Sharpe) reaches zero, by
linear interpolation between the two grid fees around it. Nothing is extrapolated; the
status is `crossed`, `not_positive_at_zero_fee`, `no_crossing_in_grid` or `undefined`.
A value of exactly zero counts as reached, so a cost-aware book that stops trading at a
grid fee is reported as crossing there. For Sharpe the interpolation is approximate.

**Intervals** are stationary-bootstrap 95% intervals (2,000 draws, seed 0). The
difference B minus A resamples the same months for both series.

**Gaps.** `gap_execution` has no default. A held position with no return at `t+1` is
closed under the named rule and counted in `gap_events`; without a rule the run raises
`ExecutionPolicyError`. Under `liquidate_at_last_close` the closure pays no fee and adds
no turnover. The rule is the same in A and B but its effect is not: the book that holds
more into gaps has more trading left uncharged. `gap_weight_closed` is the sum of the
absolute weights closed; `gap_events` also counts records of negligible size.

## Output

Seed 2026, 200 assets, 180 months, equal-weight combination of the two planted factors,
`liquidate_at_last_close`; 155 months of returns.

| fee, bps per dollar traded | fee, bps per unit one-way turnover | approach | gross %/yr | net %/yr | cost drag %/yr | one-way turnover %/mo, mean | one-way turnover %/mo, median | net Sharpe, annualized | 95% CI | gross exposure, mean | gap weight closed, sum |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0 | 0 | posthoc | 9.03 | 9.03 | 0.00 | 38.47 | 38.87 | 1.41 | 0.95 to 1.89 | 1.67 | 1.01 |
| 0 | 0 | cost_aware | 9.03 | 9.03 | 0.00 | 38.47 | 38.87 | 1.41 | 0.95 to 1.89 | 1.67 | 1.01 |
| 5 | 10 | posthoc | 9.03 | 8.57 | 0.46 | 38.47 | 38.87 | 1.34 | 0.88 to 1.82 | 1.67 | 1.01 |
| 5 | 10 | cost_aware | 8.94 | 8.61 | 0.33 | 27.25 | 26.92 | 1.32 | 0.86 to 1.80 | 1.64 | 0.97 |
| 10 | 20 | posthoc | 9.03 | 8.11 | 0.92 | 38.47 | 38.87 | 1.27 | 0.81 to 1.75 | 1.67 | 1.01 |
| 10 | 20 | cost_aware | 8.86 | 8.36 | 0.50 | 20.77 | 20.34 | 1.27 | 0.79 to 1.74 | 1.62 | 0.97 |
| 20 | 40 | posthoc | 9.03 | 7.18 | 1.85 | 38.47 | 38.87 | 1.12 | 0.66 to 1.60 | 1.67 | 1.01 |
| 20 | 40 | cost_aware | 9.21 | 8.56 | 0.65 | 13.53 | 13.01 | 1.35 | 0.85 to 1.83 | 1.55 | 0.93 |
| 40 | 80 | posthoc | 9.03 | 5.34 | 3.69 | 38.47 | 38.87 | 0.83 | 0.36 to 1.30 | 1.67 | 1.01 |
| 40 | 80 | cost_aware | 7.68 | 7.03 | 0.65 | 6.80 | 6.04 | 1.32 | 0.84 to 1.79 | 1.28 | 0.75 |
| 80 | 160 | posthoc | 9.03 | 1.65 | 7.39 | 38.47 | 38.87 | 0.26 | -0.24 to 0.74 | 1.67 | 1.01 |
| 80 | 160 | cost_aware | 4.89 | 4.45 | 0.44 | 2.29 | 1.65 | 1.31 | 0.78 to 1.84 | 0.71 | 0.38 |

Mean traded notional is twice the mean one-way turnover (76.93% of NAV a month at a
zero fee). Gross exposure is the mean of `sum(abs(w))` at the monthly close and gap
weight closed is summed over the window, both in units of NAV. Returns are per unit of
NAV: the cost-aware book at 80 bps earns its 4.45% on 0.71 of gross exposure, the
post-hoc book its 1.65% on 1.67.

| fee, bps per dollar traded | net Sharpe, cost_aware minus posthoc | paired 95% CI | share of draws not positive |
| ---: | ---: | --- | ---: |
| 0 | 0.000 | 0.000 to 0.000 | 1.000 |
| 5 | -0.015 | -0.116 to 0.078 | 0.623 |
| 10 | 0.001 | -0.172 to 0.176 | 0.502 |
| 20 | 0.225 | -0.062 to 0.543 | 0.058 |
| 40 | 0.489 | 0.101 to 0.921 | 0.006 |
| 80 | 1.052 | 0.550 to 1.583 | 0.000 |

Break-even: `no_crossing_in_grid` for both approaches and both metrics. For fixed
holdings net return is linear in the fee and reaches zero at 97.8 bps per dollar traded
(195.6 bps per unit of one-way turnover); that is the formula
`gross / (12 * mean traded notional)`, not a grid result.

## What this does not show

- One synthetic panel and one seed. The planted factors are persistent and the fee is
  the only friction, so the size of the gap between A and B says nothing about real data.
- The interval of the difference excludes zero only at 40 and 80 bps per dollar traded.
- The fee is linear and equal across assets: no spread by asset, impact, borrow fee or
  capacity limit.
- Cost-aware gross return is not monotone in the fee (9.21% at 20 bps); the path of
  holdings changes with the fee and one sample is noisy.
- Gap closures pay no fee under `liquidate_at_last_close`: 1.01 of NAV in total for A
  and 0.38 for B at 80 bps, against about 119 of NAV traded by A over the window.
- `gap_execution="assumed_return"` was not run.
