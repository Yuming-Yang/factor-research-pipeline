# Point-in-time and sample-window audit

What each published statistic is computed over, and whether a history built today matches the history that could have been built at an earlier date. Everything here is reproduced by one offline command:

```bash
uv run python scripts/window_audit.py
```

It uses synthetic inputs, `results/in_sample.json`, and the trial ledger as committed in `4d680c6` (read with `git show`). No security-level data was read, no real-data script was run, the holdout file was not opened, and no published output was changed. Pipeline defaults are unchanged; the code added is `factorpipe.prefix`, `factorpipe.windows` and the script.

## Prefix invariance

A build is prefix invariant if adding later rows to the input leaves every earlier month of the output unchanged. `factorpipe.prefix` builds the panel twice from one synthetic CRSP table, once cut at month 36 (2002-12) and once with all 54 months, and reports the first date at which each layer differs on the dates and securities both builds share. Forty securities are stable; one more (permno 9001) differs by scenario.

| Scenario | Listed | Investable | Industry | Risk exposures | Weights |
| --- | --- | --- | --- | --- | --- |
| Stable control | none | none | none | none | none |
| SIC code changes after the cutoff | none | none | 2000-01 (36 cells) | 2000-01 (70 cells) | 2002-01 |
| Longer listing spell after a gap, after the cutoff | 2000-07 (12 cells) | 2000-07 (11 cells) | 2000-07 (label missing) | 2000-07 | 2002-01 |

2002-01 is the first date with weights in either build (24 months of factor returns are needed first), so weights differ from the first date they exist. The diagnostic loosens the position cap to 25%, because the default 2% cap binds on every one of 41 securities and would hide the risk model; the pipeline default is not changed.

Two rules in `crsp_panel` cause this:

- **Industry is the last SIC code in the table**, applied to every month. A code change in 2003 relabels 2000.
- **A security keeps its longest unbroken spell.** A 16-month spell that starts in 2003 removes a 12-month spell from 2000 that the earlier build kept.

Whether, and how much, either rule affected the published real-data results is **not measured here**; that needs the licensed data. The diagnostic shows the mechanism only.

### Causal references

`asof_industry` labels each month with the latest SIC code dated on or before it. On the SIC scenario it is identical in both builds through the cutoff: manufacturing through 2002-12, finance from 2003-01.

`first_spell` keeps the first unbroken spell and nothing after its first gap. It never revises an earlier month, at the price of the later history:

| Rule | Kept through cutoff, short build | Kept through cutoff, long build | Kept in total, long build | Rows |
| --- | --- | --- | --- | --- |
| Longest spell (pipeline) | 12 | 0 | 16 | 28 |
| First spell | 12 | 12 | 12 | 28 |

Neither rule fills the gap: no return and no delisting return is invented for a missing month. Keeping both spells would need a return over the gap, which the data does not give. The default build does not use them; the opt-in build below does.

## Opt-in causal build

`crsp_panel(crsp, mode="causal")` and `build_panel(raw, mode="causal")` use both references. The default is `mode="legacy"`, which is unchanged, so published results are not affected; `scripts/run_real.py` still runs the legacy build.

| | Legacy (default) | Causal (opt-in) |
| --- | --- | --- |
| Industry | Last SIC code, one label per security | `Panel.industry_asof`: the latest code dated on or before each month |
| No code yet | `other`, replaced once a code appears | `unclassified` until a code appears, then that code from that month on |
| Risk industry columns | Labels present in the sample | Fixed list `INDUSTRY_UNIVERSE` plus `unclassified`, in a fixed order |
| Interrupted listing | Longest spell | First spell; `CrspPanel.lost_coverage` lists each dropped security-month range |
| Mask for scores, exposures and weights at `t` | `Panel.investable`: listed at `t` and `t+1` | `Panel.tradable`: listed, and in the universe, at `t` (`signal_mask="tradable"`) |
| Held position with no return at `t+1` | Treated as a delisting at zero return | `run_backtest` raises `ExecutionPolicyError` unless `gap_execution` is given; each event is in `BacktestRun.gap_events` |
| `restrict_to_universe` | Allowed | Raises `PanelError` |

Behaviour that follows from the table:

- **Exposures and weights use the label of each date.** `build_risk_history` reads `industry_asof` row by row. An industry column that has no member on a date is left out of that date's regression and has no factor return. A security whose column has fewer factor returns than the covariance window needs is not offered to the optimizer (`RiskHistory.covered`), so a new industry is not held until its factor has history.
- **No return is invented over a gap.** Months after the first gap stay missing. `forward_returns(h)` is missing, not cash-filled, when the window runs past the last month of an interrupted security.
- **Decisions at `t` read rows up to `t`.** `Panel.eligible` is the mask that `standardize`, `combine`, the single-factor evaluation, `build_risk_history` and the optimizer use. On a causal panel it is `Panel.tradable`, so a security with no row at `t+1` stays in the cross-section at `t`, and the last row of a sample is scored and gets weights. `Panel.investable` still exists and still reads `t+1`; the causal path does not form any decision on it.
- **Returns at `t+1` are labels and accounting only.** `forward_returns` at `s` is missing when any month of its window is missing. Combination weights, the trailing IC and the factor covariance at `t` use labels formed at `s` with `s + horizon + embargo <= t`, which are realized by `t`. A label on a causal panel reads its own window and nothing later: `Panel.interrupted` does not change it.
- **A held position with no return fails closed.** When a position decided at `t` has no bar at `t+1`, `run_backtest` raises `ExecutionPolicyError` unless the caller gave `gap_execution`. The check runs on the event, so it also fires at the end of coverage and in a sample cut inside a gap, where `Panel.interrupted` is empty. Two rules are offered, and both are assumptions recorded in the trial settings, not observed returns:

  | `gap_execution` | Treatment of the month `(t, t+1]` |
  | --- | --- |
  | `liquidate_at_last_close` | The position is closed at the close of `t`: a 0% return, no trade cost. A target not yet held is not bought. |
  | `assumed_return` with `gap_return=r` | The target weight is taken at the close of `t` with the usual trade cost, earns `r`, and is closed. |

  `BacktestRun.gap_events` has one row per event: decision date, gap date, asset, held weight, target weight, rule, assumed return and assumed profit. `Panel.returns` is not filled in, so the assumed part of a month's return can be separated from the observed part. A position whose target at `t` is zero is closed at the close of `t` without a rule. A delisting return recorded inside `t+1` is part of the row at `t+1` and is observed.
- **`Panel.tradable` and `Panel.investable` are separate.** `tradable[t]` reads rows up to `t` (listed, and in the universe). `investable[t]` also needs a return at `t+1`: it says a label exists, which is not known at `t`.
- **Pruning is refused.** `restrict_to_universe` drops securities that are never in the universe over the whole sample. Trailing beta is measured against the equal-weighted return of every column, so a security that enters later changes earlier betas, exposures and weights. A regression test pins this on the legacy build; the causal panel raises instead.

`tests/test_causal.py` builds each scenario twice (cut at 2002-12, and in full) through panel, risk model, optimizer and backtest, and requires zero differing cells on shared dates in all five layers:

| Scenario | Legacy | Causal |
| --- | --- | --- |
| Stable control | none | none |
| SIC code changes after the cutoff | differs | none |
| Longer spell after a gap | differs | none |
| New security in a new industry after the cutoff | extra industry column on every earlier date | none |
| No SIC code until after the cutoff | relabelled, `other` column disappears | none |
| Existing synthetic pipeline, constant as-of labels | n/a | exposures identical; weights within 1e-8 |

`tests/test_causal_decisions.py` compares two synthetic panels that are equal through `t` and differ only at `t+1`: one loses the `t+1` rows of the two largest positions held at `t` and of a security first listed at `t+1`. On every date up to `t`:

| Layer | Requirement |
| --- | --- |
| `tradable`, `eligible` | identical |
| Standardized factors, quantile groups, scores and combination weights of every method | identical |
| Risk exposures, factor and specific returns realized by `t`, factor covariance at `t` | identical |
| Quantile weights | identical |
| Mean-variance target weights, both risk models | within 1e-8 |

The same file compares a panel cut at `t` with the full panel, the three gap outcomes (no rule, liquidation, assumed return) on the pair and on a hand-built market, and a CRSP build whose held security has no row in the last month. The same pair on `signal_mask="investable"` moves the other securities' scores at `t`; that test is the counterexample.

### What the causal build does not guarantee

- **A return over a gap.** The engine never observes one. `liquidate_at_last_close` assumes the position could be sold at the last month-end price; `assumed_return` is whatever the caller supplies. Neither is tested against data.
- **A delisting in month `t` looks like any other last row.** The panel carries no delisting flag, so a security whose last row is `t` is tradable at `t`, can receive a weight, and raises a gap event at `t+1`. Under `liquidate_at_last_close` that position earns 0%, which is right for a security that has already delisted and an assumption otherwise. A real-data causal run therefore always needs a `gap_execution` rule.
- **A security that is tradable at `t` may have a stale price.** `tradable` means a row exists at `t`. Whether an order at that close could be filled is not modelled.
- **Legacy and directly built panels.** `signal_mask` defaults to `"investable"`. Only `build_panel(raw, mode="causal")`, `prefix.build(..., mode="causal")` and a `Panel` built with `signal_mask="tradable"` get the behaviour above. `tests/test_causal.py` still pins that an as-of panel left on `investable` reads `t+1`.
- **Bit-for-bit equality is tested on panels with the same columns.** The equal-weighted market return behind trailing beta is summed row by row on a causal panel, because `DataFrame.mean(axis=1)` moved earlier rows by one unit in the last place when a later row changed. Other cross-sectional sums go through NumPy on the full asset axis; the tests found no difference, which is not a proof for every layout.
- **Weights are compared with a tolerance.** The optimizer is iterative; a new security in an existing industry was seen to move earlier weights by about 2.5e-11. The scenario tests above happen to match exactly; the synthetic-pipeline test uses 1e-8.
- **The industry list is fixed in code.** It is the SIC division map plus `other`. A different classification needs its own declared list; `Panel` rejects a label outside the list.
- **A security alone in its industry column** has a factor return equal to its own residual return. The build is still prefix invariant, but that column's risk estimate is weak.
- **A gap is only known once the later row exists.** A sample cut inside the gap does not mark the security as interrupted. Decisions do not depend on that mark, and the execution check does not need it.
- **A true delisting and a gap are told apart only by a later row.** An interrupted security that later delists for good is still cut at its first gap.
- **Not covered:** the Compustat link, `point_in_time` and the size universe inside `build_panel` (the mode is passed through and tested, a truncation test of those steps is not), the `trees` method, MVO on the plain synthetic panel, and any real-data effect. No real-data result was rebuilt with the causal mode.

## Sample windows

| Statistic | Where | Window used | Finding |
| --- | --- | --- | --- |
| Method comparison (Sharpe, return, drawdown) | `scripts/run_real.py`, `pd.DataFrame(runs).dropna()` | 617 months common to all six methods, 1969-08 to 2020-12 | Equal window. Consistent. |
| Selection of the method to hold out | same table | same 617 months | Equal window. Consistent. |
| Ledger Sharpe ratios | `portfolio.py`, `run.active_returns` | Each backtest's own months: 665, 641, 663, 617, 641, 641 | Unequal windows. |
| Deflated-Sharpe hurdle | `sharpe.py`, variance of ledger Sharpe ratios, `ddof=1` | Inherits the unequal ledger windows | Published 0.3782; the common-window ratios give 0.3712. |
| CSCV / PBO | `pbo.py` | 608 of the 617 common months; the 9 oldest are dropped to fill 16 blocks of 38 | Equal across methods; 9 months shorter than the comparison table. |
| Turnover | `scripts/run_real.py`, `traded[traded > 0].mean()` | Each method's own full run | Unequal windows, shown next to common-window statistics. |
| Investability | `panel.py` | Listed at t and t+1 | Uses next month's listing by design; the last month is never investable. The causal build forms decisions on `tradable` instead. |

### Unequal starts can reverse a ranking

Monthly returns in percent; A starts two months before B.

| Month | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| A | −2 | −2 | 3 | 1 | 3 | 1 |
| B | | | 2 | 0 | 2 | 0 |

- A on its own six months: mean 2/3, sample variance 76/15, Sharpe 0.296.
- B on its own four months: mean 1, sample variance 4/3, Sharpe 0.866. **B ranks first.**
- On months 3 to 6, A has mean 2 and the same variance 4/3: Sharpe 1.732 against 0.866. **A ranks first.**

Control: drop months 1 and 2 from the input, and own-window and common-window ratios are equal, with A first in both.

### The two hurdles

The hurdle is the expected maximum Sharpe ratio of skill-free trials, given the number of trials and the variance of their Sharpe ratios. Both values use six trials and the same formula; only the six ratios differ.

| Input | Annual hurdle |
| --- | --- |
| Ledger at `4d680c6`: each backtest on its own 617 to 665 months | 0.3782 (matches `hurdle_annual` in `in_sample.json`) |
| `in_sample.json` method table: all six on the common 617 months | 0.3712 |

This reconciles the hurdle only. The deflated Sharpe ratio was **not** recomputed: it also needs the monthly returns of the selected strategy, which are not published and were not rebuilt. The difference of 0.007 is small against the selected strategy's published Sharpe ratio of 1.50.

## Limits

- Synthetic inputs show that the mechanisms exist, not how large they are in the real sample.
- The weight comparison depends on the loosened cap and on synthetic returns built to reverse, so that the optimizer holds positions.
- The frozen-ledger test is skipped in a shallow clone that lacks `4d680c6`.
