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

Neither rule fills the gap: no return and no delisting return is invented for a missing month. Keeping both spells would need a return over the gap, which the data does not give. Both functions are references for comparison and are not wired into the pipeline.

## Sample windows

| Statistic | Where | Window used | Finding |
| --- | --- | --- | --- |
| Method comparison (Sharpe, return, drawdown) | `scripts/run_real.py`, `pd.DataFrame(runs).dropna()` | 617 months common to all six methods, 1969-08 to 2020-12 | Equal window. Consistent. |
| Selection of the method to hold out | same table | same 617 months | Equal window. Consistent. |
| Ledger Sharpe ratios | `portfolio.py`, `run.active_returns` | Each backtest's own months: 665, 641, 663, 617, 641, 641 | Unequal windows. |
| Deflated-Sharpe hurdle | `sharpe.py`, variance of ledger Sharpe ratios, `ddof=1` | Inherits the unequal ledger windows | Published 0.3782; the common-window ratios give 0.3712. |
| CSCV / PBO | `pbo.py` | 608 of the 617 common months; the 9 oldest are dropped to fill 16 blocks of 38 | Equal across methods; 9 months shorter than the comparison table. |
| Turnover | `scripts/run_real.py`, `traded[traded > 0].mean()` | Each method's own full run | Unequal windows, shown next to common-window statistics. |
| Investability | `panel.py` | Listed at t and t+1 | Uses next month's listing by design; the last month is never investable. |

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
