"""Trading costs on a causal panel: deducted afterwards, or seen by the optimizer.

Two ways to charge a linear fee on the same signal, compared over a grid of fee levels:

- ``posthoc`` (A): the optimizer is run once with no trading cost. Its holdings are kept
  fixed and the fee is deducted from the returns afterwards, ``net = gross - fee * traded``.
  This is first order in the fee: a book that paid the fee would have a slightly lower
  NAV, and so slightly different drifted weights and trades.
- ``cost_aware`` (B): the optimizer is run again at each fee level with the L1 term
  ``fee * sum(|w - w_pretrade|)`` in its objective, and the engine charges the same fee
  on what it trades.

Timing. A decision is made at the close of month ``t`` from rows dated ``t`` or earlier.
``w_pretrade[t]`` is what the book holds at that close as fractions of net asset value,
after the returns of month ``t`` (the drifted weights); the engine exposes it as
``BacktestRun.weights.loc[t]``. The order moves the book to ``w_target[t]`` at the
close-of-``t`` price (``market_from_panel`` sets the open of ``t+1`` to the close of
``t``), and the position then earns the returns of ``t+1``. The engine books the trade,
its turnover and its fee in the bar ``t+1``, so the fee of the rebalance decided at ``t``
is deducted from the return of month ``t+1``.

Turnover and fee units. For one rebalance,

    traded notional / NAV  (two-way)  = sum(|w_target - w_pretrade|)
    one-way turnover                  = 0.5 * sum(|w_target - w_pretrade|)

The sum runs over assets; cash is not an asset. A fee is quoted in basis points *per
dollar traded*, so the cost of a rebalance is ``fee * two-way`` = ``2 * fee * one-way``.
A fee of ``x`` bps per dollar traded is therefore ``2x`` bps per unit of one-way
turnover; both are reported. The first trade out of cash is charged on its full
notional, ``sum(|w_target|)``, and counts as ``0.5 * sum(|w_target|)`` of one-way
turnover although nothing is sold against it.

Annual figures are twelve times a monthly arithmetic mean, so that
``gross - cost drag = net`` holds exactly. Every series covers the same months: from the
first fill of the zero-cost run to the end of the panel. A cost-aware book that trades
later, or never, holds cash at a zero return in those months.

The study is opt-in and runs on a panel with ``signal_mask="tradable"`` only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from factorpipe.backtest import BacktestRun
from factorpipe.bootstrap import sharpe_difference_interval, sharpe_interval
from factorpipe.combine import Combination
from factorpipe.ledger import TrialLedger
from factorpipe.panel import Panel
from factorpipe.portfolio import StrategyRun, backtest_strategy
from factorpipe.sharpe import sharpe_ratio

#: Fee levels, in basis points per dollar traded (not per unit of one-way turnover).
FEE_GRID_BPS = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0)
APPROACHES = ("posthoc", "cost_aware")
MONTHS_PER_YEAR = 12
BPS = 1e-4

#: Outcomes of a break-even search over the fee grid.
BREAK_EVEN_STATUS = ("crossed", "not_positive_at_zero_fee", "no_crossing_in_grid", "undefined")


def traded_notional(target: pd.Series, pretrade: pd.Series) -> float:
    """Two-way turnover of one rebalance: ``sum(|w_target - w_pretrade|)``.

    Both are fractions of net asset value. An asset missing from either side is at zero
    there, so a first trade out of cash gives ``sum(|w_target|)``.
    """
    assets = target.index.union(pretrade.index)
    delta = target.reindex(assets).fillna(0.0) - pretrade.reindex(assets).fillna(0.0)
    return float(delta.abs().sum())


def one_way_turnover(target: pd.Series, pretrade: pd.Series) -> float:
    """``0.5 * sum(|w_target - w_pretrade|)``: half the traded notional over NAV."""
    return 0.5 * traded_notional(target, pretrade)


def fee_per_one_way_turnover(fee_bps_per_dollar_traded: float) -> float:
    """The same fee in basis points per unit of one-way turnover: twice the quote."""
    return 2.0 * fee_bps_per_dollar_traded


def posthoc_net_returns(
    gross: pd.Series, traded: pd.Series, fee_bps_per_dollar_traded: float
) -> pd.Series:
    """``gross - fee * traded``, with ``traded`` the two-way turnover booked in each month."""
    return (gross - fee_bps_per_dollar_traded * BPS * traded).rename("return")


def gross_returns(run: BacktestRun) -> pd.Series:
    """Returns of a run before the costs it paid: ``net + costs / NAV at the last close``.

    ``BacktestRun.costs`` also holds borrow fees, so this is the return before trading
    costs only for a run with no borrow fee.
    """
    previous = run.nav.shift(1, fill_value=run.initial_cash)
    return (run.returns + run.costs / previous).rename("return")


def decision_turnover(strategy: StrategyRun) -> pd.Series:
    """Two-way turnover asked for at each decision date, from targets and drifted weights.

    ``sum(|w_target[t] - w_pretrade[t]|)`` with ``w_pretrade[t]`` the engine's holdings at
    the close of ``t``. The engine books the fill one bar later in ``run.turnover``. The
    two agree unless an order is not filled as asked: a position that meets a month with
    no return is closed under the gap rule instead.
    """
    held = strategy.run.weights
    return pd.Series(
        {t: traded_notional(target, held.loc[t]) for t, target in strategy.targets.items()},
        dtype=float,
        name="traded",
    )


@dataclass(frozen=True)
class BreakEven:
    #: Fee, in bps per dollar traded, at which the value reaches zero. NaN unless crossed.
    fee_bps_per_dollar_traded: float
    #: One of ``BREAK_EVEN_STATUS``.
    status: str

    @property
    def fee_bps_per_unit_one_way_turnover(self) -> float:
        return fee_per_one_way_turnover(self.fee_bps_per_dollar_traded)


def break_even(fees_bps, values) -> BreakEven:
    """The lowest fee at which ``values`` stops being positive, by linear interpolation.

    ``fees_bps`` must increase strictly and start at zero. The answer lies between the
    last grid fee with a positive value and the next one, on the straight line through
    the two. That is exact when the value is linear in the fee (the net return of fixed
    holdings) and an approximation otherwise. No value is extrapolated: a series that is
    not positive at a zero fee, or still positive at the highest fee, has no number, and
    neither has one with a missing or infinite value at or before the crossing. A value of
    exactly zero counts as reached: a book that stops trading at some grid fee, and earns
    nothing, is reported as crossing at that fee.
    """
    fees = np.asarray(fees_bps, dtype=float)
    series = np.asarray(values, dtype=float)
    if fees.shape != series.shape or fees.ndim != 1 or fees.size < 2:
        raise ValueError("fees and values must be two series of the same length")
    if fees[0] != 0.0 or (np.diff(fees) <= 0).any():
        raise ValueError("fees must start at zero and increase strictly")
    if not np.isfinite(series[0]):
        return BreakEven(math.nan, "undefined")
    if series[0] <= 0.0:
        return BreakEven(math.nan, "not_positive_at_zero_fee")
    for i in range(1, fees.size):
        if not np.isfinite(series[i]):
            return BreakEven(math.nan, "undefined")
        if series[i] <= 0.0:
            share = series[i - 1] / (series[i - 1] - series[i])
            return BreakEven(float(fees[i - 1] + share * (fees[i] - fees[i - 1])), "crossed")
    return BreakEven(math.nan, "no_crossing_in_grid")


@dataclass(frozen=True)
class CostStudy:
    #: One row per approach and fee level; see ``cost_study`` for the columns.
    table: pd.DataFrame
    #: Net Sharpe of cost-aware minus post-hoc at each fee, with a paired interval.
    difference: pd.DataFrame
    #: Break-even fee per approach and metric, with its status.
    break_even: pd.DataFrame
    #: Monthly net returns, columns ``(approach, fee)``, on the common months.
    net_returns: pd.DataFrame = field(repr=False)
    #: Monthly two-way turnover, same columns.
    traded: pd.DataFrame = field(repr=False)
    #: The engine runs: fee level -> cost-aware run. The run at a zero fee is also the
    #: zero-cost run behind every post-hoc row.
    runs: dict[float, StrategyRun] = field(repr=False)


def cost_study(
    panel: Panel,
    combination: Combination,
    *,
    ledger: TrialLedger,
    gap_execution: str | None,
    gap_return: float | None = None,
    fees_bps: tuple[float, ...] = FEE_GRID_BPS,
    n_draws: int = 2000,
    seed: int = 0,
    **params: Any,
) -> CostStudy:
    """Compare post-hoc cost deduction with cost-aware optimization over ``fees_bps``.

    ``fees_bps`` are basis points per dollar traded, start at zero and increase. The
    mean-variance settings in ``params`` are the same at every fee level and in both
    approaches; nothing is chosen from the results. ``gap_execution`` has no default: a
    position that meets a month with no return is closed under the rule the caller
    names, and ``ExecutionPolicyError`` is raised if the rule is ``None`` and one occurs.
    ``params`` may not set ``cost_rate``, ``borrow_rate`` or ``portfolio``: the study sets
    the fee itself and has no borrow fee, so that every cost in a run is a trading cost.

    Each engine run is a trial in ``ledger``: one per fee level. The post-hoc rows are
    arithmetic on the zero-fee run and add none.

    Columns of ``table`` (index ``approach``, ``fee_bps_per_dollar_traded``):

    - ``fee_bps_per_unit_one_way_turnover``: the same fee, ``2 *`` the index value.
    - ``gross_return_per_year``, ``net_return_per_year``, ``cost_drag_per_year``:
      ``12 *`` the monthly mean, as fractions of NAV. Gross is before trading costs.
    - ``net_sharpe_annualized`` with ``net_sharpe_ci_low`` / ``net_sharpe_ci_high``: a
      stationary-bootstrap 95% interval, annualized by ``sqrt(12)``.
    - ``mean_one_way_turnover_per_month``, ``median_one_way_turnover_per_month``:
      ``0.5 * sum(|w_target - w_pretrade|)`` as filled, over every month in the window.
    - ``mean_traded_notional_per_month``: ``sum(|w_target - w_pretrade|)``, twice the
      one-way mean; this is what the fee per dollar traded multiplies.
    - ``mean_gross_exposure``: mean of ``sum(|w|)`` at the monthly close. Returns are per
      unit of NAV, so two rows with different exposure compare books of different size.
    - ``months``, ``months_traded``: length of the window, and months with a fill.
    - ``gap_weight_closed``, ``gap_events``: sum of the absolute weights closed under
      ``gap_execution`` over the window, and the number of records. A record is written
      for any non-zero holding or order, however small, so the count says little; use
      the weight. Under ``liquidate_at_last_close`` a closure pays no fee and adds no
      turnover, so the more a book holds into gaps the more trading it is not charged.
    """
    if panel.signal_mask != "tradable":
        raise ValueError("the cost study runs on a panel with signal_mask='tradable'")
    reserved = {"cost_rate", "borrow_rate", "portfolio"} & set(params)
    if reserved:
        raise ValueError(f"the cost study sets {sorted(reserved)} itself")
    fees = tuple(float(f) for f in fees_bps)
    if len(fees) < 2 or fees[0] != 0.0 or any(b <= a for a, b in zip(fees, fees[1:], strict=False)):
        raise ValueError("fees_bps must start at zero and increase strictly")

    def engine(fee: float) -> StrategyRun:
        return backtest_strategy(
            panel,
            combination,
            ledger=ledger,
            portfolio="mvo",
            cost_rate=fee * BPS,
            gap_execution=gap_execution,
            gap_return=gap_return,
            **params,
        )

    runs = {fee: engine(fee) for fee in fees}
    base = runs[0.0].run
    active = base.active_returns
    if len(active) < 3:
        raise ValueError("the zero-cost run trades in fewer than three months")
    months = active.index
    base_gross, base_traded = base.returns[months], base.turnover[months]

    net, traded, rows = {}, {}, []
    for fee in fees:
        run = runs[fee].run
        series = {
            "posthoc": (base_gross, posthoc_net_returns(base_gross, base_traded, fee), base_traded),
            "cost_aware": (gross_returns(run)[months], run.returns[months], run.turnover[months]),
        }
        books = {"posthoc": base, "cost_aware": run}
        for approach in APPROACHES:
            gross, after, volume = series[approach]
            net[(approach, fee)], traded[(approach, fee)] = after, volume
            events = books[approach].gap_events
            exposure = books[approach].weights.loc[months].abs().sum(axis=1)
            events = events[pd.DatetimeIndex(events["gap_date"]).isin(months)]
            rows.append(
                {
                    "approach": approach,
                    "fee_bps_per_dollar_traded": fee,
                    "fee_bps_per_unit_one_way_turnover": fee_per_one_way_turnover(fee),
                    **_metrics(gross, after, volume, n_draws, seed),
                    "mean_gross_exposure": float(exposure.mean()),
                    "gap_events": len(events),
                    "gap_weight_closed": float(events["held_weight"].abs().sum()),
                }
            )
    table = pd.DataFrame(rows).set_index(["approach", "fee_bps_per_dollar_traded"])
    net_frame, traded_frame = pd.DataFrame(net), pd.DataFrame(traded)
    return CostStudy(
        table=table,
        difference=_differences(net_frame, fees, n_draws, seed),
        break_even=_break_evens(table, fees),
        net_returns=net_frame,
        traded=traded_frame,
        runs=runs,
    )


def _metrics(gross: pd.Series, net: pd.Series, traded: pd.Series, n_draws: int, seed: int) -> dict:
    low, high = _sharpe_interval(net, n_draws, seed)
    return {
        "gross_return_per_year": MONTHS_PER_YEAR * float(gross.mean()),
        "net_return_per_year": MONTHS_PER_YEAR * float(net.mean()),
        "cost_drag_per_year": MONTHS_PER_YEAR * float((gross - net).mean()),
        "net_sharpe_annualized": sharpe_ratio(net, MONTHS_PER_YEAR),
        "net_sharpe_ci_low": low,
        "net_sharpe_ci_high": high,
        "mean_one_way_turnover_per_month": 0.5 * float(traded.mean()),
        "median_one_way_turnover_per_month": 0.5 * float(traded.median()),
        "mean_traded_notional_per_month": float(traded.mean()),
        "months": len(net),
        "months_traded": int((traded > 0).sum()),
    }


def _sharpe_interval(net: pd.Series, n_draws: int, seed: int) -> tuple[float, float]:
    if not net.std(ddof=1) > 0:
        return math.nan, math.nan
    interval = sharpe_interval(net, n_draws=n_draws, seed=seed)
    scale = math.sqrt(MONTHS_PER_YEAR)
    return interval.lower * scale, interval.upper * scale


def _differences(net: pd.DataFrame, fees: tuple[float, ...], n_draws: int, seed: int):
    scale = math.sqrt(MONTHS_PER_YEAR)
    rows = []
    for fee in fees:
        aware, fixed = net[("cost_aware", fee)], net[("posthoc", fee)]
        row = {
            "fee_bps_per_dollar_traded": fee,
            "fee_bps_per_unit_one_way_turnover": fee_per_one_way_turnover(fee),
            "net_sharpe_difference_annualized": math.nan,
            "difference_ci_low": math.nan,
            "difference_ci_high": math.nan,
            "share_of_draws_not_positive": math.nan,
        }
        if aware.std(ddof=1) > 0 and fixed.std(ddof=1) > 0:
            paired = sharpe_difference_interval(aware, fixed, n_draws=n_draws, seed=seed)
            row.update(
                net_sharpe_difference_annualized=paired.estimate * scale,
                difference_ci_low=paired.lower * scale,
                difference_ci_high=paired.upper * scale,
                share_of_draws_not_positive=paired.share_not_positive,
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("fee_bps_per_dollar_traded")


def _break_evens(table: pd.DataFrame, fees: tuple[float, ...]) -> pd.DataFrame:
    rows = []
    for approach in APPROACHES:
        for metric in ("net_return_per_year", "net_sharpe_annualized"):
            found = break_even(fees, table.loc[approach, metric].reindex(fees).to_numpy())
            rows.append(
                {
                    "approach": approach,
                    "metric": metric,
                    "break_even_bps_per_dollar_traded": found.fee_bps_per_dollar_traded,
                    "break_even_bps_per_unit_one_way_turnover": (
                        found.fee_bps_per_unit_one_way_turnover
                    ),
                    "status": found.status,
                }
            )
    return pd.DataFrame(rows).set_index(["approach", "metric"])
