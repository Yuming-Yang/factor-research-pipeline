"""Net asset value at or below zero: what the engine reports, and the opt-in guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorpipe.backtest import InsolventBookError, Market, market_from_panel, run_backtest
from factorpipe.panel import Panel

DATES = pd.date_range("2020-01-31", periods=4, freq="ME")
COST = 0.008


def market(close: list[float], open_: list[float] | None = None, cost_rate: float = 0.0) -> Market:
    """One asset. By default each bar opens at the previous close."""
    dates = DATES[: len(close)]
    closes = pd.DataFrame({"a": close}, index=dates)
    opens = (
        closes.shift(1).fillna(closes.iloc[0])
        if open_ is None
        else pd.DataFrame({"a": open_}, index=dates)
    )
    return Market(opens, closes, cost_rate=cost_rate)


def hold(weight: float):
    return lambda t, snapshot: pd.Series({"a": weight})


#: Three times long with 80 basis points of cost, price 1 -> 1 -> 0.5 -> 0.6.
LEVERED = market([1.0, 1.0, 0.5, 0.6], cost_rate=COST)


def test_without_the_guard_a_negative_book_flips_its_positions_and_reports_a_gain():
    run = run_backtest(LEVERED, hold(3.0))

    # Bar 1: buy 3 shares at 1 from a value of 1.
    nav1 = 1.0 - COST * 3.0
    # Bar 2: rebalance to 3 * nav1 shares at the open of 1, then the price halves.
    shares2 = 3.0 * nav1
    cash2 = (1.0 - 3.0 - COST * 3.0) + (3.0 - shares2) - COST * (3.0 - shares2)
    nav2 = cash2 + shares2 * 0.5
    # Bar 3: orders are sized from the negative value, so the 3x long target is a short.
    shares3 = 3.0 * nav2 / 0.5
    traded = (shares2 - shares3) * 0.5
    nav3 = cash2 + traded - COST * traded + shares3 * 0.6

    np.testing.assert_allclose(run.nav.to_numpy(), [1.0, nav1, nav2, nav3], rtol=1e-12)
    assert nav1 == pytest.approx(0.976) and nav2 == pytest.approx(-0.488576)
    assert nav3 == pytest.approx(-0.805159424)
    assert shares3 == pytest.approx(-2.931456)
    assert run.trades["quantity"].sum() == pytest.approx(shares3)

    # The price rose 20% against a short, the book lost more, and the return is positive.
    assert run.nav.iloc[3] < run.nav.iloc[2] < 0
    assert run.returns.iloc[3] == pytest.approx(nav3 / nav2 - 1.0)
    assert run.returns.iloc[3] > 0.6
    # The short is reported as a long weight, since both value and book are negative.
    assert run.weights["a"].iloc[3] == pytest.approx(shares3 * 0.6 / nav3)
    assert run.weights["a"].iloc[3] > 2.0


def test_the_guard_raises_at_the_first_bar_with_a_non_positive_value():
    with pytest.raises(InsolventBookError, match="2020-03-31") as caught:
        run_backtest(LEVERED, hold(3.0), raise_on_insolvency=True)
    error = caught.value
    assert error.date == DATES[2] and error.bar == 2 and error.stage == "close"
    assert error.value == pytest.approx(-0.488576)
    unguarded = run_backtest(LEVERED, hold(3.0))
    assert error.value == unguarded.nav.iloc[2]
    pd.testing.assert_series_equal(error.nav, unguarded.nav.iloc[:2], check_exact=True)
    assert (error.nav > 0).all()


def test_the_guard_stops_before_the_decision_sees_the_bar():
    seen = []

    def decide(t, snapshot):
        seen.append(snapshot.bar)
        return pd.Series({"a": 3.0})

    with pytest.raises(InsolventBookError):
        run_backtest(LEVERED, decide, raise_on_insolvency=True)
    assert seen == [0, 1]


def test_a_value_of_exactly_zero_is_insolvent():
    # Twice long, no costs, the price halves: 1 - 2 + 2 * 0.5 is exactly zero.
    with pytest.raises(InsolventBookError) as caught:
        run_backtest(market([1.0, 1.0, 0.5]), hold(2.0), raise_on_insolvency=True)
    assert caught.value.value == 0.0 and caught.value.bar == 2
    assert caught.value.stage == "close"


def test_a_small_positive_value_is_not_insolvent():
    guarded = run_backtest(market([1.0, 1.0, 0.51]), hold(2.0), raise_on_insolvency=True)
    assert guarded.nav.iloc[2] == pytest.approx(0.02)


def test_the_guard_checks_the_value_orders_are_sized_from():
    # The bar opens below the level that wipes the book out and closes back above it.
    gapped = market([1.0, 1.0, 1.0], open_=[1.0, 1.0, 0.3])
    with pytest.raises(InsolventBookError) as caught:
        run_backtest(gapped, hold(2.0), raise_on_insolvency=True)
    error = caught.value
    assert error.bar == 2 and error.stage == "fill"
    assert error.value == pytest.approx(1.0 - 2.0 + 2.0 * 0.3)
    assert len(error.nav) == 2


def test_the_guard_changes_nothing_in_a_solvent_run():
    panel = Panel(
        pd.DataFrame({"a": [0.0, 0.05, -0.2, 0.1], "b": [0.0, -0.03, 0.04, 0.02]}, index=DATES)
    )
    decide = lambda t, snapshot: pd.Series({"a": 1.5, "b": -0.5})  # noqa: E731
    built = market_from_panel(panel, cost_rate=COST, borrow_rate=0.001)
    plain = run_backtest(built, decide)
    guarded = run_backtest(built, decide, raise_on_insolvency=True)
    assert (plain.nav > 0).all()
    pd.testing.assert_series_equal(guarded.nav, plain.nav, check_exact=True)
    pd.testing.assert_frame_equal(guarded.weights, plain.weights, check_exact=True)
    pd.testing.assert_frame_equal(guarded.trades, plain.trades, check_exact=True)
    pd.testing.assert_series_equal(guarded.costs, plain.costs, check_exact=True)
