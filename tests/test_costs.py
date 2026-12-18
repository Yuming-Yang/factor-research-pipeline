"""Trading costs: units, the two approaches, and what a decision at ``t`` may read.

Fees are in basis points per dollar traded throughout. The synthetic panel is the one
used for the causal-decision tests; nothing here reads a file.
"""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from robust_mvo.optimizer import Constraints, CostModel, Inputs
from robust_mvo.risk_model import FactorRiskModel
from robust_mvo.robust import robust_optimize

from factorpipe.backtest import Market, run_backtest
from factorpipe.combine import combine
from factorpipe.costs import (
    BPS,
    FEE_GRID_BPS,
    break_even,
    cost_study,
    decision_turnover,
    fee_per_one_way_turnover,
    gross_returns,
    one_way_turnover,
    posthoc_net_returns,
    traded_notional,
)
from factorpipe.ledger import TrialLedger
from factorpipe.panel import ExecutionPolicyError, Panel
from factorpipe.portfolio import backtest_strategy
from factorpipe.synthetic import SyntheticConfig, make_panel

FACTORS = ["planted_strong", "planted_weak"]
LIQUIDATE = "liquidate_at_last_close"
FEE_BPS = 20.0
MAX_POSITION = 0.05
#: Row of the decision date ``t``; the paired panels end at row ``T + 1``.
T = 70
SOLVER_TOLERANCE = 1e-6
#: At the edge of a no-trade band the solver stops a little further out.
KINK_TOLERANCE = 1e-4

# --- units ----------------------------------------------------------------------------------


def test_one_way_turnover_is_half_the_traded_notional():
    pretrade = pd.Series({"a": 0.30, "b": -0.10, "c": 0.20})
    target = pd.Series({"a": 0.10, "b": 0.10, "d": 0.25})
    # |0.10-0.30| + |0.10+0.10| + |0-0.20| + |0.25-0| = 0.85 of NAV changes hands.
    assert traded_notional(target, pretrade) == pytest.approx(0.85)
    assert one_way_turnover(target, pretrade) == pytest.approx(0.425)
    # 10 bps per dollar traded costs 8.5 bps of NAV; it is 20 bps per unit one-way.
    assert 10 * BPS * traded_notional(target, pretrade) == pytest.approx(8.5 * BPS)
    assert fee_per_one_way_turnover(10) * BPS * one_way_turnover(target, pretrade) == (
        pytest.approx(8.5 * BPS)
    )


def test_a_first_trade_out_of_cash_is_charged_on_its_whole_notional():
    target = pd.Series({"a": 0.5, "b": -0.5})
    assert traded_notional(target, pd.Series(dtype=float)) == pytest.approx(1.0)
    assert one_way_turnover(target, pd.Series(dtype=float)) == pytest.approx(0.5)


def test_posthoc_deduction_multiplies_the_fee_by_two_way_turnover():
    gross = pd.Series([0.010, 0.020, -0.005])
    traded = pd.Series([1.0, 0.4, 0.0])
    net = posthoc_net_returns(gross, traded, 20)
    np.testing.assert_allclose(net, [0.010 - 0.0020, 0.020 - 0.0008, -0.005], atol=1e-15)


# --- break-even -----------------------------------------------------------------------------


def test_break_even_is_interpolated_between_the_bracketing_grid_fees():
    found = break_even([0, 5, 10, 20], [0.06, 0.04, 0.02, -0.02])
    assert found.status == "crossed"
    assert found.fee_bps_per_dollar_traded == pytest.approx(15.0)
    assert found.fee_bps_per_unit_one_way_turnover == pytest.approx(30.0)
    # Exact for a line: 6% a year less 0.4% per bp crosses zero at 15 bps.
    assert break_even([0, 80], [0.06, 0.06 - 0.004 * 80]).fee_bps_per_dollar_traded == (
        pytest.approx(15.0)
    )
    assert break_even([0, 5, 10], [0.02, 0.0, -0.02]).fee_bps_per_dollar_traded == 5.0


def test_break_even_takes_the_first_crossing_and_never_extrapolates():
    again = break_even([0, 10, 20, 40], [0.01, -0.01, 0.01, -0.01])
    assert again.fee_bps_per_dollar_traded == pytest.approx(5.0)
    for values, status in [
        ([-0.01, -0.02, -0.03], "not_positive_at_zero_fee"),
        ([0.0, -0.02, -0.03], "not_positive_at_zero_fee"),
        ([0.03, 0.02, 0.01], "no_crossing_in_grid"),
        ([math.nan, 0.02, 0.01], "undefined"),
        ([0.03, math.nan, -0.01], "undefined"),
        ([0.03, math.inf, -0.01], "undefined"),
    ]:
        found = break_even([0, 10, 20], values)
        assert found.status == status
        assert math.isnan(found.fee_bps_per_dollar_traded)
    with pytest.raises(ValueError, match="start at zero"):
        break_even([5, 10], [0.01, -0.01])
    with pytest.raises(ValueError, match="increase"):
        break_even([0, 10, 10], [0.01, 0.0, -0.01])


# --- a market small enough to check by hand ---------------------------------------------------
#
# Two assets with independent risk, no constraint. The optimizer maximizes, per asset,
#     alpha * w - GAMMA * VARIANCE * w**2 - fee * |w - w_pretrade|
# whose solution is w_pretrade clipped to [(alpha - fee) / K, (alpha + fee) / K] with
# K = 2 * GAMMA * VARIANCE = 0.08: no trade inside the band, a move to its edge outside.

DATES = pd.date_range("2000-01-31", periods=6, freq="ME")
CLOSE = pd.DataFrame(
    {"a": [1.0, 1.10, 1.10, 0.99, 1.089, 1.089], "b": [1.0, 0.90, 0.99, 0.99, 0.99, 1.089]},
    index=DATES,
)
ALPHA = pd.DataFrame(
    {"a": [0.020, 0.020, 0.012, 0.012, 0.024], "b": [-0.008, -0.008, -0.016, 0.004, 0.004]},
    index=DATES[:5],
)
GAMMA, VARIANCE, K = 1.0, 0.04, 0.08


def solve(alpha, pretrade, fee: float, costs: CostModel | None = None) -> np.ndarray:
    inputs = Inputs(
        alpha=np.asarray(alpha, dtype=float),
        risk=FactorRiskModel(np.zeros((2, 0)), np.zeros((0, 0)), np.full(2, VARIANCE)),
        w0=np.asarray(pretrade, dtype=float),
        gamma=GAMMA,
        costs=CostModel(linear=fee) if costs is None else costs,
        constraints=Constraints(dollar_neutral=False),
    )
    weights, report = robust_optimize(inputs)
    assert report.level == 0
    return weights


def band(alpha, pretrade, fee: float) -> np.ndarray:
    alpha = np.asarray(alpha, dtype=float)
    return np.clip(pretrade, (alpha - fee) / K, (alpha + fee) / K)


def hand_run(fee_bps: float):
    """Engine run on the small market; returns it with the pre-trade weights and targets."""
    fee = fee_bps * BPS
    pretrade, targets = {}, {}

    def decide(t, snapshot):
        if t not in ALPHA.index:
            return None
        pretrade[t] = snapshot.weights.reindex(["a", "b"]).fillna(0.0)
        targets[t] = pd.Series(solve(ALPHA.loc[t], pretrade[t], fee), index=["a", "b"])
        return targets[t]

    market = Market(open=CLOSE.shift(1), close=CLOSE, cost_rate=fee, explicit_gaps=True)
    return run_backtest(market, decide), pd.DataFrame(pretrade).T, pd.DataFrame(targets).T


def test_first_decision_by_hand():
    # Out of cash at 10 bps: a goes to (0.020 - 0.001) / 0.08, b to (-0.008 + 0.001) / 0.08.
    np.testing.assert_allclose(solve([0.020, -0.008], [0, 0], 0.001), [0.2375, -0.0875], atol=1e-6)
    # Inside the band [0.2375, 0.2625] x [-0.1125, -0.0875] nothing trades.
    np.testing.assert_allclose(
        solve([0.020, -0.008], [0.25, -0.09], 0.001), [0.25, -0.09], atol=1e-6
    )
    # Above it, sell down to the upper edge only.
    np.testing.assert_allclose(
        solve([0.020, -0.008], [0.30, -0.09], 0.001), [0.2625, -0.09], atol=1e-6
    )


def test_at_a_zero_fee_the_cost_aware_optimizer_is_the_zero_cost_optimizer():
    for alpha, pretrade in [([0.020, -0.008], [0.0, 0.0]), ([0.012, 0.004], [0.31, -0.12])]:
        with_term = solve(alpha, pretrade, 0.0)
        without = solve(alpha, pretrade, 0.0, costs=CostModel())
        np.testing.assert_allclose(with_term, without, atol=SOLVER_TOLERANCE)
        np.testing.assert_allclose(with_term, np.asarray(alpha) / K, atol=SOLVER_TOLERANCE)


@pytest.mark.parametrize("fee_bps", FEE_GRID_BPS)
def test_engine_turnover_and_fee_match_the_weights_on_the_small_market(fee_bps):
    run, pretrade, targets = hand_run(fee_bps)
    fee = fee_bps * BPS
    for i, t in enumerate(ALPHA.index):
        np.testing.assert_allclose(
            targets.loc[t], band(ALPHA.loc[t], pretrade.loc[t], fee), atol=KINK_TOLERANCE
        )
        # The trade decided at t is booked in the next bar, against NAV at the close of t.
        two_way = traded_notional(targets.loc[t], pretrade.loc[t])
        booked = DATES[i + 1]
        assert run.turnover[booked] == pytest.approx(two_way, abs=1e-12)
        assert run.costs[booked] == pytest.approx(fee * two_way * run.nav[t], abs=1e-12)
    assert (pretrade.iloc[0] == 0.0).all()
    assert run.turnover[DATES[1]] == pytest.approx(targets.iloc[0].abs().sum(), abs=1e-12)
    # Pre-trade weights are the last target drifted by the month's returns, less the fee.
    t0, t1 = DATES[0], DATES[1]
    growth = CLOSE.loc[t1] / CLOSE.loc[t0]
    paid = fee * targets.loc[t0].abs().sum()
    nav = 1.0 - paid + float((targets.loc[t0] * (growth - 1.0)).sum())
    assert run.nav[t1] == pytest.approx(nav, abs=1e-12)
    np.testing.assert_allclose(pretrade.loc[t1], targets.loc[t0] * growth / nav, atol=1e-12)
    assert gross_returns(run)[t1] == pytest.approx(run.returns[t1] + paid, abs=1e-12)


def test_a_higher_fee_never_trades_more_on_the_small_market():
    traded = pd.DataFrame({fee: hand_run(fee)[0].turnover for fee in FEE_GRID_BPS})
    totals = traded.sum()
    assert (np.diff(totals) <= SOLVER_TOLERANCE).all()
    assert totals[80.0] < totals[20.0] < totals[0.0]
    # Entry out of cash shrinks by fee / K per asset: two assets, both outside the band.
    entry = traded.loc[DATES[1]]
    for fee in FEE_GRID_BPS:
        assert entry[fee] == pytest.approx(0.35 - 2 * fee * BPS / K, abs=2 * KINK_TOLERANCE)


# --- the study on the synthetic panel ---------------------------------------------------------


def cut(panel: Panel, months: int) -> Panel:
    return replace(
        panel,
        returns=panel.returns.iloc[:months],
        characteristics={k: v.iloc[:months] for k, v in panel.characteristics.items()},
        industry_asof=panel.industry_asof.iloc[:months],
    )


def without_rows(panel: Panel, row: int, assets: list) -> Panel:
    def blank(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out.loc[out.index[row], assets] = np.nan
        return out

    return replace(
        panel,
        returns=blank(panel.returns),
        characteristics={k: blank(v) for k, v in panel.characteristics.items()},
    )


def tradable_panel(**settings) -> Panel:
    config = SyntheticConfig(
        n_assets=120, n_months=84, n_noise=0, n_industries=4, seed=2026, **settings
    )
    panel = make_panel(config).panel
    labels = pd.DataFrame(
        np.tile(panel.industry.to_numpy(), (len(panel.dates), 1)),
        index=panel.dates,
        columns=panel.assets,
    )
    return replace(
        panel,
        industry=None,
        industry_asof=labels,
        industry_universe=tuple(sorted(panel.industry.unique())),
        signal_mask="tradable",
    )


@pytest.fixture(scope="module")
def full() -> Panel:
    """Seven years with delistings, so some positions meet a month with no return."""
    return tradable_panel()


@pytest.fixture(scope="module")
def quiet() -> Panel:
    """The same settings with no delisting: no asset stops unless a test removes its row."""
    return tradable_panel(delist_prob=0.0)


def study_of(panel: Panel, path, **kwargs):
    ledger = TrialLedger(path)
    combination = combine(panel, "equal", factors=FACTORS, ledger=ledger)
    kwargs.setdefault("gap_execution", LIQUIDATE)
    return cost_study(
        panel, combination, ledger=ledger, n_draws=200, max_position=MAX_POSITION, **kwargs
    )


@pytest.fixture(scope="module")
def study(full, tmp_path_factory):
    return study_of(full, tmp_path_factory.mktemp("study") / "trials.jsonl")


def test_at_a_zero_fee_both_approaches_are_the_zero_cost_run(study, full, tmp_path):
    ledger = TrialLedger(tmp_path / "plain.jsonl")
    combination = combine(full, "equal", factors=FACTORS, ledger=ledger)
    plain = backtest_strategy(
        full, combination, ledger=ledger, max_position=MAX_POSITION, gap_execution=LIQUIDATE
    )
    aware = study.runs[0.0]
    assert plain.targets.keys() == aware.targets.keys()
    for t, target in plain.targets.items():
        np.testing.assert_allclose(aware.targets[t], target, atol=SOLVER_TOLERANCE)
    np.testing.assert_allclose(aware.run.nav, plain.run.nav, rtol=1e-9)
    pd.testing.assert_series_equal(
        study.net_returns[("cost_aware", 0.0)],
        study.net_returns[("posthoc", 0.0)],
        check_names=False,
    )
    zero = study.table.xs(0.0, level="fee_bps_per_dollar_traded")
    assert (zero["cost_drag_per_year"] == 0.0).all()
    np.testing.assert_array_equal(zero.loc["posthoc"], zero.loc["cost_aware"])
    assert study.difference.loc[0.0, "net_sharpe_difference_annualized"] == 0.0


def test_a_higher_fee_never_raises_cost_aware_turnover(study):
    aware = study.table.loc["cost_aware", "mean_one_way_turnover_per_month"]
    assert list(aware.index) == list(FEE_GRID_BPS)
    assert (np.diff(aware) < 0).all()
    fixed = study.table.loc["posthoc", "mean_one_way_turnover_per_month"]
    assert fixed.nunique() == 1 and fixed.iloc[0] == aware[0.0]


def test_table_units_and_identities(study):
    table = study.table
    fee = table.index.get_level_values("fee_bps_per_dollar_traded").to_numpy()
    np.testing.assert_array_equal(table["fee_bps_per_unit_one_way_turnover"], 2 * fee)
    np.testing.assert_allclose(
        table["mean_traded_notional_per_month"], 2 * table["mean_one_way_turnover_per_month"]
    )
    np.testing.assert_allclose(
        table["gross_return_per_year"] - table["cost_drag_per_year"],
        table["net_return_per_year"],
        atol=1e-12,
    )
    # Drag = 12 * fee per dollar traded * mean two-way turnover, in both approaches.
    np.testing.assert_allclose(
        table["cost_drag_per_year"],
        12 * fee * BPS * table["mean_traded_notional_per_month"],
        atol=1e-9,
    )
    assert table["months"].nunique() == 1
    assert (table["net_sharpe_ci_low"] < table["net_sharpe_annualized"]).all()
    assert (table["net_sharpe_annualized"] < table["net_sharpe_ci_high"]).all()
    assert set(study.break_even["status"]) <= {"crossed", "no_crossing_in_grid"}
    low, high = study.difference["difference_ci_low"], study.difference["difference_ci_high"]
    estimate = study.difference["net_sharpe_difference_annualized"]
    assert ((low <= estimate) & (estimate <= high)).all()


def test_posthoc_break_even_is_gross_return_over_turnover(full, tmp_path):
    # Fixed holdings lose fee * turnover: linear in the fee, so interpolation is exact.
    wide = study_of(full, tmp_path / "wide.jsonl", fees_bps=(0.0, 400.0, 2000.0))
    row = wide.table.loc[("posthoc", 0.0)]
    exact = row["gross_return_per_year"] / (12 * row["mean_traded_notional_per_month"]) / BPS
    found = wide.break_even.loc[("posthoc", "net_return_per_year")]
    assert found["status"] == "crossed"
    assert found["break_even_bps_per_dollar_traded"] == pytest.approx(exact, rel=1e-9)
    assert found["break_even_bps_per_unit_one_way_turnover"] == pytest.approx(2 * exact, rel=1e-9)
    # At 2,000 bps the cost-aware book all but stops. Months with no fill stay in the
    # window, at a zero return and zero turnover.
    idle = wide.table.loc[("cost_aware", 2000.0)]
    assert idle["months_traded"] < idle["months"] == len(wide.traded)
    volume = wide.traded[("cost_aware", 2000.0)]
    assert (volume == 0).any()
    assert idle["mean_one_way_turnover_per_month"] == pytest.approx(
        0.5 * volume.sum() / len(volume)
    )


def test_the_window_starts_with_the_entry_and_the_difference_is_b_minus_a(study):
    base = study.runs[0.0]
    first = min(base.targets)
    months = study.net_returns.index
    assert months[0] == base.run.nav.index[base.run.nav.index.get_loc(first) + 1]
    entry = study.traded[("posthoc", 0.0)].iloc[0]
    asked = base.targets[first].abs().sum()
    assert decision_turnover(base)[first] == pytest.approx(asked)
    # Charged on the whole entry, less orders withdrawn because the asset has no next row.
    withdrawn = base.run.gap_events.query("decision_date == @first")["target_weight"].abs().sum()
    assert entry == pytest.approx(asked - withdrawn, abs=1e-9) and entry > 1.0
    for fee in FEE_GRID_BPS:
        assert study.traded[("cost_aware", fee)].iloc[0] > 0
        sharpe = study.table.xs(fee, level="fee_bps_per_dollar_traded")["net_sharpe_annualized"]
        assert study.difference.loc[fee, "net_sharpe_difference_annualized"] == pytest.approx(
            sharpe["cost_aware"] - sharpe["posthoc"], abs=1e-9
        )
    assert study.difference.loc[80.0, "net_sharpe_difference_annualized"] > 0
    exposure = study.table.loc["cost_aware", "mean_gross_exposure"]
    assert 0 < exposure[80.0] < exposure[0.0] <= 2.0 + 1e-6


def test_the_optimizer_sees_the_engine_fee_and_the_drifted_weights(quiet, tmp_path, monkeypatch):
    import factorpipe.portfolio as portfolio

    seen = []

    def recording(inputs, *args, **kwargs):
        seen.append(inputs)
        return robust_optimize(inputs, *args, **kwargs)

    monkeypatch.setattr(portfolio, "robust_optimize", recording)
    study = study_of(cut(quiet, 50), tmp_path / "seen.jsonl", fees_bps=(0.0, FEE_BPS))
    strategy = study.runs[FEE_BPS]
    aware = seen[len(seen) // 2 :]
    assert len(aware) == len(strategy.targets) > 5
    for inputs, t in zip(aware, strategy.targets, strict=True):
        # Per dollar traded, the same number the engine multiplies by |notional|.
        np.testing.assert_array_equal(np.asarray(inputs.costs.linear), FEE_BPS * BPS)
        held = strategy.run.weights.loc[t]
        held = held[held != 0.0]
        start = np.asarray(inputs.w0)
        np.testing.assert_array_equal(np.sort(start[start != 0.0]), np.sort(held.to_numpy()))
    assert not np.asarray(aware[0].w0).any() and np.asarray(aware[1].w0).any()
    for inputs in seen[: len(seen) // 2]:
        assert not np.any(np.asarray(inputs.costs.linear))


def test_booked_turnover_is_the_distance_from_drifted_weights_to_target(study):
    for fee in (0.0, 20.0):
        strategy = study.runs[fee]
        run = strategy.run
        asked = decision_turnover(strategy)
        dates = run.nav.index
        booked = pd.Series(run.turnover.to_numpy()[1:], index=dates[:-1])
        asked = asked[asked.index.isin(booked.index)]
        booked = booked.reindex(asked.index)
        gap = pd.DatetimeIndex(run.gap_events["decision_date"].unique())
        clean = asked.index.difference(gap)
        assert len(clean) > 20 and len(gap) > 0
        np.testing.assert_allclose(booked[clean], asked[clean], atol=1e-9)
        # A liquidated position is not traded to its target and pays no fee.
        assert (
            booked[gap.intersection(asked.index)] <= asked[gap.intersection(asked.index)] + 1e-9
        ).all()
        first = asked.index[0]
        assert not run.weights.loc[first].any()
        assert asked[first] == pytest.approx(strategy.targets[first].abs().sum())
        previous = run.nav.shift(1, fill_value=run.initial_cash)
        np.testing.assert_allclose(run.costs / previous, fee * BPS * run.turnover, atol=1e-12)


def test_the_study_needs_tradable_signals_and_a_zero_based_grid(full, tmp_path):
    with pytest.raises(ValueError, match="tradable"):
        study_of(replace(full, signal_mask="investable"), tmp_path / "a.jsonl")
    with pytest.raises(ValueError, match="start at zero"):
        study_of(full, tmp_path / "b.jsonl", fees_bps=(5.0, 10.0))
    with pytest.raises(ValueError, match="borrow_rate"):
        study_of(full, tmp_path / "c.jsonl", borrow_rate=0.001)


# --- a decision at t does not read t+1 --------------------------------------------------------


def reordered(panel: Panel, row: int) -> Panel:
    """The same panel with the values of ``row`` moved to other assets."""

    def roll(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out.iloc[row] = np.roll(out.iloc[row].to_numpy(), 7)
        return out

    return replace(
        panel,
        returns=roll(panel.returns),
        characteristics={k: roll(v) for k, v in panel.characteristics.items()},
    )


def aware_run(panel: Panel, path, **kwargs):
    ledger = TrialLedger(path)
    combination = combine(panel, "equal", factors=FACTORS, ledger=ledger)
    return backtest_strategy(
        panel, combination, ledger=ledger, max_position=MAX_POSITION,
        cost_rate=FEE_BPS * BPS, **kwargs,
    )  # fmt: skip


@pytest.fixture(scope="module")
def pair(quiet, tmp_path_factory):
    """Panels equal through ``t``. At ``t+1`` B lacks the rows of the two largest holdings
    below the position cap, and every other return and characteristic is reordered."""
    a = cut(quiet, T + 2)
    folder = tmp_path_factory.mktemp("pair")
    whole = aware_run(a, folder / "a.jsonl", gap_execution=LIQUIDATE)
    at_t = whole.targets[a.dates[T]]
    stays = a.listed.iloc[T + 1]
    size = at_t[stays[at_t.index]].abs()
    held = size[size < 0.8 * MAX_POSITION].sort_values(ascending=False).index[:2].tolist()
    b = without_rows(reordered(a, T + 1), T + 1, held)
    return a, b, held, whole, aware_run(b, folder / "b.jsonl", gap_execution=LIQUIDATE)


def test_cost_aware_weights_at_t_do_not_depend_on_rows_at_t_plus_1(pair):
    a, b, held, one, two = pair
    pd.testing.assert_frame_equal(a.returns.iloc[: T + 1], b.returns.iloc[: T + 1])
    assert not b.listed.iloc[T + 1][held].any() and a.listed.iloc[T + 1][held].all()
    through = a.dates[: T + 1]
    assert one.targets.keys() == two.targets.keys() and a.dates[T] in two.targets
    for t in through.intersection(pd.DatetimeIndex(list(one.targets))):
        pd.testing.assert_series_equal(one.targets[t], two.targets[t], check_exact=True)
    at_t = two.targets[a.dates[T]][held].abs()
    assert (at_t > 1e-3).all() and (at_t < 0.8 * MAX_POSITION).all()
    # Pre-trade (drifted) weights, NAV, turnover and fees through t.
    pd.testing.assert_frame_equal(
        one.run.weights.loc[through], two.run.weights.loc[through], check_exact=True
    )
    pd.testing.assert_series_equal(one.run.nav[through], two.run.nav[through], check_exact=True)
    pd.testing.assert_series_equal(
        one.run.turnover[through], two.run.turnover[through], check_exact=True
    )
    pd.testing.assert_series_equal(one.run.costs[through], two.run.costs[through], check_exact=True)
    pd.testing.assert_series_equal(
        decision_turnover(one)[: a.dates[T]], decision_turnover(two)[: a.dates[T]]
    )
    # Only the month after t differs.
    after = a.dates[T + 1]
    assert one.run.nav[after] != two.run.nav[after]


def test_a_held_asset_with_no_row_at_t_plus_1_needs_an_explicit_rule(pair, tmp_path):
    a, b, held, _, closed = pair
    with pytest.raises(ExecutionPolicyError, match=str(held[0])):
        aware_run(b, tmp_path / "none.jsonl")
    with pytest.raises(ExecutionPolicyError):
        study_of(b, tmp_path / "study.jsonl", gap_execution=None, fees_bps=(0.0, FEE_BPS))
    after, decision = b.dates[T + 1], b.dates[T]
    events = closed.run.gap_events
    events = events[events["gap_date"] == after].set_index("asset")
    assert sorted(events.index) == sorted(held)
    assert (events["gap_execution"] == LIQUIDATE).all()
    assert (events["decision_date"] == decision).all()
    assert (closed.run.weights.loc[after, held] == 0.0).all()
    # The fee of that rebalance covers what was filled; the closed positions pay none.
    target, pretrade = closed.targets[decision], closed.run.weights.loc[decision]
    rest = target.index.difference(held)
    kept = pretrade.index.difference(held)
    filled = traded_notional(target[rest], pretrade[kept])
    assert closed.run.turnover[after] <= traded_notional(target, pretrade) + 1e-12
    assert closed.run.costs[after] == pytest.approx(
        FEE_BPS * BPS * closed.run.turnover[after] * closed.run.nav[decision], abs=1e-12
    )
    assert filled > 0


def test_the_study_reports_gap_closures(pair, tmp_path):
    _, b, held, _, _ = pair
    study = study_of(b, tmp_path / "gaps.jsonl", fees_bps=(0.0, FEE_BPS))
    assert (study.table["gap_events"] == len(held)).all()
    assert (study.table["gap_weight_closed"] > 0).all()
