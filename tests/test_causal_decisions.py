"""Decisions at ``t`` on a tradable-signal panel do not depend on rows at ``t+1``.

Panels A and B are equal on every date up to ``t`` and differ only in which assets have a
row at ``t+1``. Everything decided at or before ``t`` must be the same in both; only the
labels formed at ``t`` and the accounting of the month after ``t`` may differ.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factorpipe.backtest import GAP_COLUMNS, Market, market_from_panel, run_backtest
from factorpipe.combine import METHODS, combine, factor_returns, standardize
from factorpipe.evaluation import information_coefficient, quantile_assignments
from factorpipe.ledger import TrialLedger
from factorpipe.panel import ExecutionPolicyError, Panel, PanelError
from factorpipe.portfolio import QuantilePortfolio, backtest_strategy, trailing_ic
from factorpipe.prefix import MAX_POSITION, SPECIAL, build, synthetic_crsp
from factorpipe.risk import build_risk_history
from factorpipe.synthetic import SyntheticConfig, make_panel

FACTORS = ["planted_strong", "planted_weak"]
LIQUIDATE = "liquidate_at_last_close"
#: Row of the decision date ``t``; the paired panels end at row ``T + 1``.
T = 70
NEW = "listed_at_t_plus_1"
PORTFOLIOS = {
    "mvo": {"portfolio": "mvo", "max_position": MAX_POSITION},
    "quantile": {"portfolio": "quantile"},
    "mvo_alpha_factors": {
        "portfolio": "mvo",
        "max_position": MAX_POSITION,
        "risk_model": "alpha_factors",
    },
}


def cut(panel: Panel, months: int) -> Panel:
    return replace(
        panel,
        returns=panel.returns.iloc[:months],
        characteristics={k: v.iloc[:months] for k, v in panel.characteristics.items()},
        industry_asof=panel.industry_asof.iloc[:months],
    )


def without_rows(panel: Panel, row: int, assets: list) -> Panel:
    """The same panel with no return and no characteristic for ``assets`` at ``row``."""

    def blank(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out.loc[out.index[row], assets] = np.nan
        return out

    return replace(
        panel,
        returns=blank(panel.returns),
        characteristics={k: blank(v) for k, v in panel.characteristics.items()},
    )


def run(panel: Panel, path, name: str = "mvo", **kwargs):
    ledger = TrialLedger(path)
    combination = combine(panel, "equal", factors=FACTORS, ledger=ledger)
    return backtest_strategy(panel, combination, ledger=ledger, **PORTFOLIOS[name], **kwargs)


def target_frame(strategy, panel: Panel) -> pd.DataFrame:
    frame = pd.DataFrame(strategy.targets).T.reindex(columns=panel.assets)
    frame.index = pd.DatetimeIndex(frame.index)
    return frame


@pytest.fixture(scope="module")
def full() -> Panel:
    """Seven years of the synthetic panel with as-of labels and tradable signals."""
    config = SyntheticConfig(n_assets=120, n_months=84, n_noise=0, n_industries=4, seed=2026)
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
def pair(full, tmp_path_factory):
    """Panels A and B, and the assets whose ``t+1`` rows B lacks.

    A ends at ``t+1`` and has one extra asset whose only row is ``t+1``. B drops, at
    ``t+1``, that asset and the two assets with the largest weights at ``t`` in A.
    """
    base = cut(full, T + 2)
    first = base.assets[0]
    only_last = pd.Series(np.nan, index=base.dates)
    only_last.iloc[-1] = 0.01

    def widened(frame: pd.DataFrame, column: pd.Series) -> pd.DataFrame:
        return pd.concat([frame, column.rename(NEW)], axis=1)

    a = replace(
        base,
        returns=widened(base.returns, only_last),
        characteristics={k: widened(v, only_last) for k, v in base.characteristics.items()},
        industry_asof=widened(base.industry_asof, base.industry_asof[first]),
    )
    folder = tmp_path_factory.mktemp("pair")
    at_t = run(a, folder / "pick.jsonl", gap_execution=LIQUIDATE).targets[a.dates[T]]
    stays = a.listed.iloc[T + 1]
    held = at_t[stays[at_t.index]].abs().sort_values(ascending=False).index[:2].tolist()
    b = without_rows(a, T + 1, [*held, NEW])
    return a, b, held


@pytest.fixture(scope="module")
def runs(pair, tmp_path_factory):
    a, b, _ = pair
    folder = tmp_path_factory.mktemp("runs")
    return {
        name: (
            run(a, folder / f"{name}-a.jsonl", name, gap_execution=LIQUIDATE),
            run(b, folder / f"{name}-b.jsonl", name, gap_execution=LIQUIDATE),
        )
        for name in ("mvo", "mvo_alpha_factors")
    }


def test_the_pair_differs_only_at_t_plus_1(pair):
    a, b, held = pair
    pd.testing.assert_frame_equal(a.returns.iloc[: T + 1], b.returns.iloc[: T + 1])
    for name in a.characteristics:
        pd.testing.assert_frame_equal(
            a.characteristics[name].iloc[: T + 1], b.characteristics[name].iloc[: T + 1]
        )
    pd.testing.assert_frame_equal(a.industry_asof, b.industry_asof)
    changed = a.listed.iloc[T + 1] != b.listed.iloc[T + 1]
    assert sorted(map(str, changed.index[changed])) == sorted(map(str, [*held, NEW]))
    assert a.listed.iloc[T + 1][[*held, NEW]].all()
    assert not b.listed.iloc[T + 1][[*held, NEW]].any()


def test_masks_at_t_do_not_read_t_plus_1(pair):
    a, b, held = pair
    pd.testing.assert_frame_equal(a.tradable.iloc[: T + 1], b.tradable.iloc[: T + 1])
    pd.testing.assert_frame_equal(a.eligible.iloc[: T + 1], b.eligible.iloc[: T + 1])
    assert b.tradable.iloc[T][held].all()
    # The label mask is the one that reads t+1, and only it differs.
    assert a.investable.iloc[T][held].all() and not b.investable.iloc[T][held].any()
    pd.testing.assert_frame_equal(a.investable.iloc[:T], b.investable.iloc[:T])


@pytest.mark.parametrize("method", METHODS)
def test_scores_and_combination_weights_are_bit_for_bit_equal_through_t(pair, method, tmp_path):
    a, b, held = pair
    one = combine(a, method, factors=FACTORS, ledger=TrialLedger(tmp_path / "a.jsonl"))
    two = combine(b, method, factors=FACTORS, ledger=TrialLedger(tmp_path / "b.jsonl"))
    pd.testing.assert_frame_equal(one.scores.iloc[: T + 1], two.scores.iloc[: T + 1])
    scored = two.scores.iloc[T][held]
    assert scored.notna().all() and (scored != 0.0).all()
    if one.weights is not None:
        pd.testing.assert_frame_equal(one.weights.iloc[: T + 1], two.weights.iloc[: T + 1])
        assert one.weights.iloc[T].notna().all()


def test_standardized_factors_and_quantiles_are_equal_through_t(pair):
    a, b, _ = pair
    np.testing.assert_array_equal(
        standardize(a, FACTORS)[: T + 1], standardize(b, FACTORS)[: T + 1]
    )
    for name in FACTORS:
        pd.testing.assert_frame_equal(
            quantile_assignments(a, name).iloc[: T + 1],
            quantile_assignments(b, name).iloc[: T + 1],
        )


def test_risk_exposures_and_estimates_are_bit_for_bit_equal_through_t(pair):
    a, b, held = pair
    one, two = build_risk_history(a, FACTORS), build_risk_history(b, FACTORS)
    np.testing.assert_array_equal(one.exposures[: T + 1], two.exposures[: T + 1])
    where = a.assets.get_indexer(held)
    assert np.isfinite(two.exposures[T][where]).all()
    # Rows before t are realized by t; row t is the label of t+1 and may differ.
    np.testing.assert_array_equal(one.factor_returns[:T], two.factor_returns[:T])
    np.testing.assert_array_equal(one.specific_returns[:T], two.specific_returns[:T])
    assert not np.array_equal(one.factor_returns[T], two.factor_returns[T], equal_nan=True)
    use = b.tradable.iloc[T].to_numpy()
    np.testing.assert_array_equal(one.covered(T), two.covered(T))
    np.testing.assert_array_equal(
        one.model_at(T, use).covariance(), two.model_at(T, use).covariance()
    )


def test_trailing_inputs_to_the_optimizer_are_equal_through_t(pair, tmp_path):
    a, b, _ = pair
    scores = combine(a, "equal", factors=FACTORS, ledger=TrialLedger(tmp_path / "a.jsonl")).scores
    for horizon in (1, 3):
        pd.testing.assert_series_equal(
            trailing_ic(a, scores, horizon).iloc[: T + 1],
            trailing_ic(b, scores, horizon).iloc[: T + 1],
        )
    z = standardize(a, FACTORS)
    pd.testing.assert_frame_equal(
        factor_returns(a, z, FACTORS).iloc[:T], factor_returns(b, z, FACTORS).iloc[:T]
    )


@pytest.mark.parametrize("name", ["mvo", "mvo_alpha_factors"])
def test_portfolio_weights_are_equal_through_t(pair, runs, name):
    a, b, held = pair
    one, two = (target_frame(r, a) for r in runs[name])
    through_t = a.dates[: T + 1]
    assert one.index[one.index <= a.dates[T]].equals(two.index[two.index <= a.dates[T]])
    assert a.dates[T] in two.index
    left = one.reindex(through_t)
    right = two.reindex(through_t)
    assert left.notna().equals(right.notna())
    # The optimizer is iterative, so weights are compared to 1e-8 and not bit for bit.
    np.testing.assert_allclose(left.fillna(0.0), right.fillna(0.0), atol=1e-8)
    assert (right.loc[a.dates[T], held].abs() > 1e-3).all()
    # What the book held at each close, which the optimizer starts from, is equal too.
    np.testing.assert_allclose(
        runs[name][0].run.weights.loc[through_t],
        runs[name][1].run.weights.loc[through_t],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        runs[name][0].run.nav[through_t], runs[name][1].run.nav[through_t], rtol=1e-10
    )


def test_quantile_weights_are_bit_for_bit_equal_through_t(pair, tmp_path):
    a, b, _ = pair
    books = []
    for panel, name in ((a, "a"), (b, "b")):
        ledger = TrialLedger(tmp_path / f"{name}.jsonl")
        decide = QuantilePortfolio(combine(panel, "equal", factors=FACTORS, ledger=ledger).scores)
        books.append([decide(panel.dates[i], SimpleNamespace(bar=i)) for i in range(T + 1)])
    for one, two in zip(*books, strict=True):
        pd.testing.assert_series_equal(one, two)
    assert (books[1][T] != 0.0).sum() > 20
    held = books[1][T][books[1][T] != 0.0].index
    assert not b.listed.iloc[T + 1][held].all()  # some of the book has no row at t+1
    run(b, tmp_path / "run.jsonl", "quantile", gap_execution=LIQUIDATE)
    with pytest.raises(ExecutionPolicyError):
        run(b, tmp_path / "run.jsonl", "quantile")


def test_investable_signals_do_depend_on_t_plus_1(pair):
    """The same pair on the default mask: the counterexample the tradable mask removes."""
    a, b, held = pair
    one = replace(a, signal_mask="investable")
    two = replace(b, signal_mask="investable")
    others = [x for x in a.assets if x not in (*held, NEW)]
    where = a.assets.get_indexer(others)
    before, after = standardize(one, FACTORS), standardize(two, FACTORS)
    np.testing.assert_array_equal(before[:T], after[:T])
    assert np.nanmax(np.abs(before[T][:, where] - after[T][:, where])) > 1e-6
    assert np.isnan(after[T][:, a.assets.get_indexer(held)]).all()
    assert not np.array_equal(
        build_risk_history(one, FACTORS).exposures[T],
        build_risk_history(two, FACTORS).exposures[T],
        equal_nan=True,
    )


# --- held into a gap -----------------------------------------------------------------------


def test_a_held_position_with_no_next_return_needs_a_rule(pair, tmp_path):
    _, b, held = pair
    assert b.interrupted == ()  # nothing marks the panel; the rule is asked for on the event
    with pytest.raises(ExecutionPolicyError, match="gap_execution"):
        run(b, tmp_path / "ledger.jsonl")
    with pytest.raises(ValueError, match="gap_return"):
        run(b, tmp_path / "ledger.jsonl", gap_execution="assumed_return")
    with pytest.raises(ValueError, match="gap_return"):
        run(b, tmp_path / "ledger.jsonl", gap_execution=LIQUIDATE, gap_return=-0.3)


def events_at(strategy, date: pd.Timestamp) -> pd.DataFrame:
    events = strategy.run.gap_events
    return events[events["gap_date"] == date].set_index("asset")


def test_liquidating_at_the_last_close_is_recorded_and_earns_nothing(pair, runs):
    a, b, held = pair
    one, two = runs["mvo"]
    t, after = b.dates[T], b.dates[T + 1]
    assert two.params["gap_execution"] == LIQUIDATE and two.params["signal_mask"] == "tradable"
    assert list(two.run.gap_events.columns) == GAP_COLUMNS
    events = events_at(two, after)
    assert set(events.index) - set(events_at(one, after).index) == set(held)
    target = two.targets[t]
    for asset in held:
        row = events.loc[asset]
        assert row["decision_date"] == t and row["gap_execution"] == LIQUIDATE
        assert row["target_weight"] == pytest.approx(target[asset], abs=1e-12)
        assert row["assumed_return"] == 0.0 and row["assumed_pnl"] == 0.0
    assert (two.run.weights.loc[after, held] == 0.0).all()
    # The month after t is the observed returns of the positions that have one.
    observed = b.returns.loc[after]
    expected = float((target * observed.reindex(target.index)).sum(skipna=True))
    assert two.run.returns[after] == pytest.approx(expected, abs=1e-12)


def test_an_assumed_return_is_applied_and_kept_apart_from_observed_returns(pair, runs, tmp_path):
    _, b, held = pair
    liquidated = runs["mvo"][1]
    assumed = run(b, tmp_path / "ledger.jsonl", gap_execution="assumed_return", gap_return=-0.3)
    assert assumed.params["gap_return"] == -0.3
    t, after = b.dates[T], b.dates[T + 1]
    target = assumed.targets[t]
    np.testing.assert_allclose(target, liquidated.targets[t], atol=1e-8)
    events = events_at(assumed, after)
    assert set(held) <= set(events.index)
    assert (events["assumed_return"] == -0.3).all()
    nav_t = assumed.run.nav[t]
    for asset in held:
        assert events.loc[asset, "assumed_pnl"] == pytest.approx(-0.3 * target[asset] * nav_t)
    observed = float((target * b.returns.loc[after].reindex(target.index)).sum(skipna=True))
    from_assumption = events["assumed_pnl"].sum() / nav_t
    assert abs(from_assumption) > 1e-4
    assert assumed.run.returns[after] == pytest.approx(observed + from_assumption, abs=1e-12)


def test_assumed_return_is_refused_on_investable_signals(pair):
    _, b, _ = pair
    with pytest.raises(ValueError, match="tradable"):
        market_from_panel(
            replace(b, signal_mask="investable"), gap_execution="assumed_return", gap_return=0.0
        )
    with pytest.raises(PanelError, match="signal_mask"):
        replace(b, signal_mask="listed")


def test_a_coverage_end_in_the_crsp_build_asks_for_a_rule(tmp_path):
    crsp = synthetic_crsp("sic_change")
    last = crsp["mthcaldt"].max()
    ends_early = crsp[~((crsp["permno"] == SPECIAL) & (crsp["mthcaldt"] == last))]
    whole = build(crsp, tmp_path / "whole.jsonl", "causal")
    assert whole.panel.signal_mask == "tradable" and whole.panel.interrupted == ()
    decision = whole.panel.dates[-2]
    assert abs(whole.weights.loc[decision, SPECIAL]) > 1e-3
    with pytest.raises(ExecutionPolicyError, match=str(SPECIAL)):
        build(ends_early, tmp_path / "short.jsonl", "causal")
    closed = build(ends_early, tmp_path / "closed.jsonl", "causal", LIQUIDATE)
    np.testing.assert_allclose(
        closed.weights.loc[:decision].fillna(0.0), whole.weights.loc[:decision].fillna(0.0),
        atol=1e-8,
    )  # fmt: skip
    np.testing.assert_array_equal(closed.exposures[:-1], whole.exposures[:-1])


# --- the engine on a hand-built market -----------------------------------------------------

DATES = pd.date_range("2000-01-31", periods=4, freq="ME")


def tiny_market(b_stops: bool, **kwargs) -> Market:
    close = pd.DataFrame({"a": [1.0, 1.1, 1.21, 1.21], "b": [1.0, 1.0, 2.0, 2.0]}, index=DATES)
    if b_stops:
        close.loc[DATES[2] :, "b"] = np.nan
    open_ = close.shift(1).where(close.notna())
    return Market(open=open_, close=close, explicit_gaps=True, **kwargs)


def half_each(t, snapshot):
    return pd.Series({"a": 0.5, "b": 0.5})


def test_engine_raises_only_when_a_position_is_held_into_the_gap():
    with pytest.raises(ExecutionPolicyError, match="2000-03-31"):
        run_backtest(tiny_market(True), half_each)

    def leaves_b(t, snapshot):
        return pd.Series({"a": 0.5, "b": 0.5 if t == DATES[0] else 0.0})

    out = run_backtest(tiny_market(True), leaves_b)  # sold at the close before the gap
    assert out.gap_events.empty
    assert out.weights.loc[DATES[2], "b"] == 0.0
    assert out.nav[DATES[2]] == pytest.approx(1.05 * 1.05)
    assert run_backtest(tiny_market(False), half_each).gap_events.empty


def test_engine_gap_rules_on_a_position_that_is_kept():
    kept = run_backtest(tiny_market(True, gap_execution=LIQUIDATE), half_each)
    event = kept.gap_events.iloc[0]
    assert (kept.gap_events["asset"] == "b").all()
    # The rule keeps asking for b after it stopped trading: recorded, with nothing held.
    again = kept.gap_events.iloc[1]
    assert len(kept.gap_events) == 2 and again["gap_date"] == DATES[3]
    assert again["held_weight"] == 0.0 and again["target_weight"] == 0.5
    assert event["decision_date"] == DATES[1] and event["gap_date"] == DATES[2]
    assert event["held_weight"] == pytest.approx(0.5 / 1.05)
    assert event["target_weight"] == 0.5 and event["assumed_pnl"] == 0.0
    assert kept.nav[DATES[2]] == pytest.approx(1.05 * 1.05)

    haircut = run_backtest(
        tiny_market(True, gap_execution="assumed_return", gap_return=-0.4, cost_rate=0.01),
        half_each,
    )
    event = haircut.gap_events.iloc[0]
    nav = haircut.nav[DATES[1]]
    assert event["assumed_return"] == -0.4
    assert event["assumed_pnl"] == pytest.approx(-0.4 * 0.5 * nav)
    # Back to one half each: a is sold from 0.55 to 0.52 and b bought from 0.50 to 0.52.
    cost = 0.01 * (0.03 + 0.02)
    assert haircut.nav[DATES[2]] == pytest.approx(nav * (1 + 0.5 * 0.1 - 0.5 * 0.4) - cost)
    assert haircut.weights.loc[DATES[2], "b"] == 0.0

    def no_orders_after_first(t, snapshot):
        return half_each(t, snapshot) if t == DATES[0] else None

    drifted = run_backtest(tiny_market(True, gap_execution=LIQUIDATE), no_orders_after_first)
    event = drifted.gap_events.iloc[0]
    assert event["target_weight"] == event["held_weight"] == pytest.approx(0.5 / 1.05)


def test_engine_shows_the_same_book_at_t_whether_or_not_the_asset_trades_at_t_plus_1():
    seen = {}

    def recording(key):
        def decide(t, snapshot):
            seen[key, t] = snapshot.weights.copy()
            return half_each(t, snapshot)

        return decide

    run_backtest(tiny_market(False), recording("stays"))
    run_backtest(tiny_market(True, gap_execution=LIQUIDATE), recording("stops"))
    for t in DATES[:2]:
        pd.testing.assert_series_equal(seen["stays", t], seen["stops", t])
    assert seen["stops", DATES[1]]["b"] > 0.4
    with pytest.raises(ValueError, match="explicit_gaps"):
        tiny_market(True, last_bar=pd.Series({"b": DATES[1]}))


# --- a sample cut at t against the whole sample --------------------------------------------


def test_a_panel_cut_at_t_agrees_with_the_whole_panel_through_t(full, tmp_path):
    short = cut(full, T + 1)
    pd.testing.assert_frame_equal(short.tradable, full.tradable.iloc[: T + 1])
    for method in ("icir", "ridge"):
        one = combine(short, method, factors=FACTORS, ledger=TrialLedger(tmp_path / "s.jsonl"))
        two = combine(full, method, factors=FACTORS, ledger=TrialLedger(tmp_path / "l.jsonl"))
        pd.testing.assert_frame_equal(one.scores, two.scores.iloc[: T + 1])
        pd.testing.assert_frame_equal(one.weights, two.weights.iloc[: T + 1])
        assert one.scores.iloc[T].notna().sum() > 50  # the last row is scored
    brief, long = build_risk_history(short, FACTORS), build_risk_history(full, FACTORS)
    np.testing.assert_array_equal(brief.exposures, long.exposures[: T + 1])
    np.testing.assert_array_equal(brief.factor_returns[:T], long.factor_returns[:T])
    assert np.isnan(brief.factor_returns[T]).all()  # no label for the last row yet

    one = run(short, tmp_path / "short.jsonl", gap_execution=LIQUIDATE)
    two = run(full, tmp_path / "long.jsonl", gap_execution=LIQUIDATE)
    left, right = target_frame(one, short), target_frame(two, full).loc[: short.dates[T]]
    assert left.index[-1] == short.dates[T] and left.index.equals(right.index)
    assert left.notna().equals(right.notna())
    np.testing.assert_allclose(left.fillna(0.0), right.fillna(0.0), atol=1e-8)
    assert left.iloc[-1].abs().sum() > 0.5
    np.testing.assert_allclose(one.run.weights, two.run.weights.loc[: short.dates[T]], atol=1e-8)


# --- labels --------------------------------------------------------------------------------


def test_a_label_reads_its_own_window_and_nothing_later(full):
    """Whether a listing ended in a delisting or a gap is settled by later rows, so a
    label on a tradable-signal panel does not use it: a broken window is missing."""
    ends = full.listed & ~full.listed.shift(-1, fill_value=True)
    asset = ends.any()[ends.any()].index[0]
    last = full.dates.get_loc(ends[asset].idxmax())
    assert 3 < last < len(full.dates) - 4
    labels = full.forward_returns(3)
    assert np.isfinite(labels.iloc[last - 3][asset])
    assert labels.iloc[last - 2 : last + 1][asset].isna().all()
    marked = replace(full, interrupted=(asset,))
    pd.testing.assert_frame_equal(marked.forward_returns(3), labels)
    # On investable signals the same window is cash-filled unless the asset is marked.
    legacy = replace(full, signal_mask="investable")
    assert np.isfinite(legacy.forward_returns(3).iloc[last - 2][asset])
    assert np.isnan(replace(legacy, interrupted=(asset,)).forward_returns(3).iloc[last - 2][asset])
    for horizon in (1, 3):
        short = cut(full, T + 1)
        whole = full.forward_returns(horizon).iloc[: T + 1 - horizon]
        pd.testing.assert_frame_equal(short.forward_returns(horizon).iloc[:-horizon], whole)
        for name in FACTORS:
            pd.testing.assert_series_equal(
                information_coefficient(short, name, horizon).iloc[:-horizon],
                information_coefficient(full, name, horizon).iloc[: T + 1 - horizon],
            )
