"""The opt-in causal components run together, on synthetic panels only.

Three combinations are checked end to end through ``backtest_strategy``:

- (a) cost-aware optimization with the pairwise factor covariance, on the panel with a
  late-entering industry;
- (b) cost-aware optimization with the insolvency guard, on a book levered far past
  what its net asset value can carry;
- (c) cost-aware optimization against the zero-cost holdings, on the panel with a
  regime shift.

Timing. A decision at the close of ``t`` reads rows dated ``t`` or earlier. Its trade,
turnover and fee are booked in bar ``t+1``, and the risk model at ``t`` uses factor and
specific returns in rows before ``t``. Nothing here reads a file other than the ledger a
test writes under ``tmp_path``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from robust_mvo.risk_model import FactorRiskModel
from test_stress import perturbed

from factorpipe.backtest import InsolventBookError
from factorpipe.combine import combine
from factorpipe.costs import BPS, CostStudy, cost_study, decision_turnover
from factorpipe.ledger import TrialLedger
from factorpipe.panel import Panel
from factorpipe.portfolio import MvoPortfolio, StrategyRun, backtest_strategy
from factorpipe.risk import MIN_FACTOR_HISTORY, RiskHistory, build_risk_history
from factorpipe.stress import (
    GAP_EXECUTION,
    LATE,
    THIN_LATE,
    StressConfig,
    StressPanel,
    factor_window,
    make_stress_panel,
    truncate,
    variance_decomposition,
)

WINDOW = MvoPortfolio.risk_window
SPECIFIC_WINDOW = MvoPortfolio.vol_window
ENTRY = THIN_LATE.late_entry_month
#: Basis points per dollar traded.
FEE_BPS = 20.0
HIGH_FEE_BPS = 80.0
SMALL = StressConfig(n_assets=60, n_months=84, n_industries=4)
SHIFT_MONTH = 60
SHIFTED = replace(SMALL, shift_month=SHIFT_MONTH, vol_multiplier=2.5, industry_correlation=0.85)
#: Sixty times gross with almost no risk aversion.
LEVERED = {"max_gross": 60.0, "max_position": 2.0, "gamma": 0.01}


def strategy(stress: StressPanel, folder, panel: Panel | None = None, **kwargs) -> StrategyRun:
    """One mean-variance backtest on a stress panel, with its own ledger file."""
    panel = stress.panel if panel is None else panel
    ledger = TrialLedger(folder / "trials.jsonl")
    combination = combine(panel, "equal", factors=stress.factors, ledger=ledger)
    return backtest_strategy(
        panel, combination, ledger=ledger, gap_execution=GAP_EXECUTION, **kwargs
    )


def models(
    panel: Panel, factors: list[str], result: StrategyRun
) -> tuple[RiskHistory, dict[int, tuple[np.ndarray, FactorRiskModel, np.ndarray]]]:
    """The risk model behind each decision of ``result``: bar -> (assets, model, weights).

    Rebuilt from the panel with the settings the run recorded. The optimizer returns a
    weight for exactly the assets it was offered, so the index of a target is the asset
    mask of its model.
    """
    history = build_risk_history(panel, factors)
    out = {}
    for t, target in result.targets.items():
        bar = panel.dates.get_loc(t)
        use = panel.assets.isin(target.index)
        assert panel.assets[use].equals(target.index)
        model = history.model_at(
            bar, use, WINDOW, SPECIFIC_WINDOW, result.params.get("factor_history", "complete")
        )
        assert model is not None
        out[bar] = (use, model, target.to_numpy(dtype=float))
    return history, out


def window_rows(history: RiskHistory, bar: int, use: np.ndarray) -> np.ndarray:
    """Factor returns in the window of ``bar`` for the model's factors, missing values kept."""
    active = np.abs(np.nan_to_num(history.exposures[bar][use])).sum(axis=0) > 0
    active[history.n_industry :] = True
    rows = history.factor_returns[max(0, bar - WINDOW) : bar][:, active]
    return rows[~np.isnan(rows).all(axis=1)]


def assert_same_through(one: StrategyRun, two: StrategyRun, t: pd.Timestamp) -> int:
    """Every decision and every booked number up to ``t`` is equal, bit for bit."""
    dates = [d for d in two.targets if d <= t]
    assert [d for d in one.targets if d <= t] == dates
    for d in dates:
        pd.testing.assert_series_equal(one.targets[d], two.targets[d], check_exact=True)
    pd.testing.assert_series_equal(one.levels.loc[:t], two.levels.loc[:t], check_exact=True)
    pd.testing.assert_series_equal(one.run.nav.loc[:t], two.run.nav.loc[:t], check_exact=True)
    pd.testing.assert_series_equal(one.run.costs.loc[:t], two.run.costs.loc[:t], check_exact=True)
    pd.testing.assert_series_equal(
        one.run.turnover.loc[:t], two.run.turnover.loc[:t], check_exact=True
    )
    pd.testing.assert_frame_equal(
        one.run.weights.loc[:t], two.run.weights.loc[:t], check_exact=True
    )
    return len(dates)


def assert_same_run(one: StrategyRun, two: StrategyRun) -> None:
    assert_same_through(one, two, one.run.nav.index[-1])
    assert list(one.targets) == list(two.targets)
    pd.testing.assert_frame_equal(one.run.trades, two.run.trades, check_exact=True)
    pd.testing.assert_frame_equal(one.run.gap_events, two.run.gap_events, check_exact=True)


# --- (a) cost-aware optimization with the pairwise covariance, late-entering industry ---


@pytest.fixture(scope="module")
def late() -> StressPanel:
    return make_stress_panel(THIN_LATE)


@pytest.fixture(scope="module")
def late_runs(late, tmp_path_factory) -> dict[str, StrategyRun]:
    folder = tmp_path_factory.mktemp("late")
    runs = {}
    for name, fee in (("zero_cost", 0.0), ("cost_aware", FEE_BPS)):
        (folder / name).mkdir()
        runs[name] = strategy(late, folder / name, cost_rate=fee * BPS, factor_history="pairwise")
    return runs


@pytest.fixture(scope="module")
def late_models(late, late_runs):
    return models(late.panel, late.factors, late_runs["cost_aware"])


def test_cost_aware_pairwise_run_trades_the_late_industry_and_pays_the_fee(late, late_runs):
    aware, free = late_runs["cost_aware"], late_runs["zero_cost"]
    assert aware.params["factor_history"] == "pairwise"
    assert aware.params["cost_rate"] == FEE_BPS * BPS and free.params["cost_rate"] == 0.0
    assert aware.trial_id != free.trial_id
    assert list(aware.targets) == list(free.targets) and len(aware.targets) > 100
    assert aware.levels.max() == 0 and free.levels.max() == 0
    assert aware.run.gap_events.empty and (aware.run.nav > 0).all()

    panel = late.panel
    members = panel.assets[panel.industry_asof.iloc[-1] == LATE]
    first = panel.dates[ENTRY + MIN_FACTOR_HISTORY]
    # The late industry is listed from ENTRY and offered once its factor has 24 returns.
    for t, target in aware.targets.items():
        assert target.index.isin(members).any() == (t >= first)
    held = pd.DataFrame(aware.targets).T.reindex(columns=members)
    assert held.loc[first:].abs().to_numpy().max() > 0

    # The fee is charged on what the engine trades, and the optimizer trades less for it.
    assert free.run.costs.sum() == 0.0 and aware.run.costs.sum() > 0
    np.testing.assert_allclose(
        aware.run.costs.iloc[1:],
        FEE_BPS * BPS * aware.run.turnover.iloc[1:] * aware.run.nav.shift(1).iloc[1:],
        rtol=1e-9,
        atol=1e-15,
    )
    assert aware.run.turnover.sum() < 0.5 * free.run.turnover.sum()


@pytest.mark.parametrize(
    "offset", [-2, MIN_FACTOR_HISTORY - 1, MIN_FACTOR_HISTORY, MIN_FACTOR_HISTORY + 6]
)
def test_cost_aware_pairwise_decisions_do_not_depend_on_rows_after_t(
    late, late_runs, late_models, tmp_path, offset
):
    bar = ENTRY + offset
    panel, full = late.panel, late_runs["cost_aware"]
    t = panel.dates[bar]

    # Row t+1 exists with other values and with 20 delistings, or does not exist at all.
    next_row = perturbed(truncate(panel, bar + 2), bar)
    returns = next_row.returns.copy()
    gone = full.targets[t].abs().sort_values().index[-20:]
    returns.loc[returns.index[bar + 1], gone] = np.nan
    variants = {
        "row t+1 changed": next_row,
        "row t+1 changed, held assets delisted": replace(next_row, returns=returns),
        "every later row changed": perturbed(panel, bar),
        "no row after t": truncate(panel, bar + 1),
    }
    for name, changed in variants.items():
        (tmp_path / name).mkdir()
        other = strategy(
            late, tmp_path / name, panel=changed, cost_rate=FEE_BPS * BPS, factor_history="pairwise"
        )
        assert assert_same_through(other, full, t) > 10, name
        _, rebuilt = models(changed, late.factors, other)
        checked = 0
        for b, (use, model, _) in rebuilt.items():
            if b <= bar:
                np.testing.assert_array_equal(use, late_models[1][b][0])
                np.testing.assert_array_equal(model.factor_cov, late_models[1][b][1].factor_cov)
                np.testing.assert_array_equal(model.idio_var, late_models[1][b][1].idio_var)
                checked += 1
        assert checked == len([b for b in late_models[1] if b <= bar]), name
        if "delisted" in name:
            events = other.run.gap_events
            assert set(events["asset"]) == set(gone)
            assert (pd.DatetimeIndex(events["gap_date"]) == panel.dates[bar + 1]).all()

    # The comparison is not empty: the changed rows do change what happens after t.
    later = strategy(
        late,
        tmp_path,
        panel=variants["every later row changed"],
        cost_rate=FEE_BPS * BPS,
        factor_history="pairwise",
    )
    after = panel.dates[bar + 1]
    assert later.run.nav[after] != full.run.nav[after]
    assert not later.targets[after].equals(full.targets[after])


def test_cost_aware_pairwise_covariances_are_finite_and_positive_semidefinite(
    late_runs, late_models
):
    _, by_bar = late_models
    assert len(by_bar) == len(late_runs["cost_aware"].targets)
    for use, model, weights in by_bar.values():
        assert np.isfinite(model.factor_cov).all()
        np.testing.assert_array_equal(model.factor_cov, model.factor_cov.T)
        assert np.linalg.eigvalsh(model.factor_cov)[0] > 0
        sigma = model.covariance()
        assert sigma.shape == (use.sum(), use.sum()) and np.isfinite(sigma).all()
        assert np.linalg.eigvalsh(sigma)[0] > 0
        parts = variance_decomposition(model, weights)
        assert np.isfinite(list(parts.values())).all()
        assert parts["factor"] >= 0 and parts["specific"] > 0
        assert parts["total"] == pytest.approx(parts["factor"] + parts["specific"], rel=1e-10)


def test_factors_present_before_the_entry_keep_their_sixty_months(late_models):
    history, by_bar = late_models
    short = [
        bar for bar, (use, _, _) in by_bar.items() if np.isnan(window_rows(history, bar, use)).any()
    ]
    # From the first decision that offers the late industry to the end of the sample.
    assert short[0] == ENTRY + MIN_FACTOR_HISTORY and short[-1] == max(by_bar)
    assert len(short) == WINDOW - MIN_FACTOR_HISTORY
    for bar in short:
        use, model, _ = by_bar[bar]
        rows = window_rows(history, bar, use)
        old = ~np.isnan(rows).any(axis=0)
        assert old.sum() == rows.shape[1] - 1 and len(rows) == WINDOW
        assert (~np.isnan(rows[:, ~old])).sum() == bar - ENTRY
        np.testing.assert_allclose(
            np.diag(model.factor_cov)[old], rows[:, old].var(axis=0), rtol=1e-10
        )
        np.testing.assert_allclose(
            model.factor_cov[~old, ~old], np.nanvar(rows[:, ~old], axis=0), rtol=1e-10
        )
        # Months in which every factor has a return: what the default would be left with.
        complete = factor_window(history, bar, use, WINDOW)
        assert MIN_FACTOR_HISTORY <= len(complete) == bar - ENTRY < WINDOW
        assert not np.allclose(
            np.diag(model.factor_cov)[old], complete[:, old].var(axis=0), rtol=1e-3
        )


# --- (b) cost-aware optimization with the insolvency guard ------------------------------


def test_guard_stops_a_levered_cost_aware_book_at_its_first_non_positive_value(tmp_path):
    stress = make_stress_panel(SMALL)
    (tmp_path / "open").mkdir()
    (tmp_path / "guarded").mkdir()
    settings = {"cost_rate": HIGH_FEE_BPS * BPS, **LEVERED}
    unguarded = strategy(stress, tmp_path / "open", **settings)
    nav = unguarded.run.nav
    assert (nav <= 0).any() and nav.iloc[0] > 0
    first = int(np.flatnonzero(nav.to_numpy() <= 0)[0])
    assert first > stress.panel.dates.get_loc(min(unguarded.targets))

    with pytest.raises(InsolventBookError) as caught:
        strategy(stress, tmp_path / "guarded", raise_on_insolvency=True, **settings)
    error = caught.value
    assert error.value <= 0 and error.stage in ("fill", "close")
    assert error.bar == first and error.date == nav.index[first]
    if error.stage == "close":
        assert error.value == nav.iloc[first]
    # Up to the bar before, the guarded run is the unguarded one.
    pd.testing.assert_series_equal(error.nav, nav.iloc[:first], check_exact=True)
    assert (error.nav > 0).all()

    # The book was trading at the fee, with the cost term in its objective, until then.
    assert unguarded.run.costs.iloc[:first].sum() > 0
    assert unguarded.run.turnover.iloc[:first].max() > 2.0

    # Both runs are the same trial. Only the one that finished has a result.
    for name, has_result in (("open", True), ("guarded", False)):
        ledger = TrialLedger(tmp_path / name / "trials.jsonl")
        assert [t["id"] for t in ledger.trials()][-1] == unguarded.trial_id
        assert (unguarded.trial_id in ledger.results()) == has_result
    assert "raise_on_insolvency" not in unguarded.params


def test_fees_are_part_of_what_the_guard_sees(tmp_path):
    stress = make_stress_panel(SMALL)
    bars = {}
    for fee in (0.0, HIGH_FEE_BPS):
        folder = tmp_path / f"fee{fee:.0f}"
        folder.mkdir()
        with pytest.raises(InsolventBookError) as caught:
            strategy(stress, folder, cost_rate=fee * BPS, raise_on_insolvency=True, **LEVERED)
        bars[fee] = caught.value
    # The runs agree until the first trade is charged, in the bar after the first decision.
    first_fill = len(bars[0.0].nav.index.intersection(bars[HIGH_FEE_BPS].nav.index))
    shared = bars[0.0].nav.index[:first_fill]
    differs = bars[0.0].nav[shared] != bars[HIGH_FEE_BPS].nav[shared]
    assert differs.any()
    start = int(np.flatnonzero(differs.to_numpy())[0])
    assert start >= 1 and not differs.iloc[:start].any()
    assert bars[HIGH_FEE_BPS].nav.iloc[start] < bars[0.0].nav.iloc[start]


def test_guard_changes_nothing_in_a_solvent_cost_aware_pairwise_run(late, late_runs, tmp_path):
    guarded = strategy(
        late,
        tmp_path,
        cost_rate=FEE_BPS * BPS,
        factor_history="pairwise",
        raise_on_insolvency=True,
    )
    plain = late_runs["cost_aware"]
    assert (plain.run.nav > 0).all()
    assert guarded.trial_id == plain.trial_id and guarded.params == plain.params
    assert_same_run(guarded, plain)


# --- (c) regime shift: cost-aware optimization against the zero-cost holdings -----------


@pytest.fixture(scope="module")
def shifted() -> StressPanel:
    return make_stress_panel(SHIFTED)


@pytest.fixture(scope="module")
def study(shifted, tmp_path_factory) -> CostStudy:
    ledger = TrialLedger(tmp_path_factory.mktemp("shift") / "trials.jsonl")
    combination = combine(shifted.panel, "equal", factors=shifted.factors, ledger=ledger)
    return cost_study(
        shifted.panel,
        combination,
        ledger=ledger,
        gap_execution=GAP_EXECUTION,
        fees_bps=(0.0, FEE_BPS),
        n_draws=200,
    )


@pytest.mark.parametrize("fee", [0.0, FEE_BPS])
def test_ex_ante_variance_splits_into_factor_and_specific_across_the_shift(shifted, study, fee):
    result = study.runs[fee]
    _, by_bar = models(shifted.panel, shifted.factors, result)
    assert len(by_bar) == len(result.targets) > 40
    rows = {}
    for bar, (_, model, weights) in by_bar.items():
        parts = variance_decomposition(model, weights)
        assert np.isfinite(list(parts.values())).all()
        assert parts["factor"] >= 0 and parts["specific"] > 0
        assert parts["total"] == pytest.approx(parts["factor"] + parts["specific"], rel=1e-10)
        assert np.linalg.eigvalsh(model.factor_cov)[0] > 0
        rows[bar] = parts
    # Decisions on both sides of the shift are covered.
    assert min(rows) < SHIFT_MONTH - 1 and max(rows) >= SHIFT_MONTH + 12


def test_cost_aware_book_trades_less_than_the_zero_cost_holdings(shifted, study):
    free, aware = study.runs[0.0], study.runs[FEE_BPS]
    assert aware.params["cost_rate"] == FEE_BPS * BPS and aware.trial_id != free.trial_id
    assert free.run.gap_events.empty and aware.run.gap_events.empty

    # The post-hoc rows are the zero-cost holdings with the fee deducted afterwards.
    months = study.traded.index
    pd.testing.assert_series_equal(
        study.traded[("posthoc", FEE_BPS)], free.run.turnover[months], check_names=False
    )
    pd.testing.assert_series_equal(
        study.traded[("cost_aware", FEE_BPS)], aware.run.turnover[months], check_names=False
    )
    np.testing.assert_allclose(
        study.net_returns[("posthoc", FEE_BPS)],
        free.run.returns[months] - FEE_BPS * BPS * free.run.turnover[months],
        rtol=0.0,
        atol=1e-15,
    )

    # Booked turnover is what the decisions asked for, one bar later.
    dates = shifted.panel.dates
    for result in (free, aware):
        asked = decision_turnover(result)
        booked = result.run.turnover[dates[dates.get_indexer(asked.index[:-1]) + 1]]
        np.testing.assert_allclose(booked.to_numpy(), asked.iloc[:-1].to_numpy(), atol=1e-10)

    column = "mean_one_way_turnover_per_month"
    table = study.table
    assert table.loc[("cost_aware", 0.0), column] == table.loc[("posthoc", 0.0), column]
    assert table.loc[("posthoc", FEE_BPS), column] == table.loc[("posthoc", 0.0), column]
    assert (
        table.loc[("cost_aware", FEE_BPS), column] < 0.75 * table.loc[("posthoc", FEE_BPS), column]
    )
    # In both regimes, not only on average. A fill in bar s belongs to the decision at s-1.
    calm = months < dates[SHIFT_MONTH]
    for phase in (calm, ~calm):
        assert phase.sum() >= 20
        fixed = study.traded.loc[phase, ("posthoc", FEE_BPS)].sum()
        assert study.traded.loc[phase, ("cost_aware", FEE_BPS)].sum() < 0.75 * fixed
    drag = table["cost_drag_per_year"]
    assert 0 < drag[("cost_aware", FEE_BPS)] < drag[("posthoc", FEE_BPS)]
    assert drag[("cost_aware", 0.0)] == 0.0 and drag[("posthoc", 0.0)] == 0.0


def test_cost_aware_decisions_before_the_shift_equal_the_calm_panel(shifted, study, tmp_path):
    calm = make_stress_panel(SMALL)
    result = strategy(calm, tmp_path, cost_rate=FEE_BPS * BPS)
    aware = study.runs[FEE_BPS]
    # Month 60 is the first stressed one. The decision at 59 is the last made on calm rows.
    last_calm = calm.panel.dates[SHIFT_MONTH - 1]
    assert assert_same_through(aware, result, last_calm) > 10
    after = calm.panel.dates[SHIFT_MONTH]
    assert aware.run.nav[after] != result.run.nav[after]
    assert not aware.targets[after].equals(result.targets[after])
