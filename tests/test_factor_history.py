"""The opt-in pairwise factor covariance: a late factor keeps the others' full window."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_stress import perturbed

from factorpipe.combine import combine
from factorpipe.ledger import TrialLedger
from factorpipe.portfolio import MvoPortfolio, backtest_strategy
from factorpipe.risk import (
    MIN_FACTOR_HISTORY,
    pairwise_shrunk_covariance,
    shrunk_covariance,
)
from factorpipe.stress import (
    GAP_EXECUTION,
    LATE,
    THIN_LATE,
    StressRun,
    equal_weight,
    factor_window,
    first_difference,
    make_stress_panel,
    run_stress,
    truncate,
)

WINDOW = MvoPortfolio.risk_window
ENTRY = THIN_LATE.late_entry_month
PROBES = {"equal_weight": equal_weight}


def run(panel=None, **kwargs) -> StressRun:
    stress = make_stress_panel(THIN_LATE)
    return run_stress(
        stress.panel if panel is None else panel,
        stress.factors,
        gap_execution=GAP_EXECUTION,
        probes=PROBES,
        **kwargs,
    )


@pytest.fixture(scope="module")
def default() -> StressRun:
    return run()


@pytest.fixture(scope="module")
def pairwise() -> StressRun:
    return run(factor_history="pairwise")


def window_of(result: StressRun, bar: int) -> np.ndarray:
    """Factor returns of the model's factors in the window of ``bar``, missing values kept."""
    history = result.history
    use = result.models[bar][0]
    active = np.abs(np.nan_to_num(history.exposures[bar][use])).sum(axis=0) > 0
    active[history.n_industry :] = True
    rows = history.factor_returns[max(0, bar - WINDOW) : bar][:, active]
    return rows[~np.isnan(rows).all(axis=1)]


def late_bars(result: StressRun) -> list[int]:
    """Decision bars whose window holds a factor with missing returns."""
    return [bar for bar in sorted(result.models) if np.isnan(window_of(result, bar)).any()]


# --- the estimator -------------------------------------------------------------------


def test_pairwise_equals_the_shrunk_estimate_when_nothing_is_missing():
    rng = np.random.default_rng(0)
    mixing = rng.standard_normal((6, 6))
    returns = (
        rng.standard_normal((60, 6)) @ mixing * np.array([0.05, 0.04, 0.03, 0.01, 0.002, 0.001])
    )
    np.testing.assert_allclose(
        pairwise_shrunk_covariance(returns), shrunk_covariance(returns), rtol=1e-10, atol=0.0
    )


def test_each_factor_keeps_its_own_months():
    rng = np.random.default_rng(1)
    returns = rng.standard_normal((60, 4)) * np.array([0.05, 0.03, 0.01, 0.04])
    # A regime change inside the window, so 60 and 24 months give different variances.
    returns[:36] *= 2.0
    returns[:36, 3] = np.nan
    covariance = pairwise_shrunk_covariance(returns)
    np.testing.assert_allclose(np.diag(covariance)[:3], returns[:, :3].var(axis=0), rtol=1e-12)
    np.testing.assert_allclose(covariance[3, 3], returns[36:, 3].var(), rtol=1e-12)
    complete = shrunk_covariance(returns[36:])
    np.testing.assert_allclose(np.diag(complete)[:3], returns[36:, :3].var(axis=0), rtol=1e-12)
    assert (np.diag(covariance)[:3] > 2.0 * np.diag(complete)[:3]).all()
    assert np.linalg.eigvalsh(covariance)[0] > 0


def test_inconsistent_pairwise_correlations_are_made_positive_semidefinite():
    # a and b agree where both exist, b and c agree, a and c are opposite: no joint
    # distribution has these three correlations.
    rng = np.random.default_rng(2)
    u, v, w = 0.02 * rng.standard_normal((3, 30))
    nan = np.full(30, np.nan)
    returns = np.column_stack([np.r_[u, v, nan], np.r_[u, nan, w], np.r_[nan, -v, w]])
    scale = np.sqrt(np.nanvar(returns, axis=0))
    z = (returns - np.nanmean(returns, axis=0)) / scale
    raw = np.array([[np.nanmean(z[:, i] * z[:, j]) for j in range(3)] for i in range(3)])
    assert np.linalg.eigvalsh(raw)[0] < -0.5

    covariance = pairwise_shrunk_covariance(returns)
    assert np.isfinite(covariance).all()
    np.testing.assert_array_equal(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance)[0] > 0
    np.testing.assert_allclose(np.diag(covariance), scale**2, rtol=1e-12)
    correlation = covariance / np.outer(scale, scale)
    assert correlation[0, 1] > 0 and correlation[1, 2] > 0 and correlation[0, 2] < 0


@pytest.mark.parametrize("seed", range(20))
def test_pairwise_is_finite_and_positive_definite_with_scattered_missing_values(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 15))
    returns = rng.standard_normal((40, n)) @ rng.standard_normal((n, n))
    returns *= 10.0 ** rng.uniform(-4, -1, n)
    returns[rng.random(returns.shape) < 0.5] = np.nan
    returns[:3] = rng.standard_normal((3, n))  # every pair shares a month
    covariance = pairwise_shrunk_covariance(returns)
    assert np.isfinite(covariance).all()
    np.testing.assert_array_equal(covariance, covariance.T)
    scale = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose(scale**2, np.nanvar(returns, axis=0), rtol=1e-10)
    assert np.linalg.eigvalsh(covariance / np.outer(scale, scale))[0] > 0


def test_pairwise_needs_a_shared_month_for_every_pair():
    returns = np.array([[0.01, np.nan], [0.02, np.nan], [np.nan, 0.01], [np.nan, 0.03]])
    with pytest.raises(ValueError, match="month in which both"):
        pairwise_shrunk_covariance(returns)


# --- scenario (c) --------------------------------------------------------------------


def test_default_window_shrinks_and_pairwise_does_not(default, pairwise):
    bars = late_bars(pairwise)
    assert bars == late_bars(default)
    # 24 months after the entry the late industry is offered; 60 months after, its factor
    # would fill the window again.
    assert bars[0] == ENTRY + MIN_FACTOR_HISTORY and len(bars) == WINDOW - MIN_FACTOR_HISTORY
    for bar in bars:
        rows = window_of(pairwise, bar)
        old = ~np.isnan(rows).any(axis=0)
        assert old.sum() == rows.shape[1] - 1 and len(rows) == WINDOW

        use, model = default.models[bar]
        complete = factor_window(default.history, bar, use, WINDOW)
        assert MIN_FACTOR_HISTORY <= len(complete) == bar - ENTRY < WINDOW
        np.testing.assert_allclose(
            np.diag(model.factor_cov)[old], complete[:, old].var(axis=0), rtol=1e-10
        )

        model = pairwise.models[bar][1]
        np.testing.assert_array_equal(pairwise.models[bar][0], use)
        np.testing.assert_allclose(
            np.diag(model.factor_cov)[old], rows[:, old].var(axis=0), rtol=1e-10
        )
        np.testing.assert_allclose(
            model.factor_cov[~old, ~old], np.nanvar(rows[:, ~old], axis=0), rtol=1e-10
        )
        assert not np.allclose(
            np.diag(model.factor_cov)[old], complete[:, old].var(axis=0), rtol=1e-3
        )


def test_pairwise_changes_nothing_while_no_factor_return_is_missing(default, pairwise):
    bars = late_bars(pairwise)
    assert sorted(default.models) == sorted(pairwise.models)
    same = [bar for bar in default.models if bar not in bars]
    # The sample ends before the late factor fills the window again.
    assert len(same) > 40 and max(same) == bars[0] - 1 and bars[-1] == max(default.models)
    for bar in same:
        np.testing.assert_array_equal(
            pairwise.models[bar][1].factor_cov, default.models[bar][1].factor_cov
        )
        np.testing.assert_array_equal(
            pairwise.models[bar][1].idio_var, default.models[bar][1].idio_var
        )
    before = default.panel.dates[bars[0] - 1]
    difference = first_difference(pairwise, default, before)
    assert difference["dates"] > 40
    assert difference["weights"] == 0.0 and difference["variance"] == 0.0
    for bar in bars:
        assert not np.array_equal(
            pairwise.models[bar][1].factor_cov, default.models[bar][1].factor_cov
        )


def test_pairwise_covariances_are_finite_and_positive_definite(pairwise):
    assert len(pairwise.models) == len(pairwise.books["mvo"])
    for use, model in pairwise.models.values():
        assert np.isfinite(model.factor_cov).all()
        np.testing.assert_array_equal(model.factor_cov, model.factor_cov.T)
        assert np.linalg.eigvalsh(model.factor_cov)[0] > 0
        sigma = model.covariance()
        assert sigma.shape == (use.sum(), use.sum()) and np.isfinite(sigma).all()
        assert np.linalg.eigvalsh(sigma)[0] > 0
    for book in pairwise.books.values():
        assert np.isfinite(book[["total_var", "factor_var", "specific_var"]].to_numpy()).all()
        assert (book["factor_var"] >= 0).all()
    assert np.isfinite(pairwise.health.to_numpy()).all()
    assert (pairwise.health["factor_min_eigenvalue"] > 0).all()
    assert pairwise.health["level"].max() == 0


def test_late_industry_is_offered_at_the_same_decisions(default, pairwise):
    late = default.panel.assets[default.panel.industry_asof.iloc[-1] == LATE]
    pd.testing.assert_frame_equal(
        pairwise.weights["mvo"][late].notna(), default.weights["mvo"][late].notna()
    )
    assert pairwise.gap_positions == 0


@pytest.mark.parametrize("offset", [-2, MIN_FACTOR_HISTORY, MIN_FACTOR_HISTORY + 6, WINDOW - 1])
def test_pairwise_decisions_do_not_depend_on_later_months(pairwise, offset):
    bar = ENTRY + offset
    panel = pairwise.panel
    t = panel.dates[bar]
    for other in (
        run(panel=truncate(panel, bar + 1), factor_history="pairwise"),
        run(panel=perturbed(panel, bar), factor_history="pairwise"),
    ):
        difference = first_difference(other, pairwise, t)
        assert difference["dates"] > 10
        assert difference["weights"] == 0.0 and difference["variance"] == 0.0
        pd.testing.assert_frame_equal(
            other.health.loc[:t], pairwise.health.loc[:t], check_exact=True
        )
        checked = 0
        for b, (use, model) in other.models.items():
            if b <= bar:
                np.testing.assert_array_equal(use, pairwise.models[b][0])
                np.testing.assert_array_equal(model.factor_cov, pairwise.models[b][1].factor_cov)
                np.testing.assert_array_equal(
                    model.covariance(), pairwise.models[b][1].covariance()
                )
                checked += 1
        assert checked == len([b for b in pairwise.models if b <= bar])


def test_pairwise_model_ignores_factor_returns_from_the_decision_bar_on(pairwise):
    history = pairwise.history
    for bar in late_bars(pairwise)[::6]:
        use, model = pairwise.models[bar]
        poisoned = replace(history, factor_returns=history.factor_returns.copy())
        poisoned.factor_returns[bar:] = 1e6
        again = poisoned.model_at(bar, use, WINDOW, MvoPortfolio.vol_window, "pairwise")
        np.testing.assert_array_equal(again.factor_cov, model.factor_cov)


# --- options -------------------------------------------------------------------------


def test_unknown_or_misplaced_factor_history_is_rejected(default):
    stress = make_stress_panel(THIN_LATE)
    bar = max(default.models)
    with pytest.raises(ValueError, match="factor_history"):
        default.history.model_at(bar, default.models[bar][0], factor_history="available")
    scores = stress.panel.characteristics[stress.factors[0]]
    with pytest.raises(ValueError, match="factor_history"):
        MvoPortfolio(stress.panel, scores, stress.factors, factor_history="available")
    with pytest.raises(ValueError, match="structural"):
        MvoPortfolio(
            stress.panel,
            scores,
            stress.factors,
            risk_model="alpha_factors",
            factor_history="pairwise",
        )
    with pytest.raises(ValueError, match="complete months"):
        run(covariance="sample", factor_history="pairwise")


def test_backtest_strategy_records_factor_history_only_when_it_is_set(tmp_path):
    stress = make_stress_panel(replace(THIN_LATE, n_months=60, late_entry_month=30))
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    combination = combine(stress.panel, "equal", factors=stress.factors, ledger=ledger)
    kwargs = {"ledger": ledger, "gap_execution": GAP_EXECUTION}
    plain = backtest_strategy(stress.panel, combination, **kwargs)
    explicit = backtest_strategy(stress.panel, combination, factor_history="complete", **kwargs)
    opted = backtest_strategy(stress.panel, combination, factor_history="pairwise", **kwargs)
    assert "factor_history" not in plain.params
    assert explicit.trial_id == plain.trial_id
    assert opted.params["factor_history"] == "pairwise" and opted.trial_id != plain.trial_id
    with pytest.raises(ValueError, match="factor_history"):
        backtest_strategy(
            stress.panel, combination, portfolio="quantile", factor_history="pairwise", **kwargs
        )
