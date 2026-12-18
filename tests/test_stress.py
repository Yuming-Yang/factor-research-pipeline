"""Stress tests of the causal risk model and optimizer on synthetic panels."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from robust_mvo.covariance import sample_covariance
from robust_mvo.risk_model import FactorRiskModel

from factorpipe.panel import ExecutionPolicyError
from factorpipe.portfolio import MvoPortfolio
from factorpipe.stress import (
    COVARIANCES,
    GAP_EXECUTION,
    LATE,
    SHIFT,
    SHOCK,
    THIN_LATE,
    StressConfig,
    StressRun,
    _cell,
    _markdown,
    calibration,
    equal_weight,
    factor_window,
    first_difference,
    industry_tilt,
    make_stress_panel,
    max_drawdown,
    realized_return,
    render_report,
    run_stress,
    scenario_tables,
    shock_attribution,
    time_to_adapt,
    truncate,
    variance_decomposition,
)
from factorpipe.synthetic import SyntheticConfig, make_panel

SMALL = StressConfig(n_assets=60, n_months=84, n_industries=4)
#: One small config per scenario, each with its stress inside the decision dates.
REGIMES = {
    "calm": SMALL,
    "shift": replace(SMALL, shift_month=60, vol_multiplier=2.5, industry_correlation=0.85),
    "thin_late": replace(SMALL, thin_industry_size=3, late_industry_size=6, late_entry_month=40),
    "shock": replace(SMALL, shock_month=60, shock_return=-0.25),
}
PROBES = {"equal_weight": equal_weight}


def run(config: StressConfig, panel=None, **kwargs) -> StressRun:
    stress = make_stress_panel(config)
    kwargs.setdefault("probes", PROBES)
    kwargs.setdefault("gap_execution", GAP_EXECUTION)
    return run_stress(panel if panel is not None else stress.panel, stress.factors, **kwargs)


@pytest.fixture(scope="module")
def runs() -> dict[str, StressRun]:
    return {name: run(config) for name, config in REGIMES.items()}


@pytest.fixture(scope="module")
def tables() -> dict:
    return scenario_tables()


def assert_same_run(one: StressRun, two: StressRun) -> None:
    for name in one.books:
        pd.testing.assert_frame_equal(one.weights[name], two.weights[name], check_exact=True)
        pd.testing.assert_frame_equal(one.books[name], two.books[name], check_exact=True)
    pd.testing.assert_frame_equal(one.health, two.health, check_exact=True)


# --- generator -----------------------------------------------------------------------


def test_same_config_gives_the_same_panel():
    one, two = make_stress_panel(REGIMES["thin_late"]), make_stress_panel(REGIMES["thin_late"])
    pd.testing.assert_frame_equal(one.panel.returns, two.panel.returns, check_exact=True)
    pd.testing.assert_frame_equal(one.panel.industry_asof, two.panel.industry_asof)
    for name in one.panel.characteristics:
        pd.testing.assert_frame_equal(
            one.panel.characteristics[name], two.panel.characteristics[name], check_exact=True
        )
    other = make_stress_panel(replace(REGIMES["thin_late"], seed=1))
    assert not one.panel.returns.equals(other.panel.returns)


def test_panels_are_causal_builds():
    panel = make_stress_panel(REGIMES["thin_late"]).panel
    assert panel.signal_mask == "tradable"
    assert panel.industry_universe[-2:] == ("THIN", LATE)
    late = panel.industry_asof.columns[panel.industry_asof.iloc[-1] == LATE]
    assert len(late) == 6
    assert panel.industry_asof[late].iloc[:40].isna().all().all()
    assert panel.returns[late].iloc[:40].isna().all().all()
    assert panel.returns[late].iloc[40:].notna().all().all()


@pytest.mark.parametrize("name", ["shift", "shock"])
def test_stress_changes_no_value_before_its_month(name):
    calm, stressed = make_stress_panel(SMALL).panel, make_stress_panel(REGIMES[name]).panel
    pd.testing.assert_frame_equal(
        calm.returns.iloc[:60], stressed.returns.iloc[:60], check_exact=True
    )
    assert not calm.returns.iloc[60].equals(stressed.returns.iloc[60])
    for key in calm.characteristics:
        pd.testing.assert_frame_equal(
            calm.characteristics[key], stressed.characteristics[key], check_exact=True
        )


def test_regime_shift_has_the_stated_size():
    config = replace(SHIFT, n_assets=600, n_months=400, shift_month=200, n_industries=6)
    stress = make_stress_panel(config)
    returns = stress.panel.returns
    before, after = returns.iloc[:200], returns.iloc[200:]
    assert after.std().mean() / before.std().mean() == pytest.approx(2.5, rel=0.05)
    # Demeaning by the cross-section removes the market; what is left of two industries'
    # means moves together only through the shared industry term.
    groups = pd.Series(stress.groups, index=returns.columns)
    means = returns.T.groupby(groups).mean().T
    assert abs(means.iloc[:200].corr().to_numpy()[0, 1:]).max() < 0.5
    truth = stress.true_covariance(250, returns.columns) / stress.true_covariance(
        100, returns.columns
    )
    assert truth[0, 0] == pytest.approx(2.5**2)
    assert stress.true_covariance(250, returns.columns[:2])[0, 1] == pytest.approx(
        2.5**2 * (0.02**2 * stress.betas[0] * stress.betas[1] + 0.85 * 0.04**2)
    )


def test_invalid_configs_are_rejected():
    with pytest.raises(ValueError, match="inside the sample"):
        StressConfig(shift_month=500)
    with pytest.raises(ValueError, match="go together"):
        StressConfig(late_industry_size=5)
    with pytest.raises(ValueError, match="industry_correlation"):
        StressConfig(industry_correlation=1.0)


# --- variance decomposition ----------------------------------------------------------


def test_variance_decomposition_by_hand():
    # Two assets, one factor. B = [1, 2]', F = 0.04, D = [0.01, 0.02], w = [0.5, 0.5].
    # x = B'w = 1.5; factor = 1.5**2 * 0.04 = 0.09;
    # specific = 0.25 * 0.01 + 0.25 * 0.02 = 0.0075; total = 0.0975.
    model = FactorRiskModel(np.array([[1.0], [2.0]]), np.array([[0.04]]), np.array([0.01, 0.02]))
    parts = variance_decomposition(model, np.array([0.5, 0.5]))
    assert parts["factor"] == pytest.approx(0.09, abs=1e-15)
    assert parts["specific"] == pytest.approx(0.0075, abs=1e-15)
    assert parts["total"] == pytest.approx(0.0975, abs=1e-15)
    # A long-short book with no factor exposure has specific variance only.
    hedged = variance_decomposition(model, np.array([2.0, -1.0]))
    assert hedged["factor"] == pytest.approx(0.0, abs=1e-15)
    assert hedged["total"] == pytest.approx(4 * 0.01 + 0.02, abs=1e-15)


def test_variance_decomposition_rejects_missing_values():
    model = FactorRiskModel(np.array([[1.0], [2.0]]), np.array([[0.04]]), np.array([0.01, 0.02]))
    with pytest.raises(ValueError, match="weights contains NaN"):
        variance_decomposition(model, np.array([0.5, np.nan]))
    with pytest.raises(ValueError, match="shape"):
        variance_decomposition(model, np.array([1.0]))


@pytest.mark.parametrize("name", list(REGIMES))
def test_total_variance_is_factor_plus_specific(runs, name):
    for book in runs[name].books.values():
        assert len(book) > 20
        assert np.isfinite(book[["total_var", "factor_var", "specific_var"]].to_numpy()).all()
        np.testing.assert_allclose(
            book["total_var"], book["factor_var"] + book["specific_var"], rtol=1e-10, atol=0.0
        )
        assert (book["factor_var"] >= 0).all() and (book["specific_var"] > 0).all()


# --- covariance matrices -------------------------------------------------------------


@pytest.mark.parametrize("covariance", COVARIANCES)
@pytest.mark.parametrize("name", list(REGIMES))
def test_covariances_are_finite_and_positive_semidefinite(runs, name, covariance):
    result = runs[name] if covariance == "shrunk" else run(REGIMES[name], covariance=covariance)
    assert len(result.models) == len(result.books["mvo"])
    for use, model in result.models.values():
        sigma = model.covariance()
        assert sigma.shape == (use.sum(), use.sum())
        assert np.isfinite(sigma).all()
        np.testing.assert_allclose(sigma, sigma.T, rtol=1e-12, atol=1e-18)
        assert np.linalg.eigvalsh(sigma)[0] > 0
        assert np.isfinite(model.factor_cov).all()
        assert np.linalg.eigvalsh(model.factor_cov)[0] > 0
        assert (model.idio_var > 0).all()
    assert np.isfinite(result.health.to_numpy()).all()
    assert (result.health["asset_min_eigenvalue"] > 0).all()


def test_sample_covariance_uses_rows_before_the_decision_only(runs):
    result = run(REGIMES["thin_late"], covariance="sample", risk_window=24)
    history = result.history
    for bar, (use, model) in result.models.items():
        rows = factor_window(history, bar, use, 24)
        np.testing.assert_array_equal(model.factor_cov, sample_covariance(rows))
        # Row s of the history is realized in s + 1, so rows s >= bar are in the future.
        poisoned = replace(history, factor_returns=history.factor_returns.copy())
        poisoned.factor_returns[bar:] = 1e6
        np.testing.assert_array_equal(factor_window(poisoned, bar, use, 24), rows)
        shrunk = runs["thin_late"].models[bar][1]
        np.testing.assert_array_equal(model.exposures, shrunk.exposures)
        np.testing.assert_array_equal(model.idio_var, shrunk.idio_var)


# --- determinism and timing ----------------------------------------------------------


@pytest.mark.parametrize("name", list(REGIMES))
def test_repeated_runs_are_identical(runs, name):
    assert_same_run(runs[name], run(REGIMES[name]))


@pytest.mark.parametrize("name", list(REGIMES))
def test_realized_return_is_next_month_on_date_t_weights(runs, name):
    result = runs[name]
    panel = result.panel
    for book, table in result.books.items():
        weights = result.weights[book]
        assert weights.index.equals(table.index)
        for t in table.index[:-1]:
            bar = panel.dates.get_loc(t)
            w = weights.loc[t].dropna()
            # Every asset with a weight is tradable at t; none is dropped for a missing
            # return, because none has one.
            assert panel.tradable.loc[t, w.index].all()
            r = panel.returns.iloc[bar + 1][w.index]
            assert r.notna().all()
            assert table.loc[t, "realized"] == pytest.approx(float(w @ r), abs=1e-15)
        assert np.isnan(table["realized"].iloc[-1])
        assert table["realized"].iloc[:-1].notna().all()
        assert table["gap_positions"].sum() == 0


@pytest.mark.parametrize("name", list(REGIMES))
def test_mvo_book_matches_the_backtest_engine(runs, name):
    # The engine trades the targets of t at the close of t and earns r[t+1] on them.
    # With no costs its return at t+1 is the realized return recorded on row t.
    result = runs[name]
    table = result.books["mvo"]
    engine = result.backtest.returns
    dates = result.panel.dates
    following = dates[dates.get_indexer(table.index[:-1]) + 1]
    np.testing.assert_allclose(
        engine[following].to_numpy(), table["realized"].iloc[:-1].to_numpy(), atol=1e-12
    )
    assert result.backtest.gap_events.empty


def perturbed(panel, bar: int):
    """The panel with every return, characteristic and label after ``bar`` changed.

    Listing is kept: a value that was missing stays missing.
    """
    rng = np.random.default_rng(99)
    later = np.arange(len(panel.dates))[:, None] > bar
    listed = panel.returns.notna().to_numpy()
    change = later & listed

    def redraw(frame: pd.DataFrame, scale: float) -> pd.DataFrame:
        noise = np.clip(scale * rng.standard_normal(frame.shape), -0.9, None)
        return pd.DataFrame(
            np.where(change, noise, frame.to_numpy()), index=frame.index, columns=frame.columns
        )

    asof = panel.industry_asof.mask(change, panel.industry_universe[0])
    return replace(
        panel,
        returns=redraw(panel.returns, 0.3),
        characteristics={k: redraw(v, 1.0) for k, v in panel.characteristics.items()},
        industry_asof=asof,
    )


@pytest.mark.parametrize("covariance", COVARIANCES)
@pytest.mark.parametrize("name", list(REGIMES))
def test_changing_later_months_changes_no_earlier_decision(runs, name, covariance):
    full = runs[name] if covariance == "shrunk" else run(REGIMES[name], covariance=covariance)
    panel = full.panel
    # 39: the month before the late industry lists. 59: the month before the shift or
    # the shock. 70: inside the stress.
    for bar in (39, 59, 70):
        t = panel.dates[bar]
        changed = run(REGIMES[name], panel=perturbed(panel, bar), covariance=covariance)
        cut = run(REGIMES[name], panel=truncate(panel, bar + 1), covariance=covariance)
        for other in (changed, cut):
            difference = first_difference(other, full, t)
            assert difference["dates"] > 10
            assert difference["weights"] == 0.0
            assert difference["variance"] == 0.0
            pd.testing.assert_frame_equal(
                other.health.loc[:t], full.health.loc[:t], check_exact=True
            )
            for b, (use, model) in other.models.items():
                if b <= bar:
                    np.testing.assert_array_equal(use, full.models[b][0])
                    np.testing.assert_array_equal(
                        model.covariance(), full.models[b][1].covariance()
                    )
        # The realized return of row t is the first thing allowed to change.
        before = full.books["mvo"].index < t
        np.testing.assert_array_equal(
            changed.books["mvo"]["realized"][before], full.books["mvo"]["realized"][before]
        )
        assert changed.books["mvo"].loc[t, "realized"] != full.books["mvo"].loc[t, "realized"]


@pytest.mark.parametrize("name", ["shift", "shock"])
def test_decisions_before_the_stress_equal_the_calm_run(runs, name):
    last_calm = runs["calm"].panel.dates[59]
    difference = first_difference(runs[name], runs["calm"], last_calm)
    assert difference == {"dates": difference["dates"], "weights": 0.0, "variance": 0.0}
    assert difference["dates"] > 10
    after = runs["calm"].panel.dates[60]
    assert first_difference(runs[name], runs["calm"], after)["variance"] > 0.0


def test_first_difference_sees_a_change(runs):
    full = runs["calm"]
    t = full.panel.dates[50]
    moved = replace(full, weights={k: v + 1e-12 for k, v in full.weights.items()})
    assert first_difference(moved, full, t)["weights"] > 0.0
    books = {k: v.assign(total_var=v["total_var"] * (1 + 1e-9)) for k, v in full.books.items()}
    assert first_difference(replace(full, books=books), full, t)["variance"] > 0.0


def test_first_difference_checks_every_book(runs):
    full = runs["calm"]
    t = full.panel.dates[50]
    assert len(full.books) > 1
    for name in full.books:
        weights = {**full.weights, name: full.weights[name] + 1e-12}
        assert first_difference(replace(full, weights=weights), full, t)["weights"] > 0.0
        book = full.books[name]
        books = {**full.books, name: book.assign(factor_var=book["factor_var"] * (1 + 1e-9))}
        assert first_difference(replace(full, books=books), full, t)["variance"] > 0.0


@pytest.mark.parametrize("column", ["total_var", "factor_var", "specific_var"])
def test_first_difference_counts_a_missing_variance_as_a_difference(runs, column):
    full = runs["calm"]
    t = full.panel.dates[50]
    for name, book in full.books.items():
        row = book.index[3]
        for bad in (np.nan, np.inf):
            broken = book.copy()
            broken.loc[row, column] = bad
            for one, two in (
                (replace(full, books={**full.books, name: broken}), full),
                (full, replace(full, books={**full.books, name: broken})),
            ):
                assert first_difference(one, two, t)["variance"] == np.inf
        both = replace(full, books={**full.books, name: broken})
        assert first_difference(both, both, t)["variance"] == np.inf


def test_first_difference_counts_misaligned_book_rows_as_a_difference(runs):
    full = runs["calm"]
    t = full.panel.dates[50]
    for name, book in full.books.items():
        dropped = book.drop(book.index[3])
        doubled = pd.concat([book.iloc[:4], book.iloc[3:]])
        for broken in (dropped, doubled):
            other = replace(full, books={**full.books, name: broken})
            assert first_difference(other, full, t)["variance"] == np.inf
            assert first_difference(full, other, t)["variance"] == np.inf
            assert first_difference(other, other, t)["variance"] == np.inf


def test_industry_tilt_uses_the_labels_of_its_own_date(runs):
    panel = runs["calm"].panel
    labels = panel.industry_asof
    label, other = "I00", "I01"
    assets = panel.assets
    bar = 50
    # Relabel every later month: the members of the two industries swap.
    later = labels.copy()
    swapped = later.iloc[bar + 1 :].replace({label: other, other: label})
    later.iloc[bar + 1 :] = swapped
    assert not later.iloc[-1].equals(labels.iloc[-1])
    changed = replace(panel, industry_asof=later)
    inside = (labels.iloc[bar][assets] == label).to_numpy()
    by_hand = np.where(inside, 1.0 / inside.sum(), -1.0 / (~inside).sum())
    for source in (panel, changed):
        np.testing.assert_array_equal(industry_tilt(source, label)(bar, assets), by_hand)
    after = industry_tilt(changed, label)(bar + 1, assets)
    assert not np.array_equal(after, industry_tilt(panel, label)(bar + 1, assets))


@pytest.mark.parametrize("name", list(REGIMES))
def test_each_row_uses_the_model_of_its_own_date(runs, name):
    result = runs[name]
    history, dates = result.history, result.panel.dates
    stale = 0
    for bar, (use, model) in sorted(result.models.items()):
        own = history.model_at(bar, use, MvoPortfolio.risk_window, MvoPortfolio.vol_window)
        np.testing.assert_array_equal(model.factor_cov, own.factor_cov)
        np.testing.assert_array_equal(model.exposures, own.exposures)
        np.testing.assert_array_equal(model.idio_var, own.idio_var)
        assets = result.panel.assets[use]
        for book, weights in result.weights.items():
            w = weights.loc[dates[bar], assets].to_numpy(dtype=float)
            row = result.books[book].loc[dates[bar]]
            assert row["total_var"] == pytest.approx(w @ own.covariance() @ w, rel=1e-12)
            before = history.model_at(
                bar - 1, use, MvoPortfolio.risk_window, MvoPortfolio.vol_window
            )
            if before is not None and before.exposures.shape == own.exposures.shape:
                previous = w @ before.covariance() @ w
                stale += abs(previous - row["total_var"]) > 1e-9 * row["total_var"]
    # The model one month earlier gives a different variance, so the check can fail.
    assert stale > len(result.models)


# --- explicit gap rule and missing returns -------------------------------------------


def test_run_stress_needs_an_explicit_gap_rule_and_a_causal_panel():
    stress = make_stress_panel(SMALL)
    with pytest.raises(ExecutionPolicyError, match="gap_execution"):
        run_stress(stress.panel, stress.factors, gap_execution=None)
    with pytest.raises(TypeError):
        run_stress(stress.panel, stress.factors)
    legacy = make_panel(SyntheticConfig(n_assets=40, n_months=60)).panel
    assert legacy.signal_mask == "investable"
    with pytest.raises(ValueError, match="causal panel"):
        run_stress(legacy, list(legacy.characteristics)[:1], gap_execution=GAP_EXECUTION)
    with pytest.raises(ValueError, match="covariance"):
        run_stress(stress.panel, stress.factors, gap_execution=GAP_EXECUTION, covariance="x")


def test_missing_return_is_counted_or_raises_never_dropped():
    weights = pd.Series({"a": 0.5, "b": 0.5, "c": 0.0})
    returns = pd.Series({"a": 0.10, "b": np.nan, "c": np.nan})
    with pytest.raises(ExecutionPolicyError, match="1 positions"):
        realized_return(weights, returns, None)
    assert realized_return(weights, returns, "liquidate_at_last_close") == (pytest.approx(0.05), 1)
    assert realized_return(weights, returns, "assumed_return", -1.0) == (pytest.approx(-0.45), 1)
    # A zero weight on a missing return is not a position.
    assert realized_return(weights.drop("b"), returns, None) == (pytest.approx(0.05), 0)
    with pytest.raises(ValueError, match="NaN"):
        realized_return(pd.Series({"a": np.nan}), returns, GAP_EXECUTION)


def test_position_into_a_delisting_is_counted():
    stress = make_stress_panel(SMALL)
    returns = stress.panel.returns.copy()
    gone = returns.columns[:20]
    returns.loc[returns.index[61:], gone] = np.nan
    result = run(SMALL, panel=replace(stress.panel, returns=returns))
    t = returns.index[60]
    held = result.weights["equal_weight"].loc[t, gone]
    assert (held > 0).all()
    assert result.books["equal_weight"].loc[t, "gap_positions"] == 20
    kept = result.weights["equal_weight"].loc[t].drop(gone).dropna()
    assert result.books["equal_weight"].loc[t, "realized"] == pytest.approx(
        float(kept @ returns.iloc[61][kept.index])
    )
    assert result.gap_positions >= 20


# --- summary statistics --------------------------------------------------------------


def test_calibration_and_drawdown_by_hand():
    book = pd.DataFrame(
        {"total_var": [0.01, 0.01, 0.01, 0.04], "realized": [0.1, -0.1, 0.1, np.nan]}
    )
    stats = calibration(book)
    realized = np.sqrt(12 * np.var([0.1, -0.1, 0.1], ddof=1))
    assert stats["n"] == 3
    assert stats["ex_ante_vol"] == pytest.approx(np.sqrt(12 * 0.01))
    assert stats["realized_vol"] == pytest.approx(realized)
    assert stats["ratio"] == pytest.approx(realized / np.sqrt(0.12))
    assert np.isnan(calibration(book.iloc[:1])["ratio"])
    # 1 -> 1.1 -> 0.55 -> 0.66: the trough is half the peak.
    assert max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(-0.2)
    assert max_drawdown(pd.Series([0.1, 0.1])) == 0.0


def test_time_to_adapt_counts_stressed_months_seen():
    dates = pd.date_range("2000-01-31", periods=10, freq="ME")
    ratio = pd.Series([1.0, 1.0, 1.0, 0.9, 0.3, 0.5, 0.8, 0.9, 0.9, np.nan], index=dates)
    # Shift at month 4: the decision at bar 3 has seen none, bar 6 has seen three.
    assert time_to_adapt(ratio, dates, 4) == 3.0
    assert np.isnan(time_to_adapt(ratio.where(ratio < 0.8), dates, 4))


# --- the four scenarios with their default configs -----------------------------------


def test_scenario_a_regime_shift(tables):
    table, summary = tables["calibration"].sort_index(), tables["shift_summary"].sort_index()
    for book in ("mvo", "equal_weight"):
        calm, shift = table.loc[("calm", book)], table.loc[("shift", book)]
        pd.testing.assert_series_equal(
            calm.loc["before the shift"], shift.loc["before the shift"], check_names=False
        )
        # Risk is understated right after the shift and less so later.
        first, last = shift.loc["months 1-12 after"], shift.loc["months 37+ after"]
        assert first["ratio"] > 1.5 > calm.loc["months 1-12 after", "ratio"]
        assert last["ratio"] < first["ratio"]
        assert last["ex_ante_vol"] > 1.4 * first["ex_ante_vol"]
        assert first["realized_vol"] > 2.0 * calm.loc["months 1-12 after", "realized_vol"]
        row = summary.loc[("shift", book)]
        assert row["max_drawdown"] < summary.loc[("calm", book), "max_drawdown"] < 0
        assert row["forecast_to_truth_at_shift"] < 0.6
        assert 1 < row["months_to_adapt"] <= row["months_after_shift"]
    assert table["n"].groupby(level=["panel", "book"]).sum().eq(131).all()
    assert summary.loc["calm", "months_to_adapt"].isna().all()


def test_scenario_b_window_and_shrinkage(tables):
    table = tables["windows"]
    assert len(table) == 8 and np.isfinite(table.to_numpy()).all()
    assert (table["min_eigenvalue"] > 0).all()
    assert (table["max_level"] == 0).all()
    for setting in ("default", "risk_sensitive"):
        rows = table.loc[setting]
        reference, worst = rows.loc[("standard", "shrunk")], rows.loc[("short", "sample")]
        assert reference["distance_to_reference"] == 0.0
        for window in ("standard", "short"):
            shrunk, sample = rows.loc[(window, "shrunk")], rows.loc[(window, "sample")]
            assert sample["condition_number_median"] > shrunk["condition_number_median"]
            assert sample["min_eigenvalue"] < shrunk["min_eigenvalue"]
        assert worst["condition_number_max"] > 4 * reference["condition_number_max"]
        assert worst["distance_to_reference"] == rows["distance_to_reference"].max()
    sensitive = table.loc["risk_sensitive"]
    assert sensitive.loc[("short", "sample"), "turnover"] == sensitive["turnover"].max()
    assert sensitive.loc[("short", "sample"), "calibration_ratio"] > 1.0


def test_scenario_c_thin_and_late_industries(tables):
    facts, prefix = tables["thin_late_facts"]["value"], tables["thin_late_prefix"]
    entry = THIN_LATE.late_entry_month
    assert facts["late industry: first month listed (bar)"] == entry
    assert facts["late industry: first decision offered to the optimizer (bar)"] > entry
    assert facts["late industry: decisions listed but not offered"] > 0
    assert 0 < facts["late industry: largest absolute weight once offered"] <= 0.02 + 1e-9
    assert facts["thin industry: decisions offered"] == facts["decision dates"]
    assert facts["thin industry: largest absolute weight"] <= 0.02 + 1e-9
    assert facts["factors in the model: most"] == facts["factors in the model: fewest"] + 1
    assert facts["non-finite ex-ante variances"] == 0
    assert facts["smallest eigenvalue of the asset covariance"] > 0
    assert facts["smallest eigenvalue of the factor covariance"] > 0
    assert facts["largest solve degradation level"] == 0
    assert facts["positions with no return in the next month"] == 0
    assert len(prefix) == 3 and (prefix["dates"] > 40).all()
    assert (prefix[["weights", "variance"]] == 0.0).all().all()
    assert prefix["bar"].is_monotonic_increasing and prefix["bar"].iloc[0] < entry


def test_late_industry_factor_enters_only_with_its_members(runs):
    result = runs["thin_late"]
    panel = result.panel
    late = panel.assets[panel.industry_asof.iloc[-1] == LATE]
    position = panel.assets.get_indexer(late)
    sizes = []
    for bar, (use, model) in sorted(result.models.items()):
        offered = bool(use[position].any())
        if bar < 40:
            assert not offered
        sizes.append((offered, model.n_factors))
    with_late = {n for offered, n in sizes if offered}
    without = {n for offered, n in sizes if not offered}
    assert len(with_late) == 1 and len(without) == 1
    assert with_late.pop() == without.pop() + 1


def test_scenario_d_factor_shock(tables):
    table, prefix = tables["shock"], tables["shock_prefix"]
    assert prefix == {"dates": 72.0, "weights": 0.0, "variance": 0.0}
    np.testing.assert_allclose(table["factor_share_before"] + table["specific_share_before"], 1.0)
    np.testing.assert_allclose(
        table["return_factor_part"] + table["return_specific_part"],
        table["shock_month_return"],
        atol=1e-12,
    )
    tilt = table.loc["industry_tilt"]
    assert tilt["factor_share_before"] > 0.8 > table.loc["mvo", "factor_share_before"]
    # Long the shocked industry: the loss is about the size of the shock, it is a factor
    # loss, and it is several forecast standard deviations.
    assert tilt["shock_month_return"] == pytest.approx(SHOCK.shock_return, abs=0.05)
    assert tilt["return_factor_part"] == pytest.approx(tilt["shock_month_return"], abs=1e-9)
    assert tilt["return_in_ex_ante_vols"] < -4.0
    # The forecast rises only after the shock month is in the window.
    assert tilt["ex_ante_vol_after"] > 1.1 * tilt["ex_ante_vol_before"]
    assert abs(table.loc["mvo", "return_in_ex_ante_vols"]) < 3.0


def test_shock_attribution_adds_up_and_needs_the_next_month(runs):
    result = runs["shock"]
    stress = make_stress_panel(REGIMES["shock"])
    tilted = run(REGIMES["shock"], probes={"industry_tilt": industry_tilt(stress.panel, "I00")})
    for book, bar in (("mvo", 59), ("industry_tilt", 59), ("mvo", 45)):
        source = tilted if book == "industry_tilt" else result
        parts = shock_attribution(source, book, bar)
        realized = source.books[book].loc[source.panel.dates[bar], "realized"]
        assert parts["factor"] + parts["specific"] == pytest.approx(realized, abs=1e-12)
    with pytest.raises(ValueError, match="next month"):
        shock_attribution(result, "mvo", len(result.panel.dates) - 1)


@pytest.mark.parametrize(
    ("value", "spec", "text"),
    [
        (0.0, ".2%", "0.00%"),
        (-0.0, ".2%", "0.00%"),
        (1.7e-17, ".2%", "0.00%"),
        (-1.7e-17, ".2%", "0.00%"),
        (-0.00004, ".2%", "0.00%"),
        (-0.00006, ".2%", "-0.01%"),
        (-0.2625, ".2%", "-26.25%"),
        (0.2625, ".2%", "26.25%"),
        (-0.004, ".2f", "0.00"),
        (-5.04, ".2f", "-5.04"),
        (-0.4, ".0f", "0"),
        (-3, ".0f", "-3"),
        (-0.0, "g", "0"),
        (0.0, "g", "0"),
        (-2.5e-19, "g", "-2.5e-19"),
        (-0.0, ".2e", "0.00e+00"),
        (-1.26e-06, ".2e", "-1.26e-06"),
        (np.float64(-0.0), ".1%", "0.0%"),
    ],
)
def test_rounded_zero_is_shown_without_a_sign(value, spec, text):
    assert _cell(value, spec) == text


def test_table_text_does_not_depend_on_the_sign_of_a_rounded_zero():
    def table(zero: float) -> str:
        frame = pd.DataFrame(
            {"part": [zero, -0.2625, np.nan], "count": [3, -2, 0]},
            index=pd.Index(["a", "b", "c"], name="book"),
        )
        return _markdown(frame, {"part": ".2%", "count": ".0f"})

    expected = (
        "| book | part | count |\n| --- | --- | --- |\n"
        "| a | 0.00% | 3 |\n| b | -26.25% | -2 |\n| c | n/a | 0 |"
    )
    for zero in (0.0, -0.0, 1.7e-17, -1.7e-17, -2.5e-19):
        assert table(zero) == expected


def test_report_has_no_negative_zero(tables):
    text = render_report(tables)
    for cell in text.replace("\n", "|").split("|"):
        stripped = cell.strip().rstrip("%")
        if stripped.startswith("-") and stripped[1:].replace(".", "").isdigit():
            assert float(stripped) != 0.0, cell


def test_report_file_is_what_the_script_writes(tables):
    report = Path(__file__).resolve().parents[1] / "RISK_STRESS.md"
    assert report.read_text() == render_report(tables)
