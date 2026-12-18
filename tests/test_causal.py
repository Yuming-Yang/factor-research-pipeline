"""The opt-in causal build: as-of industry labels and first-spell listings, end to end."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factorpipe.backtest import market_from_panel
from factorpipe.combine import combine
from factorpipe.ledger import TrialLedger
from factorpipe.panel import UNCLASSIFIED, ExecutionPolicyError, Panel, PanelError
from factorpipe.portfolio import backtest_strategy
from factorpipe.prefix import (
    LAYERS,
    MAX_POSITION,
    SCENARIOS,
    SPECIAL,
    STYLES,
    build,
    first_divergence,
    synthetic_crsp,
)
from factorpipe.risk import build_risk_history
from factorpipe.synthetic import SyntheticConfig, make_panel
from factorpipe.wrds_data import (
    INDUSTRY_UNIVERSE,
    RawData,
    build_panel,
    crsp_panel,
    month_end,
    restrict_to_universe,
)

CUTOFF = pd.Timestamp("2002-12-31")
FIRST_WEIGHTS = pd.Timestamp("2002-01-31")
LIQUIDATE = "liquidate_at_last_close"


def truncated(crsp: pd.DataFrame) -> pd.DataFrame:
    return crsp[month_end(crsp["mthcaldt"]) <= CUTOFF]


@pytest.fixture(scope="module")
def builds(tmp_path_factory) -> dict:
    folder = tmp_path_factory.mktemp("ledgers")
    out = {}
    for scenario in SCENARIOS:
        crsp = synthetic_crsp(scenario)
        out[scenario] = (
            build(truncated(crsp), folder / f"{scenario}-short.jsonl", "causal", LIQUIDATE),
            build(crsp, folder / f"{scenario}-long.jsonl", "causal", LIQUIDATE),
        )
    return out


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_causal_build_agrees_on_every_shared_date(builds, scenario):
    short, long = builds[scenario]
    assert short.weights.index[0] == FIRST_WEIGHTS
    assert short.weights.abs().sum(axis=1).min() > 1.0  # the book is not empty
    report = first_divergence(short, long)
    assert report.index.tolist() == list(LAYERS)
    assert report["cells"].tolist() == [0, 0, 0, 0, 0]
    assert short.exposure_names == long.exposure_names
    assert short.exposure_names == [*INDUSTRY_UNIVERSE, UNCLASSIFIED, "beta", *STYLES]


def test_legacy_build_diverges_where_the_causal_build_does_not(tmp_path):
    for scenario in ("new_asset", "missing_sic"):
        crsp = synthetic_crsp(scenario)
        short = build(truncated(crsp), tmp_path / f"{scenario}-short.jsonl")
        long = build(crsp, tmp_path / f"{scenario}-long.jsonl")
        report = first_divergence(short, long)
        # new_asset adds an industry column to every earlier date; missing_sic relabels.
        assert short.exposure_names != long.exposure_names
        assert report.loc["exposures", "cells"] > 0
        assert report.loc["weights", "max_abs_difference"] > 1e-6


def exposure(b, name: str) -> pd.Series:
    column = b.exposure_names.index(name)
    asset = b.panel.assets.get_loc(SPECIAL)
    return pd.Series(b.exposures[:, asset, column], index=b.panel.dates)


def test_the_label_of_each_date_reaches_the_risk_exposures(builds):
    _, long = builds["sic_change"]
    assert (exposure(long, "manufacturing")[:CUTOFF] == 1.0).all()
    assert (exposure(long, "finance")[:CUTOFF] == 0.0).all()
    after = long.panel.dates[(long.panel.dates > CUTOFF)][:-1]
    assert (exposure(long, "finance")[after] == 1.0).all()
    assert (exposure(long, "manufacturing")[after] == 0.0).all()
    assert long.panel.industry is None


def test_a_security_without_a_code_is_unclassified_until_it_has_one(builds):
    short, long = builds["missing_sic"]
    assert long.panel.industry_asof.loc[:CUTOFF, SPECIAL].isna().all()
    assert (exposure(long, UNCLASSIFIED)[:CUTOFF] == 1.0).all()
    after = long.panel.dates[(long.panel.dates > CUTOFF)][:-1]
    assert (exposure(long, "finance")[after] == 1.0).all()
    # The column has existed since the first month, so the security can be held.
    assert short.weights[SPECIAL].abs().max() > 0.01


def test_a_new_industry_is_not_held_before_its_factor_has_history(builds):
    _, long = builds["new_asset"]
    listed = long.panel.listed[SPECIAL]
    assert listed.idxmax() == pd.Timestamp("2003-05-31")
    assert (exposure(long, "agriculture")[listed].iloc[:-1] == 1.0).all()
    assert (long.weights[SPECIAL].fillna(0.0) == 0.0).all()
    assert long.weights.index[-1] == long.panel.dates[-1]  # the others are still scored


def test_first_spell_reports_what_it_drops_and_fills_nothing():
    crsp = synthetic_crsp("post_gap_spell")
    frames = crsp_panel(crsp, "causal")
    assert frames.interrupted == (SPECIAL,)
    assert frames.months_dropped == 16
    lost = frames.lost_coverage.loc[SPECIAL]
    assert lost["spell_start"] == pd.Timestamp("2000-07-31")
    assert lost["spell_end"] == pd.Timestamp("2001-06-30")
    assert lost["next_row"] == pd.Timestamp("2003-03-31")
    assert lost[["gap_months", "rows_total", "rows_kept", "rows_lost"]].tolist() == [20, 28, 12, 16]
    returns = frames.returns[SPECIAL]
    assert returns.notna().sum() == 12
    assert returns[pd.Timestamp("2001-07-31") :].isna().all()  # no zero, no later spell

    # Cut inside the gap, the same rows are kept and nothing marks the security.
    short = crsp_panel(truncated(crsp), "causal")
    assert short.interrupted == () and short.lost_coverage.empty
    pd.testing.assert_series_equal(short.returns[SPECIAL], returns[:CUTOFF])


def test_first_spell_holds_when_the_gap_ends_before_the_cutoff():
    crsp = synthetic_crsp("post_gap_spell")
    stable = crsp[crsp["permno"] != SPECIAL]
    dates = pd.DatetimeIndex(sorted(stable["mthcaldt"].unique()))
    rows = stable[stable["permno"] == 1].assign(permno=SPECIAL)
    rows = rows[rows["mthcaldt"].isin(dates[np.r_[6:18, 24:54]])]
    table = pd.concat([stable, rows], ignore_index=True)
    for mode, same in (("legacy", False), ("causal", True)):
        short = crsp_panel(truncated(table), mode).returns[SPECIAL].notna()
        long = crsp_panel(table, mode).returns[SPECIAL].notna()[:CUTOFF]
        assert short.equals(long) is same


def test_interrupted_listing_needs_an_execution_rule(tmp_path):
    crsp = synthetic_crsp("post_gap_spell")
    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(ExecutionPolicyError, match="gap_execution"):
        build(crsp, ledger, "causal")
    lines = ledger.read_text().splitlines() if ledger.exists() else []
    assert not any('"portfolio:' in line for line in lines)  # nothing recorded for the run

    frames = crsp_panel(crsp, "causal")
    panel = Panel(frames.returns, interrupted=frames.interrupted)
    with pytest.raises(ExecutionPolicyError):
        market_from_panel(panel)
    with pytest.raises(ValueError, match="unknown gap_execution"):
        market_from_panel(panel, gap_execution="carry")
    market = market_from_panel(panel, gap_execution=LIQUIDATE)
    assert market.last_bar[SPECIAL] == pd.Timestamp("2001-06-30")
    assert (market.delisting_return == 0.0).all()


def test_legacy_build_is_unchanged_and_never_asks_for_a_rule(tmp_path):
    crsp = synthetic_crsp("post_gap_spell")
    frames = crsp_panel(crsp)
    assert frames.industry_asof is None and frames.lost_coverage is None
    assert frames.interrupted == ()
    assert frames.returns[SPECIAL].notna().sum() == 16  # the longest spell
    assert len(build(crsp, tmp_path / "ledger.jsonl").weights) > 0


def test_panel_rejects_undeclared_labels():
    dates = pd.date_range("2000-01-31", periods=3, freq="ME")
    returns = pd.DataFrame(0.01, index=dates, columns=["a", "b"])
    labels = pd.DataFrame("x", index=dates, columns=["a", "b"])
    with pytest.raises(PanelError, match="industry_universe"):
        Panel(returns, industry_asof=labels)
    with pytest.raises(PanelError, match="outside"):
        Panel(returns, industry_asof=labels, industry_universe=("y",))
    with pytest.raises(PanelError, match="grid"):
        Panel(returns, industry_asof=labels.iloc[:2], industry_universe=("x",))
    with pytest.raises(PanelError, match="interrupted"):
        Panel(returns, interrupted=("c",))
    panel = Panel(returns, industry_asof=labels, industry_universe=("x",))
    assert panel.declared == ("x", UNCLASSIFIED)
    assert panel.with_characteristic("f", returns).industry_asof is labels


def test_tradable_reads_no_later_row_and_investable_reads_one():
    crsp = synthetic_crsp("post_gap_spell")
    short = crsp_panel(truncated(crsp), "causal")
    long = crsp_panel(crsp, "causal")
    short_panel, long_panel = Panel(short.returns), Panel(long.returns)
    shared = long_panel.tradable.loc[:CUTOFF, short_panel.assets]
    pd.testing.assert_frame_equal(short_panel.tradable, shared)
    differs = short_panel.investable != long_panel.investable.loc[:CUTOFF, short_panel.assets]
    assert differs.any(axis=1)[differs.any(axis=1)].index.tolist() == [CUTOFF]
    # The month before the gap: listed and tradable, yet dropped by the next month's gap.
    spell_end = pd.Timestamp("2001-06-30")
    assert long_panel.tradable.loc[spell_end, SPECIAL]
    assert not long_panel.investable.loc[spell_end, SPECIAL]


def test_restrict_to_universe_is_refused_for_an_as_of_panel():
    frames = crsp_panel(synthetic_crsp("stable"), "causal")
    panel = Panel(
        frames.returns,
        universe=frames.returns.notna(),
        industry_asof=frames.industry_asof,
        industry_universe=INDUSTRY_UNIVERSE,
    )
    with pytest.raises(PanelError, match="whole sample"):
        restrict_to_universe(panel)


def test_build_panel_passes_the_mode_through():
    crsp = synthetic_crsp("post_gap_spell")
    compustat = pd.DataFrame(
        columns=[
            "gvkey", "datadate", "at", "lt", "seq", "ceq", "pstk", "pstkl", "pstkrv", "txditc",
            "ib", "revt", "cogs", "act", "lct", "che", "dlc", "txp", "dp", "csho", "ajex",
        ]
    )  # fmt: skip
    links = pd.DataFrame(columns=["gvkey", "permno", "linkdt", "linkenddt"])
    raw = RawData(crsp, compustat, links)
    causal = build_panel(raw, size_percentile=None, mode="causal")
    assert causal.industry is None and causal.interrupted == (SPECIAL,)
    assert causal.industry_universe == INDUSTRY_UNIVERSE
    assert causal.returns[SPECIAL].notna().sum() == 12
    legacy = build_panel(raw, size_percentile=None)
    assert legacy.industry_asof is None and legacy.interrupted == ()
    assert legacy.returns[SPECIAL].notna().sum() == 16


# --- the existing synthetic pipeline -----------------------------------------------------

FACTORS = ["planted_strong", "planted_weak"]


@pytest.fixture(scope="module")
def synthetic() -> Panel:
    config = SyntheticConfig(n_assets=120, n_months=84, n_noise=0, n_industries=4, seed=2026)
    return make_panel(config).panel


def as_of(panel: Panel) -> Panel:
    labels = pd.DataFrame(
        np.tile(panel.industry.to_numpy(), (len(panel.dates), 1)),
        index=panel.dates,
        columns=panel.assets,
    )
    universe = tuple(sorted(panel.industry.unique()))
    return replace(panel, industry=None, industry_asof=labels, industry_universe=universe)


def cut(panel: Panel, months: int) -> Panel:
    return replace(
        panel,
        returns=panel.returns.iloc[:months],
        characteristics={k: v.iloc[:months] for k, v in panel.characteristics.items()},
        industry_asof=panel.industry_asof.iloc[:months],
    )


def targets(panel: Panel, path) -> pd.DataFrame:
    ledger = TrialLedger(path)
    combination = combine(panel, "equal", factors=FACTORS, ledger=ledger)
    run = backtest_strategy(panel, combination, ledger=ledger, max_position=MAX_POSITION)
    return pd.DataFrame(run.targets).T.reindex(columns=panel.assets)


def test_constant_as_of_labels_reproduce_the_static_risk_model(synthetic):
    static = build_risk_history(synthetic, FACTORS)
    dated = build_risk_history(as_of(synthetic), FACTORS)
    assert dated.names == [*static.names[:4], UNCLASSIFIED, *static.names[4:]]
    keep = [i for i, name in enumerate(dated.names) if name != UNCLASSIFIED]
    np.testing.assert_array_equal(dated.exposures[:, :, keep], static.exposures)
    np.testing.assert_allclose(dated.factor_returns[:, keep], static.factor_returns, atol=1e-12)
    np.testing.assert_allclose(dated.specific_returns, static.specific_returns, atol=1e-12)
    assert np.isnan(dated.factor_returns[:, 4]).all()  # an empty column has no return


def test_synthetic_pipeline_agrees_on_shared_dates(synthetic, tmp_path):
    panel = as_of(synthetic)
    short = targets(cut(panel, 60), tmp_path / "short.jsonl")
    long = targets(panel, tmp_path / "long.jsonl")
    assert len(short) >= 12 and short.abs().sum(axis=1).min() > 0.5
    shared = long.loc[short.index]
    assert short.notna().equals(shared.notna())
    # The optimizer is iterative, so weights are compared to 1e-8 and not bit for bit.
    np.testing.assert_allclose(short.fillna(0.0), shared.fillna(0.0), atol=1e-8)


# --- pruning by a whole-sample universe ----------------------------------------------------


def late_entry(panel: Panel, months: int) -> Panel:
    """Asset 0 joins the universe only after ``months``; every other asset is always in."""
    universe = pd.DataFrame(True, index=panel.dates, columns=panel.assets)
    universe.iloc[:months, 0] = False
    return replace(panel, universe=universe)


def cut_universe(panel: Panel, months: int) -> Panel:
    return replace(
        panel,
        returns=panel.returns.iloc[:months],
        characteristics={k: v.iloc[:months] for k, v in panel.characteristics.items()},
        universe=panel.universe.iloc[:months],
        industry_asof=None if panel.industry_asof is None else panel.industry_asof.iloc[:months],
    )


def test_pruning_by_universe_changes_earlier_betas_in_the_legacy_build(synthetic):
    panel = late_entry(synthetic, 60)
    short = restrict_to_universe(cut_universe(panel, 60))
    long = restrict_to_universe(panel)
    assert len(short.assets) == len(long.assets) - 1  # the late entrant is pruned
    shared = short.assets
    column = build_risk_history(short, FACTORS).names.index("beta")
    pruned = build_risk_history(short, FACTORS).exposures[:59, :, column]
    where = long.assets.get_indexer(shared)
    full = build_risk_history(long, FACTORS).exposures[:59, where, column]
    both = ~np.isnan(pruned) & ~np.isnan(full)
    assert both.sum() > 1000
    assert np.abs(pruned - full)[both].max() > 1e-3  # earlier dates moved

    # Without the pruning the same two samples agree.
    kept_short = build_risk_history(cut_universe(panel, 60), FACTORS).exposures[:59]
    kept_long = build_risk_history(panel, FACTORS).exposures[:59]
    np.testing.assert_array_equal(kept_short, kept_long)


def test_as_of_panel_refuses_the_pruning_and_agrees_without_it(synthetic, tmp_path):
    panel = late_entry(as_of(synthetic), 60)
    with pytest.raises(PanelError, match="whole sample"):
        restrict_to_universe(panel)
    with pytest.raises(PanelError, match="whole sample"):
        restrict_to_universe(cut_universe(panel, 60))
    short_history = build_risk_history(cut_universe(panel, 60), FACTORS)
    long_history = build_risk_history(panel, FACTORS)
    np.testing.assert_array_equal(short_history.exposures[:59], long_history.exposures[:59])
    short = targets(cut_universe(panel, 60), tmp_path / "short.jsonl")
    long = targets(panel, tmp_path / "long.jsonl")
    assert len(short) >= 12
    np.testing.assert_allclose(short.fillna(0.0), long.loc[short.index].fillna(0.0), atol=1e-8)
    assert (short.iloc[:, 0].fillna(0.0) == 0.0).all()  # not in the universe yet


# --- what is not prefix-invariant ----------------------------------------------------------


def test_scores_on_investable_read_the_next_month(synthetic):
    """On the default ``signal_mask`` scores are not prefix-invariant on the last row.

    An asset with no row at ``t+1`` is left out of the cross-section at ``t``, which moves
    the other assets' scores. ``signal_mask="tradable"`` removes this; see
    ``test_causal_decisions.py``.
    """
    from factorpipe.combine import standardize

    panel = as_of(synthetic)
    returns = panel.returns.copy()
    asset = returns.columns[returns.notna().all()][0]
    returns.loc[returns.index[41] :, asset] = np.nan
    ends_early = replace(panel, returns=returns)
    other = [a for a in panel.assets if a != asset]
    position = panel.assets.get_indexer(other)
    before = standardize(panel, FACTORS)[39][:, position]
    after = standardize(ends_early, FACTORS)[39][:, position]
    np.testing.assert_array_equal(before, after)  # two months before: untouched
    moved = standardize(panel, FACTORS)[40][:, position]
    stays = standardize(ends_early, FACTORS)[40][:, position]
    assert np.nanmax(np.abs(moved - stays)) > 1e-6  # the month before: it moves
    assert ends_early.tradable.iloc[40][asset] and not ends_early.investable.iloc[40][asset]
    assert np.isnan(standardize(cut(panel, 60), FACTORS)[59]).all()  # last row: no scores


def test_a_label_window_that_crosses_a_gap_is_missing_not_zero_filled():
    frames = crsp_panel(synthetic_crsp("post_gap_spell"), "causal")
    spell_end = pd.Timestamp("2001-06-30")
    before = frames.returns.index[frames.returns.index.get_loc(spell_end) - 1]
    marked = Panel(frames.returns, interrupted=frames.interrupted)
    assert np.isnan(marked.forward_returns(3).loc[before, SPECIAL])
    assert np.isfinite(marked.forward_returns(1).loc[before, SPECIAL])
    # Not marked, the same end is read as a delisting and the proceeds sit in cash.
    unmarked = Panel(frames.returns)
    assert unmarked.forward_returns(3).loc[before, SPECIAL] == pytest.approx(
        frames.returns.loc[spell_end, SPECIAL]
    )
    stable = [a for a in marked.assets if a != SPECIAL]
    pd.testing.assert_frame_equal(
        marked.forward_returns(3)[stable], unmarked.forward_returns(3)[stable]
    )
