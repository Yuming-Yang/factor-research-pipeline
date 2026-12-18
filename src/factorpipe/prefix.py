"""Prefix invariance: does a build that ends later change what an earlier build said?

A panel built from raw rows through month ``T`` and a panel built from rows through a
later month should agree on everything dated before ``T``. Two steps of the CRSP build
read the whole table and can break that:

- the industry label is the last SIC code on file (``crsp_panel``), so a later change of
  code relabels the security's whole history;
- a security with a gap keeps its longest listed spell (``_longest_spell``), so a longer
  spell after the gap removes the spell before it.

This module builds both panels from a small synthetic CRSP table and reports, layer by
layer, the first date at which they differ: listed mask, investable mask, industry label,
risk exposures, target weights. ``build(..., mode="causal")`` runs the same comparison on
the opt-in build of ``crsp_panel``, which uses an as-of industry label and a first-spell
rule that depend on past rows only. The default build is unchanged.

Everything here is synthetic. No return is filled in for a gap and no delisting return is
assumed: a rule only decides which of the given rows are kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from factorpipe.combine import combine
from factorpipe.ledger import TrialLedger
from factorpipe.panel import UNCLASSIFIED, Panel
from factorpipe.portfolio import backtest_strategy
from factorpipe.risk import build_risk_history
from factorpipe.wrds_data import (
    INDUSTRY_UNIVERSE,
    _longest_spell,
    asof_industry,
    crsp_panel,
    first_spell,
    month_end,
)

__all__ = [
    "asof_industry",
    "build",
    "first_divergence",
    "first_spell",
    "spell_tradeoff",
    "synthetic_crsp",
]

SCENARIOS = ("stable", "sic_change", "post_gap_spell", "new_asset", "missing_sic")
LAYERS = ("listed", "investable", "industry", "exposures", "weights")
STYLES = ("size", "reversal")

#: Months in the short build and in the long one.
TRUNCATED_MONTHS = 36
EXTENDED_MONTHS = 54
N_STABLE = 40
#: The security whose SIC code changes, or whose listing has a gap.
SPECIAL = 9001
_SIC_CODES = (3571, 6021, 7372)  # manufacturing, finance, services
#: A division none of the stable securities is in.
_NEW_DIVISION_SIC = 100  # agriculture
#: The pipeline's 2% position cap binds on every one of 41 securities, which would hide
#: the risk model behind the cap. The diagnostic loosens it; the default is untouched.
MAX_POSITION = 0.25
_TOLERANCE = 1e-12


def synthetic_crsp(scenario: str, seed: int = 0) -> pd.DataFrame:
    """A CRSP-shaped monthly table of ``EXTENDED_MONTHS`` months.

    Forty securities are listed throughout with a fixed SIC code; their rows are the same
    in every scenario. ``sic_change`` adds one security that moves from manufacturing to
    finance in the month after the short build ends. ``post_gap_spell`` adds one that is
    listed for months 6 to 17, has no rows for months 18 to 37, and is listed again for
    months 38 to 53, a longer spell than the first. ``new_asset`` adds one that is first
    listed four months after the short build ends, in a division no other security is in.
    ``missing_sic`` adds one with no SIC code until the month after the short build ends,
    when it is coded as finance.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=EXTENDED_MONTHS, freq="ME")
    n = N_STABLE + 1
    # Returns reverse from month to month, so the reversal score has a positive trailing
    # IC and the optimizer takes positions; with pure noise it often holds nothing.
    shocks = rng.normal(0.0, 0.06, size=(EXTENDED_MONTHS, n))
    returns = shocks.copy()
    for t in range(1, EXTENDED_MONTHS):
        returns[t] -= 0.4 * returns[t - 1]
    returns += 0.01
    cap = np.exp(rng.normal(6.0, 1.0, size=n)) * np.cumprod(1.0 + returns, axis=0)
    permnos = [*range(1, N_STABLE + 1), SPECIAL]
    frames = []
    for j, permno in enumerate(permnos):
        sic = np.full(EXTENDED_MONTHS, _SIC_CODES[j % len(_SIC_CODES)])
        months = np.arange(EXTENDED_MONTHS)
        if permno == SPECIAL:
            if scenario == "stable":
                continue
            sic[:] = _SIC_CODES[0]
            if scenario == "sic_change":
                sic[TRUNCATED_MONTHS:] = _SIC_CODES[1]
            elif scenario == "post_gap_spell":
                months = np.r_[6:18, 38:54]
            elif scenario == "new_asset":
                sic[:] = _NEW_DIVISION_SIC
                months = np.arange(TRUNCATED_MONTHS + 4, EXTENDED_MONTHS)
            else:
                sic = np.where(months < TRUNCATED_MONTHS, np.nan, _SIC_CODES[1])
        frames.append(
            pd.DataFrame(
                {
                    "permno": permno,
                    "mthcaldt": dates[months],
                    "mthret": returns[months, j],
                    "mthcap": cap[months, j],
                    "primaryexch": "N",
                    "siccd": sic[months],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class Build:
    panel: Panel
    #: Shape (dates, assets, factors), with the factor names in ``exposure_names``.
    exposures: np.ndarray
    exposure_names: list[str]
    #: Target weights by decision date, assets in columns.
    weights: pd.DataFrame


def build(
    crsp: pd.DataFrame,
    ledger_path: str | Path,
    mode: str = "legacy",
    gap_execution: str | None = None,
) -> Build:
    """Panel, structural risk exposures and mean-variance target weights from CRSP rows.

    The panel comes from ``crsp_panel`` as it is, so the industry label and the spell
    rule are the pipeline's own, in either ``mode``. Size and reversal are the two
    characteristics, since they need nothing but the CRSP table.
    """
    crsp_frames = crsp_panel(crsp, mode)
    returns = crsp_frames.returns
    characteristics = {
        "size": -np.log(crsp_frames.market_cap.where(crsp_frames.market_cap > 0)),
        "reversal": -returns,
    }
    panel = Panel(
        returns,
        characteristics,
        crsp_frames.industry,
        industry_asof=crsp_frames.industry_asof,
        industry_universe=None if mode == "legacy" else INDUSTRY_UNIVERSE,
        interrupted=crsp_frames.interrupted,
        signal_mask="investable" if mode == "legacy" else "tradable",
    )
    history = build_risk_history(panel, STYLES)
    ledger = TrialLedger(Path(ledger_path))
    combination = combine(panel, "equal", ledger=ledger)
    run = backtest_strategy(
        panel, combination, ledger=ledger, gap_execution=gap_execution, max_position=MAX_POSITION
    )
    weights = pd.DataFrame(run.targets).T.reindex(columns=panel.assets)
    return Build(panel, history.exposures, history.names, weights)


def first_divergence(truncated: Build, extended: Build) -> pd.DataFrame:
    """First date, per layer, at which the short build and the long one disagree.

    Only dates in the short build are compared. Its last month is left out of every layer
    but ``listed``: no position can be opened in the last month of any panel, so that
    month differs between the two builds by construction. A security or risk factor that
    is in one build and not in the other counts as a difference at every date where the
    build that has it shows a value. ``max_abs_difference`` is taken over cells that have a
    value in both builds.
    """
    dates = truncated.panel.dates
    decisions = dates[:-1]
    assets = truncated.panel.assets.union(extended.panel.assets)
    names = sorted(set(truncated.exposure_names) | set(extended.exposure_names))

    def exposures(b: Build) -> pd.DataFrame:
        columns = pd.MultiIndex.from_product([b.panel.assets, b.exposure_names])
        frame = pd.DataFrame(
            b.exposures.reshape(len(b.panel.dates), -1), index=b.panel.dates, columns=columns
        )
        wanted = pd.MultiIndex.from_product([assets, names])
        return frame.reindex(index=decisions, columns=wanted)

    def industry(b: Build) -> pd.DataFrame:
        listed = b.panel.listed.reindex(index=dates, columns=assets, fill_value=False)
        if b.panel.industry_asof is not None:
            labels = b.panel.industry_asof.reindex(index=dates, columns=assets)
            codes = labels.astype(object).where(labels.notna(), UNCLASSIFIED).map(_code)
            return codes.where(listed)
        labels = b.panel.industry.reindex(assets)
        return listed.replace({True: 1.0, False: np.nan}).mul(
            labels.map(_code, na_action="ignore"), axis=1
        )

    layers = {
        "listed": lambda b: b.panel.listed.reindex(index=dates, columns=assets, fill_value=False),
        "investable": lambda b: b.panel.investable.reindex(
            index=decisions, columns=assets, fill_value=False
        ),
        "industry": industry,
        "exposures": exposures,
        "weights": lambda b: b.weights.reindex(index=decisions, columns=assets),
    }
    rows = []
    for layer in LAYERS:
        short = layers[layer](truncated).astype(float)
        long = layers[layer](extended).astype(float)
        both_missing = short.isna() & long.isna()
        gap = (short - long).abs()
        differs = ~both_missing & (gap.isna() | (gap > _TOLERANCE))
        by_date = differs.any(axis=1)
        first = by_date.idxmax() if by_date.any() else pd.NaT
        rows.append(
            {
                "layer": layer,
                "first_date": first,
                "cells": int(differs.to_numpy().sum()),
                "max_abs_difference": float(gap.max().max()) if differs.any().any() else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("layer")


def _code(label: str) -> float:
    """A number per industry label, so labels compare like the other layers."""
    names = sorted({*INDUSTRY_UNIVERSE, UNCLASSIFIED})
    return float(names.index(label))


def spell_tradeoff(crsp: pd.DataFrame, cutoff: pd.Timestamp, permno: int) -> pd.DataFrame:
    """Months of one security kept by each spell rule, in the short build and the long.

    ``kept_to_cutoff_*`` counts months up to ``cutoff``; a rule is prefix invariant for
    this security when the two are equal. ``kept_total_extended`` is what the rule keeps
    of the whole table, which is the price of invariance: the first-spell rule never
    uses rows after a gap.
    """
    table = crsp.assign(date=month_end(crsp["mthcaldt"]))
    rows = []
    for rule, keep in (("longest_spell", _longest_spell), ("first_spell", first_spell)):
        kept = {}
        for name, part in (("truncated", table[table["date"] <= cutoff]), ("extended", table)):
            present = part.pivot(index="date", columns="permno", values="mthret").notna()
            present = present.sort_index().asfreq("ME", fill_value=False)
            kept[name] = keep(present)[permno]
        rows.append(
            {
                "rule": rule,
                "kept_to_cutoff_truncated": int(kept["truncated"].sum()),
                "kept_to_cutoff_extended": int(kept["extended"][:cutoff].sum()),
                "kept_total_extended": int(kept["extended"].sum()),
                "rows_total": int((table["permno"] == permno).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("rule")
