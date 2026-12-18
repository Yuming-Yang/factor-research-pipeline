"""Print the trading-cost comparison on a synthetic panel.

    uv run python scripts/cost_study.py

Post-hoc deduction on fixed zero-cost holdings against cost-aware optimization, over a
grid of fees in basis points per dollar traded. Conventions are in ``factorpipe.costs``
and COST_STUDY.md. The panel is generated from a fixed seed; no file is read and the
trial ledger is written to a temporary folder. The mean-variance settings are the
defaults of ``MvoPortfolio`` and were not chosen from these results.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from factorpipe.combine import combine
from factorpipe.costs import FEE_GRID_BPS, CostStudy, cost_study
from factorpipe.ledger import TrialLedger
from factorpipe.panel import Panel
from factorpipe.synthetic import SyntheticConfig, make_panel

CONFIG = SyntheticConfig(n_assets=200, n_months=180, n_noise=0, n_industries=4, seed=2026)
FACTORS = ["planted_strong", "planted_weak"]
GAP_EXECUTION = "liquidate_at_last_close"

PERCENT = {
    "gross_return_per_year": "gross %/yr",
    "net_return_per_year": "net %/yr",
    "cost_drag_per_year": "cost drag %/yr",
    "mean_one_way_turnover_per_month": "one-way turnover %/mo, mean",
    "median_one_way_turnover_per_month": "one-way turnover %/mo, median",
    "mean_traded_notional_per_month": "traded notional (two-way) %/mo, mean",
}


def synthetic_tradable_panel(config: SyntheticConfig = CONFIG) -> Panel:
    """The synthetic panel with as-of industry labels and decisions formed on tradable."""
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


def run(fees_bps: tuple[float, ...] = FEE_GRID_BPS) -> CostStudy:
    panel = synthetic_tradable_panel()
    with tempfile.TemporaryDirectory() as folder:
        ledger = TrialLedger(Path(folder) / "trials.jsonl")
        combination = combine(panel, "equal", factors=FACTORS, ledger=ledger)
        return cost_study(
            panel, combination, ledger=ledger, gap_execution=GAP_EXECUTION, fees_bps=fees_bps
        )


def summary(study: CostStudy) -> pd.DataFrame:
    table = study.table
    out = pd.DataFrame(index=table.index)
    out["fee bps per unit one-way turnover"] = table["fee_bps_per_unit_one_way_turnover"]
    for column, label in PERCENT.items():
        out[label] = 100 * table[column]
    out["net Sharpe (annualized)"] = table["net_sharpe_annualized"]
    out["95% CI low"] = table["net_sharpe_ci_low"]
    out["95% CI high"] = table["net_sharpe_ci_high"]
    out["gross exposure, mean"] = table["mean_gross_exposure"]
    out["gap weight closed, sum"] = table["gap_weight_closed"]
    return out.rename_axis(index=["approach", "fee bps per dollar traded"])


def main() -> None:
    pd.set_option("display.width", 250, "display.max_columns", 30)
    study = run()
    months = study.net_returns.index
    print(
        f"Synthetic panel, seed {CONFIG.seed}: {CONFIG.n_assets} assets, {CONFIG.n_months} "
        f"months. Returns from {months[0].date()} to {months[-1].date()} ({len(months)} months)."
    )
    print("Fee: basis points per dollar traded = half the bps per unit of one-way turnover.")
    print("One-way turnover = 0.5 * sum(|w_target - w_pretrade|); traded notional is twice it.\n")
    print("1. Post-hoc deduction (posthoc) and cost-aware optimization (cost_aware)\n")
    print(summary(study).round(2).to_string(), "\n")
    print("2. Net Sharpe (annualized), cost_aware minus posthoc, paired 95% interval\n")
    print(study.difference.round(3).to_string(), "\n")
    print("3. Break-even fee: where the value first reaches zero, interpolated on the grid\n")
    print(study.break_even.round(2).to_string())
    fixed = study.table.loc[("posthoc", 0.0)]
    exact = fixed["gross_return_per_year"] / (12 * fixed["mean_traded_notional_per_month"])
    print(
        "\nposthoc net return is linear in the fee, gross - 12 * fee * mean traded notional, "
        f"and is zero at {1e4 * exact:.1f} bps per dollar traded ({2e4 * exact:.1f} bps per unit "
        "one-way turnover). This is the formula, not a grid result."
    )


if __name__ == "__main__":
    main()
