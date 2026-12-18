"""Which months a statistic is computed over, when strategies start on different dates.

A strategy's active returns start at its first fill, so methods with different warm-up
lengths have windows of different length. These helpers put the two readings side by
side: each strategy on its own window, and all of them on the months they share.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factorpipe.sharpe import expected_max_sharpe, sharpe_ratio


def window_sharpes(runs: pd.DataFrame, periods_per_year: int = 12) -> pd.DataFrame:
    """Sharpe ratio of each column on its own months and on the months all columns have.

    ``runs`` is periods by strategies, missing where a strategy has not started.
    """
    common = runs.dropna()
    rows = {
        name: {
            "own_periods": int(runs[name].notna().sum()),
            "own_sharpe": sharpe_ratio(runs[name], periods_per_year),
            "common_periods": len(common),
            "common_sharpe": sharpe_ratio(common[name], periods_per_year),
        }
        for name in runs.columns
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def hurdle_from_sharpes(sharpes, periods_per_year: int = 12) -> float:
    """Annualized expected maximum Sharpe ratio of skill-free trials with this dispersion.

    ``sharpes`` are per-period ratios, one per trial. This is the hurdle of
    ``deflated_sharpe_from_ledger``: the sample variance of the trial ratios, fed to
    ``expected_max_sharpe``. It does not compute a deflated Sharpe ratio, which also
    needs the return series of the strategy being judged.
    """
    values = np.asarray(sharpes, dtype=float)
    variance = float(np.var(values, ddof=1)) if values.size > 1 else 0.0
    return expected_max_sharpe(values.size, variance) * float(np.sqrt(periods_per_year))


def cscv_rows(n_periods: int, n_blocks: int = 16) -> tuple[int, int]:
    """Rows that ``probability_of_backtest_overfitting`` uses, and oldest rows it drops."""
    used = n_periods // n_blocks * n_blocks
    return used, n_periods - used
