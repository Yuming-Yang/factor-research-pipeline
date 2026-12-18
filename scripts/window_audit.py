"""Print the prefix-invariance diagnostic and the sample-window checks.

    uv run python scripts/window_audit.py

Synthetic inputs, plus two published files for the hurdle: ``results/in_sample.json`` and
the trial ledger as committed in 4d680c6, read with ``git show``. No security-level data
is read and no backtest on real data is run.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from factorpipe.prefix import (
    SCENARIOS,
    SPECIAL,
    TRUNCATED_MONTHS,
    asof_industry,
    build,
    first_divergence,
    spell_tradeoff,
    synthetic_crsp,
)
from factorpipe.windows import cscv_rows, hurdle_from_sharpes, window_sharpes
from factorpipe.wrds_data import month_end

FROZEN_COMMIT = "4d680c6"

#: Monthly returns in percent. A starts two months before B.
UNEQUAL_START = pd.DataFrame(
    {"A": [-2.0, -2.0, 3.0, 1.0, 3.0, 1.0], "B": [None, None, 2.0, 0.0, 2.0, 0.0]}
)
EQUAL_START = UNEQUAL_START.iloc[2:]


def frozen_ledger_sharpes(commit: str = FROZEN_COMMIT) -> list[tuple[int, float]]:
    """(months, per-month Sharpe) of each backtest in the ledger as of ``commit``."""
    text = subprocess.run(
        ["git", "show", f"{commit}:results/trials.jsonl"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    results = {line["result_for"]: line["metrics"] for line in lines if "result_for" in line}
    return [
        (results[line["id"]]["n_obs"], results[line["id"]]["sharpe"])
        for line in lines
        if line.get("method", "").startswith("portfolio") and line["id"] in results
    ]


def published_common_sharpes(path: str | Path = "results/in_sample.json") -> list[float]:
    """Per-month Sharpe of each method on the common months, from the published table."""
    methods = json.loads(Path(path).read_text())["methods"]
    return [row["sharpe"] / math.sqrt(12) for row in methods.values()]


def main() -> None:
    pd.set_option("display.width", 120, "display.max_columns", 10)
    cutoff = (
        month_end(synthetic_crsp("stable")["mthcaldt"]).drop_duplicates().iloc[TRUNCATED_MONTHS - 1]
    )
    print(f"1. First divergence, builds through {cutoff.date()} and through the last month\n")
    with tempfile.TemporaryDirectory() as folder:
        for scenario in SCENARIOS:
            crsp = synthetic_crsp(scenario)
            short = crsp[month_end(crsp["mthcaldt"]) <= cutoff]
            report = first_divergence(
                build(short, Path(folder) / f"{scenario}-short.jsonl"),
                build(crsp, Path(folder) / f"{scenario}-long.jsonl"),
            )
            print(f"{scenario}\n{report}\n")

    crsp = synthetic_crsp("sic_change")
    short = crsp[month_end(crsp["mthcaldt"]) <= cutoff]
    same = asof_industry(short).equals(asof_industry(crsp).loc[:cutoff])
    after = asof_industry(crsp)[SPECIAL].loc[cutoff:].iloc[:2].tolist()
    print(f"2. As-of industry label equal in both builds through the cutoff: {same}")
    print(f"   label of the security at the cutoff and one month later: {after}\n")

    print("3. Months of the security with a gap kept by each spell rule\n")
    print(spell_tradeoff(synthetic_crsp("post_gap_spell"), cutoff, SPECIAL), "\n")

    print("4. Sharpe ratio (not annualized) on own and common months\n")
    print("unequal start\n", window_sharpes(UNEQUAL_START, periods_per_year=1).round(4), "\n")
    print("equal start\n", window_sharpes(EQUAL_START, periods_per_year=1).round(4), "\n")

    ledger = frozen_ledger_sharpes()
    used, dropped = cscv_rows(617)
    print(f"5. Annual hurdle from the published numbers (ledger as of {FROZEN_COMMIT})\n")
    own = hurdle_from_sharpes([sharpe for _, sharpe in ledger])
    common = hurdle_from_sharpes(published_common_sharpes())
    print(f"   months per ledger backtest               {[n for n, _ in ledger]}")
    print(f"   from ledger Sharpe ratios, own windows   {own:.4f}")
    print(f"   from published Sharpe ratios, 617 months {common:.4f}")
    print(f"\n6. CSCV on 617 months, 16 blocks: {used} rows used, {dropped} oldest dropped")


if __name__ == "__main__":
    main()
