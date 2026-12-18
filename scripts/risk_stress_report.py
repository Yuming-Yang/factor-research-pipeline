"""Stress tests of the risk model and the optimizer on synthetic panels.

    uv run python scripts/risk_stress_report.py           # rewrite RISK_STRESS.md
    uv run python scripts/risk_stress_report.py --print   # print it instead

Runs the four scenarios in ``factorpipe.stress`` with their default configs. Needs no
network and reads no data file. Takes about 40 seconds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from factorpipe.stress import render_report, scenario_tables

REPORT = Path(__file__).resolve().parents[1] / "RISK_STRESS.md"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--print", action="store_true", help="print instead of writing")
    args = parser.parse_args()
    text = render_report(scenario_tables())
    if args.print:
        print(text, end="")
    else:
        REPORT.write_text(text)
        print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
