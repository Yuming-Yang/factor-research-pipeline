import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from factorpipe.windows import cscv_rows, hurdle_from_sharpes, window_sharpes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import window_audit  # noqa: E402


def test_unequal_starts_reverse_the_ranking():
    table = window_sharpes(window_audit.UNEQUAL_START, periods_per_year=1)
    assert table["own_periods"].to_dict() == {"A": 6, "B": 4}
    assert table["common_periods"].tolist() == [4, 4]
    # A, six months: mean 2/3, sum of squared deviations 76/3, variance 76/15.
    assert table.loc["A", "own_sharpe"] == pytest.approx((2 / 3) / math.sqrt(76 / 15))
    # Months 3 to 6: A has mean 2 and B mean 1, both with variance 4/3.
    assert table.loc["A", "common_sharpe"] == pytest.approx(2 / math.sqrt(4 / 3))
    assert table.loc["B", "common_sharpe"] == pytest.approx(1 / math.sqrt(4 / 3))
    assert table.loc["B", "own_sharpe"] == table.loc["B", "common_sharpe"]
    assert table["own_sharpe"].idxmax() == "B"
    assert table["common_sharpe"].idxmax() == "A"


def test_equal_starts_give_one_ranking():
    table = window_sharpes(window_audit.EQUAL_START, periods_per_year=1)
    assert (table["own_periods"] == table["common_periods"]).all()
    assert (table["own_sharpe"] == table["common_sharpe"]).all()
    assert table["own_sharpe"].idxmax() == "A"


def test_hurdle_is_zero_for_one_trial_and_scales_with_dispersion():
    assert hurdle_from_sharpes([0.3]) == 0.0
    narrow, wide = hurdle_from_sharpes([0.1, 0.2, 0.3]), hurdle_from_sharpes([0.2, 0.4, 0.6])
    assert wide == pytest.approx(2 * narrow)


def test_cscv_drops_the_oldest_rows_that_do_not_fill_a_block():
    assert cscv_rows(617) == (608, 9)
    assert cscv_rows(640) == (640, 0)


def test_published_common_window_sharpes_give_a_lower_hurdle():
    published = json.loads((ROOT / "results" / "in_sample.json").read_text())
    common = hurdle_from_sharpes(
        window_audit.published_common_sharpes(ROOT / "results/in_sample.json")
    )
    assert published["hurdle_annual"] == pytest.approx(0.3782, abs=5e-5)
    assert common == pytest.approx(0.3712, abs=5e-5)
    assert [row["months"] for row in published["methods"].values()] == [617] * 6


def test_frozen_ledger_reproduces_the_published_hurdle():
    present = subprocess.run(
        ["git", "cat-file", "-e", f"{window_audit.FROZEN_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
    )
    if present.returncode != 0:
        pytest.skip("commit 4d680c6 is not in this checkout (shallow clone)")
    ledger = window_audit.frozen_ledger_sharpes()
    published = json.loads((ROOT / "results" / "in_sample.json").read_text())
    assert sorted(n for n, _ in ledger) == [617, 641, 641, 641, 663, 665]
    assert hurdle_from_sharpes([s for _, s in ledger]) == pytest.approx(
        published["hurdle_annual"], abs=1e-12
    )
