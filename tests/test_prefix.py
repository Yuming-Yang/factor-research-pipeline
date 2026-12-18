import pandas as pd
import pytest

from factorpipe.prefix import (
    SCENARIOS,
    SPECIAL,
    TRUNCATED_MONTHS,
    asof_industry,
    build,
    first_divergence,
    first_spell,
    spell_tradeoff,
    synthetic_crsp,
)
from factorpipe.wrds_data import _longest_spell, crsp_panel, month_end

FIRST = pd.Timestamp("2000-01-31")
CUTOFF = pd.Timestamp("2002-12-31")
#: First decision date with 24 months of factor returns behind it.
FIRST_WEIGHTS = pd.Timestamp("2002-01-31")


def truncated(crsp: pd.DataFrame) -> pd.DataFrame:
    return crsp[month_end(crsp["mthcaldt"]) <= CUTOFF]


@pytest.fixture(scope="module")
def reports(tmp_path_factory) -> dict[str, pd.DataFrame]:
    folder = tmp_path_factory.mktemp("ledgers")
    out = {}
    for scenario in SCENARIOS:
        crsp = synthetic_crsp(scenario)
        short = build(truncated(crsp), folder / f"{scenario}-short.jsonl")
        long = build(crsp, folder / f"{scenario}-long.jsonl")
        assert len(short.panel.dates) == TRUNCATED_MONTHS
        assert short.weights.index[0] == FIRST_WEIGHTS
        assert short.weights.abs().sum(axis=1).min() > 1.0  # the book is not empty
        out[scenario] = first_divergence(short, long)
    return out


def test_stable_securities_give_the_same_history_in_both_builds(reports):
    report = reports["stable"]
    assert report["cells"].tolist() == [0, 0, 0, 0, 0]
    assert report["first_date"].isna().all()


def test_a_later_sic_change_relabels_history_from_the_first_month(reports):
    report = reports["sic_change"]
    assert report.loc[["listed", "investable"], "cells"].tolist() == [0, 0]
    assert report.loc["industry", "first_date"] == FIRST
    assert report.loc["industry", "cells"] == TRUNCATED_MONTHS
    # One security, two industry columns, every decision date of the short build.
    assert report.loc["exposures", "first_date"] == FIRST
    assert report.loc["exposures", "cells"] == 2 * (TRUNCATED_MONTHS - 1)
    assert report.loc["weights", "first_date"] == FIRST_WEIGHTS
    assert report.loc["weights", "max_abs_difference"] > 1e-6


def test_a_longer_spell_after_a_gap_removes_the_earlier_one(reports):
    report = reports["post_gap_spell"]
    spell_start = pd.Timestamp("2000-07-31")
    assert report.loc["listed", "first_date"] == spell_start
    assert report.loc["listed", "cells"] == 12
    # The last month of a spell is not investable, so one month fewer.
    assert report.loc["investable", "first_date"] == spell_start
    assert report.loc["investable", "cells"] == 11
    assert report.loc["exposures", "first_date"] == spell_start
    assert report.loc["weights", "first_date"] == FIRST_WEIGHTS
    assert report.loc["weights", "max_abs_difference"] > 1e-6


def test_the_pipeline_label_is_the_last_code_and_the_as_of_label_is_not():
    crsp = synthetic_crsp("sic_change")
    assert crsp_panel(truncated(crsp)).industry[SPECIAL] == "manufacturing"
    assert crsp_panel(crsp).industry[SPECIAL] == "finance"

    short, long = asof_industry(truncated(crsp)), asof_industry(crsp)
    pd.testing.assert_frame_equal(short, long.loc[:CUTOFF])
    assert (long.loc[:CUTOFF, SPECIAL] == "manufacturing").all()
    assert (long.loc[CUTOFF:, SPECIAL].iloc[1:] == "finance").all()


def test_as_of_label_is_missing_before_the_first_row():
    labels = asof_industry(synthetic_crsp("post_gap_spell"))[SPECIAL]
    assert labels.iloc[:6].isna().all()
    assert labels.iloc[6:].notna().all()  # carried through the gap, nothing else is filled


def test_first_spell_keeps_the_first_run_only():
    present = pd.DataFrame(
        {"a": [False, True, True, False, True, True, True], "b": [True] * 7, "c": [False] * 7}
    )
    kept = first_spell(present)
    assert kept["a"].tolist() == [False, True, True, False, False, False, False]
    assert kept["b"].all() and not kept["c"].any()
    assert _longest_spell(present)["a"].tolist() == [False] * 4 + [True] * 3


def test_spell_rules_trade_invariance_against_months_kept():
    table = spell_tradeoff(synthetic_crsp("post_gap_spell"), CUTOFF, SPECIAL)
    columns = ["kept_to_cutoff_truncated", "kept_to_cutoff_extended", "kept_total_extended"]
    assert table.loc["longest_spell", columns].tolist() == [12, 0, 16]
    assert table.loc["first_spell", columns].tolist() == [12, 12, 12]
    assert table["rows_total"].tolist() == [28, 28]


def test_scenarios_share_the_stable_rows():
    stable = synthetic_crsp("stable")
    for scenario in ("sic_change", "post_gap_spell"):
        other = synthetic_crsp(scenario)
        pd.testing.assert_frame_equal(
            other[other["permno"] != SPECIAL].reset_index(drop=True), stable
        )
    with pytest.raises(ValueError):
        synthetic_crsp("unknown")
