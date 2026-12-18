"""The panel: monthly returns and characteristics on one date-by-asset grid.

Timing convention used by the whole pipeline:

- Row ``t`` of ``returns`` is the simple total return earned over month ``t``.
  If an asset delists in month ``t``, that row already includes the delisting return.
- Row ``t`` of a characteristic is what was publicly known at the end of month ``t``.

So a characteristic at ``t`` may be used to form a portfolio that earns the returns of
``t+1`` onward, and never the return of ``t`` itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd


class PanelError(ValueError):
    """The inputs do not form a valid panel."""


class ExecutionPolicyError(ValueError):
    """The panel needs an execution rule that the caller has not chosen."""


#: Risk-model bucket for an asset with no industry label on file at a date.
UNCLASSIFIED = "unclassified"
#: Rules for a position that meets a month with no return. ``liquidate_at_last_close``
#: closes it at the last month-end price, a 0% return over the missing month.
#: ``assumed_return`` applies a return supplied by the caller. Neither is an observed
#: market return.
GAP_EXECUTION = ("liquidate_at_last_close", "assumed_return")
#: Masks a panel can form its decision-time cross-sections on.
SIGNAL_MASKS = ("investable", "tradable")


@dataclass(frozen=True)
class Panel:
    """Monthly returns and point-in-time characteristics.

    ``returns`` is a dates-by-assets frame. A missing value means the asset is not listed
    in that month. Each asset must be listed for one unbroken spell: a gap inside the
    spell would be ambiguous between a delisting and missing data, so it is rejected.
    """

    returns: pd.DataFrame
    characteristics: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    #: Industry label per asset, if known. Used by the risk model only.
    industry: pd.Series | None = None
    #: True where an asset belongs to the research universe at the end of the month, for
    #: example after a size filter. ``None`` means every listed asset. An asset outside
    #: the universe keeps its returns, so a position held when it drops out still earns
    #: them until it is sold, but it is not investable and gets no forward return.
    universe: pd.DataFrame | None = None
    #: Industry label per date and asset, as known at the end of each month. Opt-in: when
    #: set, the risk model reads this and ignores ``industry``. A missing value means no
    #: label was on file by then. ``industry`` holds one label for the whole history, so
    #: a label taken from the end of the sample describes earlier months with later
    #: information; this frame does not.
    industry_asof: pd.DataFrame | None = None
    #: Every label ``industry_asof`` may take, declared up front. The risk model has one
    #: column per declared label at every date, so a label that first appears late does
    #: not add a column to earlier months. Required with ``industry_asof``.
    industry_universe: tuple[str, ...] | None = None
    #: Assets whose listed spell ends at a gap in the source rows and not at their last
    #: row. What happened to a position over the gap is not in the data; see
    #: ``factorpipe.backtest.market_from_panel``.
    interrupted: tuple = ()
    #: Which mask scores, risk exposures and weights at ``t`` are formed on.
    #: ``"investable"`` (default) is the published behaviour and reads row ``t+1``.
    #: ``"tradable"`` reads rows up to ``t`` only: whether an asset has a return at
    #: ``t+1`` then decides nothing at ``t``, and ``t+1`` returns are used only as labels
    #: and to account for the period after the decision.
    signal_mask: str = "investable"

    def __post_init__(self) -> None:
        if self.signal_mask not in SIGNAL_MASKS:
            raise PanelError(f"signal_mask must be one of {SIGNAL_MASKS}")
        if self.industry_asof is not None:
            if self.industry_universe is None:
                raise PanelError("industry_asof needs industry_universe declared with it")
            if not self.industry_asof.index.equals(
                self.returns.index
            ) or not self.industry_asof.columns.equals(self.returns.columns):
                raise PanelError("industry_asof is not on the same grid as returns")
            labels = pd.unique(self.industry_asof.to_numpy(dtype=object).ravel())
            unknown = sorted(str(x) for x in labels if pd.notna(x) and x not in self.declared)
            if unknown:
                raise PanelError(f"industry labels outside industry_universe: {unknown[:5]}")
        if not set(self.interrupted) <= set(self.returns.columns):
            raise PanelError("interrupted names assets that are not in the panel")
        if self.industry is not None and not self.returns.columns.isin(self.industry.index).all():
            raise PanelError("industry must have a label for every asset")
        _check_grid(self.returns)
        values = self.returns.to_numpy(dtype=float)
        if np.isinf(values).any():
            raise PanelError("returns contain infinite values")
        if (values[~np.isnan(values)] < -1.0).any():
            raise PanelError("a simple return cannot be below -100%")
        _check_one_spell(self.returns)
        if self.universe is not None and (
            not self.universe.index.equals(self.returns.index)
            or not self.universe.columns.equals(self.returns.columns)
        ):
            raise PanelError("universe is not on the same grid as returns")
        for name, frame in self.characteristics.items():
            if not frame.index.equals(self.returns.index) or not frame.columns.equals(
                self.returns.columns
            ):
                raise PanelError(f"characteristic {name!r} is not on the same grid as returns")
            if np.isinf(frame.to_numpy(dtype=float)).any():
                raise PanelError(f"characteristic {name!r} contains infinite values")

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.returns.index

    @property
    def assets(self) -> pd.Index:
        return self.returns.columns

    @property
    def declared(self) -> tuple[str, ...]:
        """Industry columns of the as-of risk model: the declared labels, then unclassified."""
        labels = tuple(dict.fromkeys(self.industry_universe or ()))
        return labels if UNCLASSIFIED in labels else (*labels, UNCLASSIFIED)

    @property
    def listed(self) -> pd.DataFrame:
        """True where the asset has a return in that month."""
        return self.returns.notna()

    @property
    def tradable(self) -> pd.DataFrame:
        """True where the asset is listed, and in the universe, at the end of the month.

        Row ``t`` reads rows up to ``t`` only. This is what a signal formed at ``t`` can
        know about eligibility. It does not say that a position opened at ``t`` earns a
        return in ``t+1``; ``investable`` does, by reading ``t+1``.
        """
        tradable = self.listed
        if self.universe is not None:
            tradable = tradable & self.universe.astype(bool)
        return tradable

    @property
    def investable(self) -> pd.DataFrame:
        """True where a position can be opened at the end of the month.

        An asset is investable at the end of ``t`` if it is listed in ``t`` and still
        listed in ``t+1``. An asset whose last listed month is ``t`` delisted during
        ``t``, so there is nothing left to buy. The last row is never investable,
        because there is no later month to confirm it.

        Row ``t`` therefore reads row ``t+1``. It marks where a one-month forward return
        exists (a label), which is not the same as what was tradable at ``t``. Scores,
        standardization and the risk regression all select on it. For an asset that
        truly delisted in ``t`` the two agree. For an asset in ``interrupted``, the
        month before the gap is dropped using the gap itself, which was not known then.
        """
        listed = self.listed
        investable = listed & listed.shift(-1, fill_value=False)
        if self.universe is not None:
            investable = investable & self.universe.astype(bool)
        return investable

    @property
    def eligible(self) -> pd.DataFrame:
        """The mask decision-time cross-sections are formed on, chosen by ``signal_mask``."""
        return self.tradable if self.signal_mask == "tradable" else self.investable

    def with_characteristic(self, name: str, values: pd.DataFrame) -> Panel:
        """A new panel with one characteristic added or replaced."""
        return replace(self, characteristics={**self.characteristics, name: values})

    def forward_returns(self, horizon: int = 1) -> pd.DataFrame:
        """Compounded return over months ``t+1 .. t+horizon`` of a position opened at ``t``.

        If the asset delists inside the window, the proceeds (which include the delisting
        return) sit in cash at zero return for the rest of the window. The value is
        missing where the asset is not investable at ``t`` or the window runs past the
        end of the sample; partial windows are never returned.

        An asset marked ``interrupted`` ends at a gap in its source rows, not at a
        delisting, so nothing is known about its value afterwards: a window that runs
        past its last listed month is missing, not filled with zero.

        With ``signal_mask="tradable"`` that holds for every asset. Whether a listing
        ended in a delisting or in a gap is only settled by rows after the window, so a
        label that depended on it could change after the date it is first used. A
        window with a missing month is missing, and a label formed at ``t`` reads rows
        ``t+1 .. t+horizon`` and nothing later.
        """
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        growth = (1.0 + self.returns).where(self.listed, 1.0)
        if self.signal_mask == "tradable":
            growth = 1.0 + self.returns
        elif self.interrupted:
            growth[list(self.interrupted)] = 1.0 + self.returns[list(self.interrupted)]
        total = pd.DataFrame(1.0, index=self.dates, columns=self.assets)
        for step in range(1, horizon + 1):
            total = total * growth.shift(-step)
        return (total - 1.0).where(self.investable)


def _check_grid(frame: pd.DataFrame) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise PanelError("the row index must be a DatetimeIndex")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise PanelError("dates must be strictly increasing")
    if not frame.columns.is_unique:
        raise PanelError("asset identifiers must be unique")


def _check_one_spell(returns: pd.DataFrame) -> None:
    listed = returns.notna().to_numpy()
    n_dates = listed.shape[0]
    count = listed.sum(axis=0)
    first = listed.argmax(axis=0)
    last = n_dates - 1 - listed[::-1].argmax(axis=0)
    broken = (count > 0) & (last - first + 1 != count)
    if broken.any():
        names = list(returns.columns[broken][:5])
        raise PanelError(f"assets with a gap inside their listed spell: {names}")
