"""Synthetic stress tests of the structural risk model and the optimizer.

Every panel here is generated from a seed and built the way the causal build builds one:
decisions are formed on ``Panel.tradable``, industry labels are as-of labels with the
label set declared up front, and a backtest needs an explicit ``gap_execution`` rule.
Nothing in this module reads a file or a database.

Timing. A decision at the end of month ``t`` gives weights ``w[t]`` and a risk model
``Sigma[t] = B[t] F[t] B[t]' + diag(D[t])``. ``B[t]`` uses characteristics and returns
through ``t``; ``F[t]`` and ``D[t]`` use factor and specific returns realized in months
up to ``t``. The ex-ante variance ``w[t]' Sigma[t] w[t]`` is compared with the return
``w[t] . r[t+1]`` of the month after the decision. In every table a row dated ``t``
holds the forecast made at ``t`` and the return realized over ``t+1``.

Decomposition. With ``x = B' w``,

    w' Sigma w = x' F x + sum_i w_i**2 * D_i

The first term is factor variance and the second is specific variance.

The generator knows the covariance it draws returns from, so a forecast can also be
compared with the true variance of the same weights (``StressPanel.true_covariance``).
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from robust_mvo.covariance import sample_covariance
from robust_mvo.risk_model import FactorRiskModel

from factorpipe.backtest import BacktestRun, check_gap_rule, market_from_panel, run_backtest
from factorpipe.combine import combine
from factorpipe.ledger import TrialLedger
from factorpipe.panel import ExecutionPolicyError, Panel
from factorpipe.portfolio import MvoPortfolio
from factorpipe.risk import RiskHistory

#: Gap rule used by the scenarios. The stress panels have no delisting, so it is never
#: applied; ``StressRun.gap_positions`` counts the positions it was applied to.
GAP_EXECUTION = "liquidate_at_last_close"
COVARIANCES = ("shrunk", "sample")
MONTHS_PER_YEAR = 12
#: A forecast has adapted when its volatility reaches this share of the true volatility.
ADAPT_THRESHOLD = 0.8
THIN, LATE = "THIN", "LATE"

Probe = Callable[[int, pd.Index], np.ndarray]


@dataclass(frozen=True)
class StressConfig:
    """A synthetic panel with a market, industries, betas and two predictive signals.

    Returns of month ``t`` are

        r[i, t] = market_mean + scale[t] * (beta_i * m[t] + g[ind(i), t] + idio[i, t])
                  + shock[i, t]

    ``scale`` is 1, and ``vol_multiplier`` from ``shift_month`` on. The industry terms
    ``g`` have pairwise correlation 0, and ``industry_correlation`` from ``shift_month``
    on. ``shock`` is ``shock_return`` for the assets of ``shock_industry`` in
    ``shock_month`` and zero elsewhere.
    """

    n_assets: int = 120
    n_months: int = 156
    n_industries: int = 6
    start: str = "2000-01-31"
    seed: int = 0
    market_mean: float = 0.005
    market_vol: float = 0.02
    industry_vol: float = 0.04
    idio_vol: float = 0.06
    beta_dispersion: float = 0.3
    #: Name, information coefficient and persistence of each signal.
    signals: tuple[tuple[str, float, float], ...] = (
        ("signal_a", 0.05, 0.95),
        ("signal_b", 0.03, 0.80),
    )
    #: First month of the stressed regime; ``None`` for a calm panel.
    shift_month: int | None = None
    vol_multiplier: float = 1.0
    industry_correlation: float = 0.0
    #: Extra assets in one small industry, listed for the whole sample.
    thin_industry_size: int = 0
    #: Extra assets in an industry that is empty until they list in ``late_entry_month``.
    late_industry_size: int = 0
    late_entry_month: int | None = None
    #: One month in which every asset of one industry gets the same extra return.
    shock_month: int | None = None
    shock_industry: int = 0
    shock_return: float = 0.0

    def __post_init__(self) -> None:
        if self.n_industries < 1 or self.n_assets < self.n_industries:
            raise ValueError("need at least one industry and one asset per industry")
        if not 0.0 <= self.industry_correlation < 1.0:
            raise ValueError("industry_correlation must be in [0, 1)")
        if self.vol_multiplier <= 0:
            raise ValueError("vol_multiplier must be positive")
        if sum(ic**2 for _, ic, _ in self.signals) >= 1.0:
            raise ValueError("the squared ICs of the signals must sum to less than 1")
        if (self.late_industry_size > 0) != (self.late_entry_month is not None):
            raise ValueError("late_industry_size and late_entry_month go together")
        for month in (self.shift_month, self.late_entry_month, self.shock_month):
            if month is not None and not 0 < month < self.n_months:
                raise ValueError("a scenario month must fall inside the sample")
        if not 0 <= self.shock_industry < self.n_industries:
            raise ValueError("shock_industry is not one of the industries")


@dataclass(frozen=True)
class StressPanel:
    panel: Panel
    config: StressConfig
    #: True market loading per asset.
    betas: np.ndarray = field(repr=False)
    #: Industry index per asset; the thin and late industries come last.
    groups: np.ndarray = field(repr=False)

    @property
    def factors(self) -> list[str]:
        return [name for name, _, _ in self.config.signals]

    def scale(self, bar: int) -> float:
        cfg = self.config
        stressed = cfg.shift_month is not None and bar >= cfg.shift_month
        return cfg.vol_multiplier if stressed else 1.0

    def industry_correlation(self, bar: int) -> float:
        cfg = self.config
        stressed = cfg.shift_month is not None and bar >= cfg.shift_month
        return cfg.industry_correlation if stressed else 0.0

    def true_covariance(self, bar: int, assets: pd.Index) -> np.ndarray:
        """Covariance the generator draws the returns of month ``bar`` from.

        The signals' contribution to the mean is counted as variance, as it is in the
        unconditional distribution, and the floor on returns at -95% is ignored.
        """
        cfg = self.config
        at = self.panel.assets.get_indexer(assets)
        beta, group = self.betas[at], self.groups[at]
        same = (group[:, None] == group[None, :]).astype(float)
        rho = self.industry_correlation(bar)
        covariance = (
            cfg.market_vol**2 * np.outer(beta, beta)
            + cfg.industry_vol**2 * (rho + (1.0 - rho) * same)
            + cfg.idio_vol**2 * np.eye(len(at))
        )
        return self.scale(bar) ** 2 * covariance


def make_stress_panel(config: StressConfig | None = None) -> StressPanel:
    """Generate a causal panel. The same config always gives the same panel.

    Each component has its own random stream, and a regime shift or a shock only rescales
    or adds to draws that are already made. Two configs that differ only in
    ``shift_month``, ``vol_multiplier``, ``industry_correlation`` or the shock fields
    therefore give panels that are equal, value for value, before the first changed month.
    """
    cfg = config or StressConfig()
    n_dates = cfg.n_months
    n_assets = cfg.n_assets + cfg.thin_industry_size + cfg.late_industry_size
    dates = pd.date_range(cfg.start, periods=n_dates, freq="ME")
    assets = pd.Index([f"S{i:04d}" for i in range(n_assets)], name="asset")

    labels = [f"I{g:02d}" for g in range(cfg.n_industries)]
    group = np.arange(cfg.n_assets) % cfg.n_industries
    first = np.zeros(n_assets, dtype=int)
    if cfg.thin_industry_size:
        group = np.r_[group, np.full(cfg.thin_industry_size, len(labels))]
        labels.append(THIN)
    if cfg.late_industry_size:
        group = np.r_[group, np.full(cfg.late_industry_size, len(labels))]
        labels.append(LATE)
        first[-cfg.late_industry_size :] = cfg.late_entry_month

    def stream(k: int) -> np.random.Generator:
        return np.random.default_rng([cfg.seed, k])

    ic = np.array([s[1] for s in cfg.signals])
    rho = np.array([s[2] for s in cfg.signals])
    z = np.empty((n_dates, len(cfg.signals), n_assets))
    draws = stream(0).standard_normal(z.shape)
    z[0] = draws[0]
    for t in range(1, n_dates):
        z[t] = rho[:, None] * z[t - 1] + np.sqrt(1.0 - rho**2)[:, None] * draws[t]

    market = stream(1).standard_normal(n_dates)
    beta = 1.0 + cfg.beta_dispersion * stream(2).standard_normal(n_assets)
    own = stream(3).standard_normal((n_dates, len(labels)))
    shared = stream(4).standard_normal(n_dates)
    eps = stream(5).standard_normal((n_dates, n_assets))

    month = np.arange(n_dates)
    stressed = np.zeros(n_dates, dtype=bool)
    if cfg.shift_month is not None:
        stressed = month >= cfg.shift_month
    scale = np.where(stressed, cfg.vol_multiplier, 1.0)
    corr = np.where(stressed, cfg.industry_correlation, 0.0)
    industry = cfg.industry_vol * (
        np.sqrt(corr)[:, None] * shared[:, None] + np.sqrt(1.0 - corr)[:, None] * own
    )
    idio = np.empty((n_dates, n_assets))
    idio[0] = eps[0]
    idio[1:] = np.einsum("k,tkn->tn", ic, z[:-1]) + np.sqrt(1.0 - np.sum(ic**2)) * eps[1:]
    returns = cfg.market_mean + scale[:, None] * (
        cfg.market_vol * market[:, None] * beta[None, :] + industry[:, group] + cfg.idio_vol * idio
    )
    if cfg.shock_month is not None:
        returns[cfg.shock_month, group == cfg.shock_industry] += cfg.shock_return
    returns = np.maximum(returns, -0.95)

    listed = month[:, None] >= first[None, :]
    frame = pd.DataFrame(np.where(listed, returns, np.nan), index=dates, columns=assets)
    characteristics = {
        name: pd.DataFrame(np.where(listed, z[:, k, :], np.nan), index=dates, columns=assets)
        for k, (name, _, _) in enumerate(cfg.signals)
    }
    names = np.array(labels, dtype=object)[group]
    asof = pd.DataFrame(
        np.where(listed, names[None, :], None), index=dates, columns=assets, dtype=object
    )
    panel = Panel(
        frame,
        characteristics,
        industry_asof=asof,
        industry_universe=tuple(labels),
        signal_mask="tradable",
    )
    return StressPanel(panel, cfg, beta, group)


def truncate(panel: Panel, months: int) -> Panel:
    """The first ``months`` rows of a causal panel, on the same assets and label set."""
    return replace(
        panel,
        returns=panel.returns.iloc[:months],
        characteristics={k: v.iloc[:months] for k, v in panel.characteristics.items()},
        industry_asof=panel.industry_asof.iloc[:months],
        universe=None if panel.universe is None else panel.universe.iloc[:months],
    )


def variance_decomposition(model: FactorRiskModel, weights: np.ndarray) -> dict[str, float]:
    """Ex-ante variance of ``weights`` and its factor and specific parts.

    ``total`` is the quadratic form in the dense covariance matrix. ``factor`` and
    ``specific`` are computed from the factor form, so ``total == factor + specific`` is a
    check and not a definition. A missing or infinite input raises: no asset is dropped.
    """
    w = np.asarray(weights, dtype=float)
    if w.shape != (model.n_assets,):
        raise ValueError(f"weights must have shape ({model.n_assets},), got {w.shape}")
    for name, values in (
        ("weights", w),
        ("exposures", model.exposures),
        ("factor_cov", model.factor_cov),
        ("idio_var", model.idio_var),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN or inf")
    exposure = model.exposures.T @ w
    return {
        "total": float(w @ model.covariance() @ w),
        "factor": float(exposure @ model.factor_cov @ exposure),
        "specific": float((w**2) @ model.idio_var),
    }


def covariance_health(model: FactorRiskModel) -> dict[str, float]:
    """Eigenvalue diagnostics of the factor covariance and of the asset covariance."""
    factor = np.linalg.eigvalsh(model.factor_cov)
    asset = np.linalg.eigvalsh(model.covariance())
    return {
        "factor_condition_number": float(factor[-1] / factor[0]) if factor[0] > 0 else np.inf,
        "factor_min_eigenvalue": float(factor[0]),
        "asset_min_eigenvalue": float(asset[0]),
        "n_factors": float(model.n_factors),
    }


def factor_window(history: RiskHistory, bar: int, use: np.ndarray, window: int) -> np.ndarray:
    """Factor returns ``RiskHistory.model_at`` estimates the factor covariance from.

    Rows before ``bar`` only: row ``s`` holds the factor returns realized in ``s + 1``.
    """
    factors = history.factor_returns[max(0, bar - window) : bar]
    if history.asof:
        active = np.abs(np.nan_to_num(history.exposures[bar][use])).sum(axis=0) > 0
        active[history.n_industry :] = True
        factors = factors[:, active]
    return factors[~np.isnan(factors).any(axis=1)]


def realized_return(
    weights: pd.Series,
    returns: pd.Series,
    gap_execution: str | None,
    gap_return: float | None = None,
) -> tuple[float, int]:
    """Return of ``weights`` over one month, and the number of positions with no return.

    A non-zero position with a missing return is never skipped. It gets the return the
    gap rule assumes (0% for ``liquidate_at_last_close``) and is counted; with no rule it
    raises ``ExecutionPolicyError``.
    """
    check_gap_rule(gap_execution, gap_return)
    r = returns.reindex(weights.index).to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    if not np.isfinite(w).all():
        raise ValueError("weights contain NaN or inf")
    gap = np.isnan(r) & (w != 0.0)
    if gap.any() and gap_execution is None:
        raise ExecutionPolicyError(
            f"{int(gap.sum())} positions have no return in the next month; pass gap_execution"
        )
    assumed = gap_return if gap_execution == "assumed_return" else 0.0
    return float(w @ np.where(np.isnan(r), assumed, r)), int(gap.sum())


def equal_weight(bar: int, assets: pd.Index) -> np.ndarray:
    """A long-only probe: the same weight on every asset the optimizer was offered."""
    return np.full(len(assets), 1.0 / len(assets))


def industry_tilt(panel: Panel, label: str) -> Probe:
    """A dollar-neutral probe: long one industry and short the rest, by as-of label."""

    def probe(bar: int, assets: pd.Index) -> np.ndarray:
        inside = (panel.industry_asof.iloc[bar][assets] == label).to_numpy()
        if not inside.any() or inside.all():
            raise ValueError(f"cannot tilt on {label!r} at bar {bar}")
        return np.where(inside, 1.0 / inside.sum(), -1.0 / (~inside).sum())

    return probe


@dataclass
class _RecordingMvo(MvoPortfolio):
    """``MvoPortfolio`` that keeps each risk model it gives the optimizer."""

    covariance: str = "shrunk"
    models: dict[int, tuple[np.ndarray, FactorRiskModel]] = field(default_factory=dict, repr=False)

    def _risk_at(self, i: int, use: np.ndarray, vol: np.ndarray) -> FactorRiskModel | None:
        model = super()._risk_at(i, use, vol)
        if model is None:
            return None
        if self.covariance == "sample":
            window = factor_window(self._history, i, use, self.risk_window)
            model = FactorRiskModel(model.exposures, sample_covariance(window), model.idio_var)
        self.models[i] = (use.copy(), model)
        return model


BOOK_COLUMNS = ["total_var", "factor_var", "specific_var", "realized", "gap_positions"]


@dataclass(frozen=True)
class StressRun:
    panel: Panel
    #: Weights by book and decision date. ``"mvo"`` is the optimizer's targets; the other
    #: books are the probes. Missing where the asset was not offered to the optimizer.
    weights: dict[str, pd.DataFrame]
    #: Per book, one row per decision date ``t``: the ex-ante variance of the weights at
    #: ``t`` under the model at ``t`` with its two parts (monthly), the return of those
    #: weights over ``t+1`` (missing on the last date), and the positions with no return.
    books: dict[str, pd.DataFrame]
    #: ``covariance_health`` of the model at each decision date, plus the solve level.
    health: pd.DataFrame
    #: Risk model by bar, with the mask of assets it covers.
    models: dict[int, tuple[np.ndarray, FactorRiskModel]] = field(repr=False)
    backtest: BacktestRun = field(repr=False)
    history: RiskHistory = field(repr=False)

    @property
    def gap_positions(self) -> int:
        return int(sum(book["gap_positions"].sum() for book in self.books.values()))


def run_stress(
    panel: Panel,
    factors: list[str],
    *,
    gap_execution: str | None,
    gap_return: float | None = None,
    covariance: str = "shrunk",
    probes: Mapping[str, Probe] | None = None,
    **params: Any,
) -> StressRun:
    """Run the mean-variance strategy on a causal panel and record its risk forecasts.

    The scores are the equal-weighted combination of ``factors``. ``covariance`` chooses
    the factor covariance estimate: ``"shrunk"`` is the pipeline's own
    (``factorpipe.risk.shrunk_covariance``) and ``"sample"`` replaces it with the sample
    covariance of the same rows. ``params`` go to ``MvoPortfolio``.

    Trials go to a temporary ledger that is deleted on return: these are diagnostics on
    synthetic panels, not research trials.
    """
    if panel.signal_mask != "tradable" or panel.industry_asof is None:
        raise ValueError("run_stress needs a causal panel: tradable signals and as-of labels")
    if gap_execution is None:
        raise ExecutionPolicyError("run_stress needs an explicit gap_execution rule")
    if covariance not in COVARIANCES:
        raise ValueError(f"covariance must be one of {COVARIANCES}")
    if covariance == "sample" and params.get("factor_history", "complete") != "complete":
        raise ValueError("covariance='sample' is defined on complete months only")
    probes = dict(probes or {})
    if "mvo" in probes:
        raise ValueError("'mvo' is the optimizer's book and cannot name a probe")

    market = market_from_panel(panel, gap_execution=gap_execution, gap_return=gap_return)
    with tempfile.TemporaryDirectory() as folder:
        ledger = TrialLedger(Path(folder) / "trials.jsonl")
        combination = combine(panel, "equal", factors=factors, ledger=ledger)
    decide = _RecordingMvo(
        panel,
        combination.scores,
        list(factors),
        horizon=combination.params["horizon"],
        embargo=combination.params["embargo"],
        covariance=covariance,
        **params,
    )
    backtest = run_backtest(market, decide)

    dates, assets = panel.dates, panel.assets
    rows: dict[str, list[dict[str, float]]] = {name: [] for name in ("mvo", *probes)}
    held: dict[str, dict[pd.Timestamp, pd.Series]] = {name: {} for name in rows}
    health = []
    index = []
    for t, target in decide.targets.items():
        bar = dates.get_loc(t)
        use, model = decide.models[bar]
        offered = assets[use]
        if not offered.equals(target.index):
            raise RuntimeError(f"risk model and weights at {t} are on different assets")
        index.append(t)
        health.append({**covariance_health(model), "level": float(decide.levels[t])})
        books = {"mvo": target.to_numpy(dtype=float)}
        books.update({name: probe(bar, offered) for name, probe in probes.items()})
        for name, w in books.items():
            parts = variance_decomposition(model, w)
            weights = pd.Series(w, index=offered)
            if bar + 1 < len(dates):
                realized, gaps = realized_return(
                    weights, panel.returns.iloc[bar + 1], gap_execution, gap_return
                )
            else:
                realized, gaps = np.nan, 0
            rows[name].append(
                {
                    "total_var": parts["total"],
                    "factor_var": parts["factor"],
                    "specific_var": parts["specific"],
                    "realized": realized,
                    "gap_positions": gaps,
                }
            )
            held[name][t] = weights
    when = pd.DatetimeIndex(index)
    return StressRun(
        panel=panel,
        weights={
            name: pd.DataFrame(by_date).T.reindex(index=when, columns=assets)
            for name, by_date in held.items()
        },
        books={
            name: pd.DataFrame(values, index=when, columns=BOOK_COLUMNS)
            for name, values in rows.items()
        },
        health=pd.DataFrame(health, index=when),
        models=decide.models,
        backtest=backtest,
        history=decide._history,
    )


def annualized_vol(variance: float) -> float:
    return float(np.sqrt(MONTHS_PER_YEAR * variance))


def calibration(book: pd.DataFrame) -> dict[str, float]:
    """Predicted and realized annualized volatility of a book over its rows.

    Predicted is the root of the mean ex-ante variance. Realized is the sample standard
    deviation of the returns. ``ratio`` is realized over predicted: above 1 means risk
    was understated. Rows with no realized return (the last decision) are left out and
    counted in ``n`` only if they have one.
    """
    rows = book[book["realized"].notna()]
    if len(rows) < 2:
        return {
            "n": float(len(rows)),
            "ex_ante_vol": np.nan,
            "realized_vol": np.nan,
            "ratio": np.nan,
        }
    ex_ante = annualized_vol(rows["total_var"].mean())
    realized = annualized_vol(rows["realized"].var(ddof=1))
    return {
        "n": float(len(rows)),
        "ex_ante_vol": ex_ante,
        "realized_vol": realized,
        "ratio": realized / ex_ante,
    }


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough loss of the compounded returns, as a negative number."""
    wealth = (1.0 + returns.dropna()).cumprod()
    if wealth.empty:
        return np.nan
    peak = np.maximum(wealth.cummax(), 1.0)
    return float((wealth / peak - 1.0).min())


def forecast_to_truth(run: StressRun, stress: StressPanel, book: str) -> pd.Series:
    """Ex-ante volatility at ``t`` over the true volatility of the same weights in ``t+1``.

    Missing on the last decision date, which has no following month.
    """
    dates = run.panel.dates
    out = {}
    for t, row in run.books[book].iterrows():
        bar = dates.get_loc(t)
        if bar + 1 >= len(dates):
            out[t] = np.nan
            continue
        w = run.weights[book].loc[t].dropna()
        truth = w.to_numpy() @ stress.true_covariance(bar + 1, w.index) @ w.to_numpy()
        out[t] = float(np.sqrt(row["total_var"] / truth))
    return pd.Series(out, name="forecast_to_truth")


def time_to_adapt(ratio: pd.Series, dates: pd.DatetimeIndex, shift_month: int) -> float:
    """Stressed months a forecast has seen when it first reaches ``ADAPT_THRESHOLD``.

    The decision at ``shift_month - 1 + k`` has seen ``k`` stressed months. Returns the
    smallest ``k >= 1`` whose forecast-to-truth ratio is at least the threshold, and
    ``nan`` if none does within the sample.
    """
    for t, value in ratio.items():
        k = dates.get_loc(t) - (shift_month - 1)
        if k >= 1 and value >= ADAPT_THRESHOLD:
            return float(k)
    return np.nan


def shock_attribution(run: StressRun, book: str, bar: int) -> dict[str, float]:
    """Split the return of month ``bar + 1`` on the weights of ``bar`` into two parts.

    The cross-sectional regression on exposures at ``bar`` gives, for each asset,
    ``r = B f + e``. So ``w . r = (B' w) . f + w . e``: a factor part and a specific part
    that add up to the return. This is an ex-post split: ``f`` and ``e`` are realized in
    ``bar + 1`` and are not in the risk model of ``bar``.
    """
    t = run.panel.dates[bar]
    weights = run.weights[book].loc[t].dropna()
    at = run.panel.assets.get_indexer(weights.index)
    w = weights.to_numpy()
    specific = run.history.specific_returns[bar][at]
    if np.isnan(specific[w != 0.0]).any():
        raise ValueError(f"a position at {t} has no specific return in the next month")
    exposure = np.nan_to_num(run.history.exposures[bar][at]).T @ w
    factor_returns = run.history.factor_returns[bar]
    if np.isnan(factor_returns[exposure != 0.0]).any():
        raise ValueError(f"a factor the book loads on at {t} has no return in the next month")
    return {
        "factor": float(exposure @ np.nan_to_num(factor_returns)),
        "specific": float(w @ np.nan_to_num(specific)),
    }


def first_difference(one: StressRun, two: StressRun, through: pd.Timestamp) -> dict[str, float]:
    """Largest absolute difference between two runs on decision dates up to ``through``.

    Compares every book's weights and ex-ante variances. ``dates`` is the number of
    decision dates compared; a date or an asset that only one run has counts as ``inf``,
    and so does a variance that is missing or not finite in either run.
    """
    out = {"dates": 0.0, "weights": 0.0, "variance": 0.0}
    for name in one.books:
        a, b = one.weights[name], two.weights[name]
        a, b = a[a.index <= through], b[b.index <= through]
        x, y = one.books[name], two.books[name]
        x, y = x.loc[x.index <= through], y.loc[y.index <= through]
        columns = ["total_var", "factor_var", "specific_var"]
        if not a.index.equals(b.index) or not a.notna().equals(b.notna()):
            return {"dates": float(len(a)), "weights": np.inf, "variance": np.inf}
        out["dates"] = float(len(a))
        gap = (a.fillna(0.0) - b.fillna(0.0)).abs().to_numpy()
        out["weights"] = max(out["weights"], float(gap.max()) if gap.size else 0.0)
        if not x.index.equals(y.index) or not x.index.equals(a.index):
            out["variance"] = np.inf
            continue
        gap = (x[columns] - y[columns]).abs().to_numpy()
        # A variance that is not finite in either run is a difference, not a zero.
        gap = np.where(np.isfinite(gap), gap, np.inf)
        out["variance"] = max(out["variance"], float(gap.max()) if gap.size else 0.0)
    return out


# --- scenarios -----------------------------------------------------------------------

SHIFT = StressConfig(shift_month=96, vol_multiplier=2.5, industry_correlation=0.85)
WINDOWS = {"standard": 60, "short": 24}
#: Optimizer settings for the window scenario. With the defaults the position cap binds
#: on almost every asset, which leaves the covariance little to decide.
OPTIMIZER_SETTINGS: dict[str, dict[str, float]] = {
    "default": {},
    "risk_sensitive": {"gamma": 50.0, "max_position": 0.05},
}
WINDOW_CONFIG = StressConfig(n_assets=180, n_industries=12)
THIN_LATE = StressConfig(
    n_months=132, thin_industry_size=3, late_industry_size=8, late_entry_month=72
)
SHOCK = StressConfig(n_months=132, shock_month=96, shock_industry=0, shock_return=-0.25)


def _bars(run: StressRun) -> np.ndarray:
    return run.panel.dates.get_indexer(run.books["mvo"].index)


def regime_shift(config: StressConfig = SHIFT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scenario (a): a calm panel and the same panel with a regime shift.

    Returns a calibration table by panel, book and phase, and a summary by panel and
    book. Phases are counted in stressed months seen by the decision: the decision at
    ``shift_month - 1`` is the last calm one, and its return is the first stressed month,
    so it belongs to the first phase after the shift.
    """
    shift = config.shift_month
    if shift is None:
        raise ValueError("regime_shift needs a config with shift_month")
    calm = replace(config, shift_month=None, vol_multiplier=1.0, industry_correlation=0.0)
    phases = {
        "before the shift": (-np.inf, shift - 1),
        "months 1-12 after": (shift - 1, shift + 11),
        "months 13-36 after": (shift + 11, shift + 35),
        "months 37+ after": (shift + 35, np.inf),
    }
    calibrations, summaries = [], []
    for label, cfg in (("calm", calm), ("shift", config)):
        stress = make_stress_panel(cfg)
        run = run_stress(
            stress.panel,
            stress.factors,
            gap_execution=GAP_EXECUTION,
            probes={"equal_weight": equal_weight},
        )
        bars = _bars(run)
        for book, rows in run.books.items():
            for phase, (low, high) in phases.items():
                stats = calibration(rows[(bars >= low) & (bars < high)])
                calibrations.append({"panel": label, "book": book, "phase": phase, **stats})
            ratio = forecast_to_truth(run, stress, book)
            first = ratio[run.panel.dates[shift - 1]]
            summaries.append(
                {
                    "panel": label,
                    "book": book,
                    "max_drawdown": max_drawdown(rows["realized"]),
                    "forecast_to_truth_at_shift": first if label == "shift" else np.nan,
                    "months_to_adapt": (
                        time_to_adapt(ratio, run.panel.dates, shift) if label == "shift" else np.nan
                    ),
                    "months_after_shift": float(cfg.n_months - shift),
                }
            )
    return (
        pd.DataFrame(calibrations).set_index(["panel", "book", "phase"]),
        pd.DataFrame(summaries).set_index(["panel", "book"]),
    )


def window_and_shrinkage(
    config: StressConfig = WINDOW_CONFIG,
    settings: Mapping[str, Mapping[str, float]] = OPTIMIZER_SETTINGS,
) -> pd.DataFrame:
    """Scenario (b): factor-covariance window and estimator against optimizer stability.

    Rows are compared on the decision dates from bar ``max(WINDOWS.values())`` on, where
    every window is full. ``turnover`` is the mean of ``sum |w[t] - w[t-1]| / 2`` over
    target weights, and ``distance_to_reference`` the mean of ``sum |w[t] - ref[t]| / 2``
    with the standard window and the shrunk estimate as the reference.
    """
    stress = make_stress_panel(config)
    start = stress.panel.dates[max(WINDOWS.values())]
    rows = []
    for setting, params in settings.items():
        reference = None
        for window_name, window in WINDOWS.items():
            for covariance in COVARIANCES:
                run = run_stress(
                    stress.panel,
                    stress.factors,
                    gap_execution=GAP_EXECUTION,
                    covariance=covariance,
                    risk_window=window,
                    **params,
                )
                weights = run.weights["mvo"].fillna(0.0)
                weights = weights[weights.index >= start]
                if reference is None:
                    reference = weights
                health = run.health.loc[weights.index]
                rows.append(
                    {
                        "optimizer": setting,
                        "window": window_name,
                        "covariance": covariance,
                        "condition_number_median": health["factor_condition_number"].median(),
                        "condition_number_max": health["factor_condition_number"].max(),
                        "min_eigenvalue": health["factor_min_eigenvalue"].min(),
                        "turnover": (weights.diff().abs().sum(axis=1) / 2.0).iloc[1:].mean(),
                        "distance_to_reference": (
                            (weights - reference).abs().sum(axis=1) / 2.0
                        ).mean(),
                        "gross": weights.abs().sum(axis=1).mean(),
                        "calibration_ratio": calibration(run.books["mvo"].loc[weights.index])[
                            "ratio"
                        ],
                        "max_level": health["level"].max(),
                    }
                )
    return pd.DataFrame(rows).set_index(["optimizer", "window", "covariance"])


def thin_and_late(config: StressConfig = THIN_LATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scenario (c): a three-asset industry and an industry that is empty until mid-sample.

    Returns a table of facts about the run, and a prefix table: for each cut-off date the
    largest difference, on decision dates up to the cut-off, between the full run and a
    run on the panel truncated right after the cut-off.
    """
    entry = config.late_entry_month
    if entry is None or not config.thin_industry_size:
        raise ValueError("thin_and_late needs a thin industry and a late one")
    stress = make_stress_panel(config)
    panel = stress.panel
    probes = {"equal_weight": equal_weight}
    run = run_stress(panel, stress.factors, gap_execution=GAP_EXECUTION, probes=probes)
    weights = run.weights["mvo"]
    bars = _bars(run)
    labels = panel.industry_asof.iloc[-1]
    late, thin = labels.index[labels == LATE], labels.index[labels == THIN]
    offered = weights[late].notna().any(axis=1)
    first_offered = int(bars[offered.to_numpy()].min()) if offered.any() else -1
    listed_not_offered = panel.listed.loc[weights.index, late].all(axis=1) & ~offered
    variances = pd.concat([book[BOOK_COLUMNS[:3]] for book in run.books.values()])
    window = MvoPortfolio.risk_window
    rows = np.array([len(factor_window(run.history, b, run.models[b][0], window)) for b in bars])
    facts = {
        "decision dates": len(weights),
        "late industry: first month listed (bar)": entry,
        "late industry: first decision offered to the optimizer (bar)": first_offered,
        "late industry: decisions listed but not offered": int(listed_not_offered.sum()),
        "late industry: largest absolute weight once offered": float(
            weights[late].abs().max().max()
        ),
        "thin industry: decisions offered": int(weights[thin].notna().all(axis=1).sum()),
        "thin industry: largest absolute weight": float(weights[thin].abs().max().max()),
        "factors in the model: fewest": int(run.health["n_factors"].min()),
        "factors in the model: most": int(run.health["n_factors"].max()),
        "factor-covariance window: months asked for": window,
        "factor-covariance window: fewest months used": int(rows.min()),
        "factor-covariance window: decisions with fewer months than asked": int(
            (rows < np.minimum(window, bars)).sum()
        ),
        "non-finite ex-ante variances": int((~np.isfinite(variances.to_numpy())).sum()),
        "smallest eigenvalue of the asset covariance": float(
            run.health["asset_min_eigenvalue"].min()
        ),
        "smallest eigenvalue of the factor covariance": float(
            run.health["factor_min_eigenvalue"].min()
        ),
        "largest solve degradation level": int(run.health["level"].max()),
        "positions with no return in the next month": run.gap_positions,
    }
    prefix = []
    for name, bar in (
        ("before the entry", entry - 2),
        ("late industry listed, not yet offered", first_offered - 6),
        ("late industry in the model", first_offered + 6),
    ):
        short = run_stress(
            truncate(panel, bar + 1), stress.factors, gap_execution=GAP_EXECUTION, probes=probes
        )
        prefix.append(
            {"cut-off": name, "bar": bar, **first_difference(short, run, panel.dates[bar])}
        )
    return (
        pd.Series(facts, name="value").to_frame(),
        pd.DataFrame(prefix).set_index("cut-off"),
    )


def factor_shock(config: StressConfig = SHOCK) -> tuple[pd.DataFrame, dict[str, float]]:
    """Scenario (d): one month in which a whole industry gets the same extra return.

    Returns a table by book with the forecast made at the last decision before the shock,
    the return of the shock month and its ex-post split, and the forecast one decision
    later. The second value compares the run with one on the same panel without the
    shock, on decision dates before the shock month.
    """
    shock = config.shock_month
    if shock is None:
        raise ValueError("factor_shock needs a config with shock_month")
    label = f"I{config.shock_industry:02d}"

    def run_on(cfg: StressConfig) -> StressRun:
        stress = make_stress_panel(cfg)
        probes = {"industry_tilt": industry_tilt(stress.panel, label), "equal_weight": equal_weight}
        return run_stress(stress.panel, stress.factors, gap_execution=GAP_EXECUTION, probes=probes)

    run = run_on(config)
    baseline = run_on(replace(config, shock_month=None, shock_return=0.0))
    before, after = run.panel.dates[shock - 1], run.panel.dates[shock]
    rows = []
    for book, table in run.books.items():
        at, later = table.loc[before], table.loc[after]
        parts = shock_attribution(run, book, shock - 1)
        vol = float(np.sqrt(at["total_var"]))
        rows.append(
            {
                "book": book,
                "ex_ante_vol_before": vol,
                "factor_share_before": at["factor_var"] / at["total_var"],
                "specific_share_before": at["specific_var"] / at["total_var"],
                "shock_month_return": at["realized"],
                "return_in_ex_ante_vols": at["realized"] / vol,
                "return_factor_part": parts["factor"],
                "return_specific_part": parts["specific"],
                "ex_ante_vol_after": float(np.sqrt(later["total_var"])),
                "factor_share_after": later["factor_var"] / later["total_var"],
            }
        )
    return (
        pd.DataFrame(rows).set_index("book"),
        first_difference(baseline, run, before),
    )


# --- report --------------------------------------------------------------------------


def _cell(value: float, spec: str) -> str:
    """Format a number for a table. A value that rounds to zero is shown without a sign.

    Uses the ``z`` format option, so ``-0.00%`` and ``0.00%`` are the same text whatever
    the sign of the zero or of the rounding error behind it. Only the text is changed.
    """
    return format(float(value), "z" + spec)


def _markdown(table: pd.DataFrame, formats: Mapping[str, str]) -> str:
    """A pipe table. ``formats`` maps a column to its format; index levels come first."""
    flat = table.reset_index()
    lines = ["| " + " | ".join(str(c) for c in flat.columns) + " |"]
    lines.append("|" + "|".join(" --- " for _ in flat.columns) + "|")
    for _, row in flat.iterrows():
        cells = []
        for column, value in row.items():
            if isinstance(value, str):
                cells.append(value)
            elif pd.isna(value):
                cells.append("n/a")
            else:
                cells.append(_cell(value, formats.get(column, "g")))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def scenario_tables() -> dict[str, Any]:
    """Run the four scenarios with their default configs."""
    calibrations, shift_summary = regime_shift()
    facts, prefix = thin_and_late()
    shock, shock_prefix = factor_shock()
    return {
        "calibration": calibrations,
        "shift_summary": shift_summary,
        "windows": window_and_shrinkage(),
        "thin_late_facts": facts,
        "thin_late_prefix": prefix,
        "shock": shock,
        "shock_prefix": shock_prefix,
    }


def render_report(tables: Mapping[str, Any]) -> str:
    """The text of ``RISK_STRESS.md`` from the output of ``scenario_tables``."""
    percent = ".1%"
    calibration_table = tables["calibration"].rename(
        columns={
            "n": "months",
            "ex_ante_vol": "ex-ante vol",
            "realized_vol": "realized vol",
            "ratio": "realized / ex-ante",
        }
    )
    summary = tables["shift_summary"].rename(
        columns={
            "max_drawdown": "max drawdown",
            "forecast_to_truth_at_shift": "forecast / true vol, first stressed month",
            "months_to_adapt": "stressed months to adapt",
            "months_after_shift": "stressed months in sample",
        }
    )
    windows = tables["windows"].rename(
        columns={
            "condition_number_median": "condition number, median",
            "condition_number_max": "condition number, max",
            "min_eigenvalue": "min eigenvalue",
            "distance_to_reference": "distance to reference",
            "gross": "gross exposure",
            "calibration_ratio": "realized / ex-ante",
            "max_level": "max solve level",
        }
    )
    shock = tables["shock"]
    forecast = shock[
        ["ex_ante_vol_before", "factor_share_before", "specific_share_before", "ex_ante_vol_after"]
    ].rename(
        columns={
            "ex_ante_vol_before": "monthly ex-ante vol before",
            "factor_share_before": "factor share",
            "specific_share_before": "specific share",
            "ex_ante_vol_after": "monthly ex-ante vol after",
        }
    )
    impact = shock[
        [
            "shock_month_return",
            "return_in_ex_ante_vols",
            "return_factor_part",
            "return_specific_part",
        ]
    ].rename(
        columns={
            "shock_month_return": "shock-month return",
            "return_in_ex_ante_vols": "in ex-ante vols",
            "return_factor_part": "factor part",
            "return_specific_part": "specific part",
        }
    )
    facts = tables["thin_late_facts"].rename_axis("fact")
    sp = tables["shock_prefix"]
    parts = [
        "# Risk model stress tests",
        "",
        "Reproduce with `uv run python scripts/risk_stress_report.py`, which rewrites this"
        " file (about 40 seconds, no network or data files). The code is"
        " `src/factorpipe/stress.py`; the tests are `tests/test_stress.py`.",
        "",
        "Every panel is synthetic and generated from a seed. Each run uses the causal"
        " build: decisions on `Panel.tradable`, as-of industry labels with a declared"
        f' label set, and `gap_execution="{GAP_EXECUTION}"`. The panels have no'
        " delisting, so the gap rule is stated but never applied. The legacy default and"
        " the files under `results/` are not involved.",
        "",
        "Timing: a row for decision date `t` pairs the variance forecast `w[t]' Sigma[t]"
        " w[t]` with the return `w[t] . r[t+1]`. `Sigma[t]` is built from exposures at `t`"
        " and from factor and specific returns realized in months up to `t`. Two books are"
        " measured on the same risk models: `mvo`, the optimizer's target weights, and"
        " fixed probe books that the optimizer does not choose.",
        "",
        "These are single-seed results on one generator. They show how the model behaves"
        " in constructed cases and are not estimates of its behaviour on market data.",
        "",
        "## (a) Regime shift",
        "",
        f"From month {SHIFT.shift_month} of {SHIFT.n_months} all return volatilities are"
        f" multiplied by {SHIFT.vol_multiplier} and the correlation between industry"
        f" returns goes from 0 to {SHIFT.industry_correlation}. The calm panel uses the"
        " same draws without the shift. Volatilities are annualized; a ratio above 1"
        " means risk was understated.",
        "",
        _markdown(
            calibration_table,
            {
                "months": ".0f",
                "ex-ante vol": percent,
                "realized vol": percent,
                "realized / ex-ante": ".2f",
            },
        ),
        "",
        _markdown(
            summary,
            {
                "max drawdown": percent,
                "forecast / true vol, first stressed month": ".2f",
                "stressed months to adapt": ".0f",
                "stressed months in sample": ".0f",
            },
        ),
        "",
        "Time to adapt is the number of stressed months a decision has seen when its"
        f" forecast volatility first reaches {ADAPT_THRESHOLD:.0%} of the true volatility"
        " of the same weights, which the generator knows. The threshold is a choice.",
        "",
        "## (b) Estimation window and shrinkage",
        "",
        f"A calm panel with {WINDOW_CONFIG.n_industries} industries. The factor"
        f" covariance is estimated over {WINDOWS['standard']} or {WINDOWS['short']} months,"
        " with the pipeline's shrunk estimate or the sample covariance of the same rows."
        " Condition number and minimum eigenvalue are those of the factor covariance."
        " Turnover is one-way, per month, on target weights. Distance to reference is"
        " half the mean absolute weight difference from the standard-window shrunk run."
        " `default` is the optimizer's default settings; `risk_sensitive` is"
        f" {OPTIMIZER_SETTINGS['risk_sensitive']}.",
        "",
        _markdown(
            windows,
            {
                "condition number, median": ".0f",
                "condition number, max": ".0f",
                "min eigenvalue": ".2e",
                "turnover": ".3f",
                "distance to reference": ".3f",
                "gross exposure": ".2f",
                "realized / ex-ante": ".2f",
                "max solve level": ".0f",
            },
        ),
        "",
        "## (c) Thin and late-entering industries",
        "",
        f"An industry of {THIN_LATE.thin_industry_size} assets is present throughout, and"
        f" one of {THIN_LATE.late_industry_size} assets has no members until month"
        f" {THIN_LATE.late_entry_month}. Bars count months from 0.",
        "",
        _markdown(facts, {"value": ".6g"}),
        "",
        "The risk model estimates the factor covariance from months in which every"
        " factor in the model has a return. The late industry's factor has none before"
        " its entry, so from the first decision that offers it the window holds only"
        " the months since the entry, for every book, and grows back to full length"
        " month by month. The ex-ante figures of this scenario include that shorter"
        " window. The same panel is not rerun here with a full window for comparison.",
        "",
        "Prefix invariance: each row truncates the panel right after the cut-off bar,"
        " reruns, and compares every decision up to the cut-off with the full run. The"
        " differences are exact, not rounded.",
        "",
        _markdown(
            tables["thin_late_prefix"].rename(
                columns={
                    "dates": "decisions compared",
                    "weights": "max weight difference",
                    "variance": "max ex-ante variance difference",
                }
            ),
            {"bar": ".0f", "decisions compared": ".0f"},
        ),
        "",
        "## (d) Concentrated factor shock",
        "",
        f"In month {SHOCK.shock_month} every asset of industry"
        f" I{SHOCK.shock_industry:02d} gets an extra {SHOCK.shock_return:.0%} return."
        " `industry_tilt` is long that industry and short the rest. The forecast is the"
        " one made at the last decision before the shock month; the next column is the"
        " forecast one decision later.",
        "",
        _markdown(
            forecast,
            {
                "monthly ex-ante vol before": ".2%",
                "factor share": percent,
                "specific share": percent,
                "monthly ex-ante vol after": ".2%",
            },
        ),
        "",
        "The return of the shock month, split ex post with that month's cross-sectional"
        " regression into a factor part and a specific part that add up to it:",
        "",
        _markdown(
            impact,
            {
                "shock-month return": ".2%",
                "in ex-ante vols": ".2f",
                "factor part": ".2%",
                "specific part": ".2%",
            },
        ),
        "",
        f"No lookahead: over the {sp['dates']:.0f} decisions before the shock month, the"
        " largest difference from a run on the same panel without the shock is"
        f" {_cell(sp['weights'], 'g')} in weights and {_cell(sp['variance'], 'g')} in"
        " ex-ante variances.",
        "",
        "## Known behaviour of the risk model",
        "",
        "These come from the pipeline's risk model, which this stress test runs as it is.",
        "",
        "- A factor that enters late shortens the factor-covariance window for every"
        " book, as measured in (c).",
        "- The trailing beta is undefined for the first 11 months, so the beta factor's"
        " return in those months is zero, not missing, and those months count in the"
        " window of the earliest decisions. This lowers the beta factor's estimated"
        " volatility there. Its effect on the tables above was not measured.",
        "",
    ]
    return "\n".join(parts)
