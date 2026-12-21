"""
Expression methods across symbols, over windows of time and by group, written as pandas names them:
rank, quantile, corr, clip, ffill, between_time, groupby and days_until.

A method across symbols works at each bar over the rows of the set its value's fields are read off (Expr.rows_of),
or over the strategy's universe when the value reads no set. A method with a window works along time, per row.
"""

import datetime
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from jet.expressions import Expr, window_cuts
from jet.lengths import Length

DAY = 86_400 * 1_000_000_000  # - one day in ns
SECOND = 1_000_000_000  # - one second in ns


class Across:
    """
    Values of an expression on the rows a method across symbols works over.
    """

    @staticmethod
    def rows(data: Any, x: Expr) -> np.ndarray:
        """
        (symbols, bars) mask of the rows of x's set at each bar: the set's own mask when x is a set.
        """
        from jet.sets import Instruments

        rows = x if isinstance(x, Instruments) else Expr.rows_of(x)
        if rows is None:
            return np.broadcast_to(np.asarray(data.universe, dtype=np.bool_), (data.n_symbols, data.bars))
        return Instruments.mask_of(data, rows)

    @staticmethod
    def values(data: Any, x: Expr) -> np.ndarray:
        """
        (symbols, bars) float values of x, NaN outside the rows of its set.
        """
        v = np.broadcast_to(np.asarray(data.value(x), dtype=np.float64), (data.n_symbols, data.bars))
        return np.where(Across.rows(data, x), v, np.nan)

    @staticmethod
    def check(across: Any, what: str) -> None:
        if across != "symbols":
            raise ValueError(f"{what}(across={across!r}): across='symbols' is the one direction across rows")


@dataclass(eq=False)
class Rank(Expr):
    """
    Per bar, a value's rank among the rows of its set that have one, as pandas' DataFrame.rank across a row.

    Rank 1 is the smallest, or the largest with `desc`. `pct` divides by the number of ranks.
    """

    x: Expr  # - value ranked
    desc: bool = False  # - True: the largest value ranks 1
    method: str = "average"  # - pandas' tie rule: "average", "min", "max", "first" or "dense"
    pct: bool = False  # - True: ranks as fractions of the number of ranks

    METHODS = ("average", "min", "max", "first", "dense")

    def evaluate(self, data: Any) -> np.ndarray:
        return Rank.ranked(Across.values(data, self.x), self.method, self.desc, self.pct)

    @staticmethod
    def ranked(v: np.ndarray, method: str, desc: bool, pct: bool) -> np.ndarray:
        """
        Per bar (column of `v`, symbols x bars), the ranks of its values as pandas' DataFrame.rank(axis=1) of v.T gives
        them: NaN stays NaN, ties by `method`, the largest first with `desc`, with `pct` as fractions of the number of
        values (of distinct values for "dense").
        """
        if method not in Rank.METHODS:
            raise ValueError(f"rank(method={method!r}): one of {', '.join(Rank.METHODS)}")
        return Rank.ranks(np.ascontiguousarray(v.T), Rank.METHODS.index(method), desc, pct).T

    @staticmethod
    @njit(cache=True, nogil=True)
    def ranks(v: np.ndarray, method: int, desc: bool, pct: bool) -> np.ndarray:
        bars, n = v.shape
        out = np.full((bars, n), np.nan)
        rows = np.empty(n, dtype=np.int64)
        keys = np.empty(n)
        for j in range(bars):
            m = 0
            for i in range(n):
                if not np.isnan(v[j, i]):
                    rows[m] = i
                    keys[m] = -v[j, i] if desc else v[j, i]
                    m += 1
            if m == 0:
                continue
            # - stable: equal values keep their columns' order, the order "first" ranks them in
            order = np.argsort(keys[:m], kind="mergesort")
            groups, s = 0, 0
            while s < m:
                e = s
                while e + 1 < m and keys[order[e + 1]] == keys[order[s]]:
                    e += 1
                groups += 1
                for q in range(s, e + 1):
                    if method == 0:
                        r = (s + e) / 2.0 + 1.0
                    elif method == 1:
                        r = s + 1.0
                    elif method == 2:
                        r = e + 1.0
                    elif method == 3:
                        r = q + 1.0
                    else:
                        r = float(groups)
                    out[j, rows[order[q]]] = r
                s = e + 1
            if pct:
                total = float(groups) if method == 4 else float(m)
                for q in range(m):
                    out[j, rows[q]] /= total
        return out

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.rank(desc={self.desc}, across='symbols', method={self.method!r}, pct={self.pct})"


@dataclass(eq=False)
class QCut(Expr):
    """
    Per bar, pandas' qcut(row, q, labels=False, duplicates="drop") over the rows of the value's set: the bin of each
    value, 0 the lowest. NaN where the row has no value, and on a bar whose values are all equal.
    """

    x: Expr  # - value binned
    q: int  # - number of bins asked for (fewer when quantile edges repeat)

    def evaluate(self, data: Any) -> np.ndarray:
        v = Across.values(data, self.x)
        out = np.full(v.shape, np.nan)
        for k in range(v.shape[1]):
            known = ~np.isnan(v[:, k])
            if known.any() and np.nanmin(v[:, k]) < np.nanmax(v[:, k]):
                out[known, k] = pd.qcut(v[known, k], self.q, labels=False, duplicates="drop")
        return out

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.qcut({self.q}, across='symbols')"


@dataclass(eq=False)
class Quantile(Expr):
    """
    A quantile (np.quantile's linear method) of a value:

      1. `across="symbols"` alone: per bar, over the rows of its set.
      2. `over` alone: per row, over the bars of the last `over` up to this one.
      3. Both: over every row's values in the bars of the last `over`, pooled.
      4. `across="coins"`, of capitalization or total_volume: per bar, over every coin of the field's table, each
         coin's last record stamped before the bar's decision, counted when stamped at most 5 days before it
         (MarketData.coins).

    No value where fewer than `min_count` values are there, nor before `min_period` has passed since the first value
    (counted in dates when `min_period` is whole days: from the first value's date to the date the bar closes on).
    Quantiles at several levels of one call are computed together (Several).
    """

    x: Expr  # - value whose quantile is taken
    levels: tuple[float, ...]  # - the levels of the call this quantile belongs to
    which: int  # - index of this quantile's level in `levels`
    over: Any = None  # - window of time, e.g. "30d" (None: none)
    across: str | None = None  # - "symbols" across rows, "coins" across the coins' records (None: per row)
    min_count: int = 1  # - fewest values a quantile is taken of
    min_period: Any = None  # - time from the first value before a quantile is given, e.g. "30d"
    # - cuts of all `levels` by (data, bars), shared by the quantiles of one call
    shared: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        from jet.expressions import Column

        self.over, self.min_period = Length.of(self.over), Length.of(self.min_period)
        if self.across == "coins":
            x = self.x
            if not (isinstance(x, Column) and x.name in ("capitalization", "total_volume") and x.symbol is None):
                raise ValueError(f"quantile(across='coins') of {x!r}: across='coins' is taken of capitalization or total_volume, e.g. U.capitalization.quantile(0.5, across='coins')")  # fmt: skip
            if self.over is not None or self.min_period is not None:
                raise ValueError("quantile(across='coins') takes no over= or min_period=: across='coins' is per bar")
        elif self.across is not None:
            Across.check(self.across, "quantile")
        if self.over is None and self.across is None:
            raise ValueError("quantile(...) needs over= (along time), across='symbols', or both")

    def evaluate(self, data: Any) -> np.ndarray:
        return self.values_at(data, np.arange(data.bars))

    def values_at(self, data: Any, bars: np.ndarray) -> np.ndarray:
        key = (id(data), bars.tobytes())
        if key not in self.shared:
            self.shared.clear()
            self.shared[key] = self._cuts(data, bars)
        return self.shared[key][self.which]

    def _cuts(self, data: Any, bars: np.ndarray) -> list[np.ndarray]:
        # - each level's values at `bars`: (1, len(bars)) across symbols, (symbols, len(bars)) per row
        if self.across == "coins":
            return self._coin_cuts(data, bars)
        v = Across.values(data, self.x) if self.across else np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))  # fmt: skip
        known = ~np.isnan(v)
        if self.across and self.over is None:
            part = v[:, bars]
            count = known[:, bars].sum(axis=0)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # - a bar with no value is NaN, as pandas, unannounced
                out = [np.nanquantile(part, q, axis=0)[None, :] if part.shape[0] else np.full((1, len(bars)), np.nan) for q in self.levels]  # fmt: skip
            ok = (count >= self.min_count) & self._after_first(data, known.any(axis=0), bars)
            return [np.where(ok[None, :], o, np.nan) for o in out]
        n = self.over.bars(data.bar_ns)
        if not self.across:
            frame = pd.DataFrame(v.T)
            out = [frame.rolling(n, min_periods=max(self.min_count, 1)).quantile(q).to_numpy().T[:, bars] for q in self.levels]  # fmt: skip
            ok = np.stack([self._after_first(data, known[c], bars) for c in range(v.shape[0])])
            return [np.where(ok, o, np.nan) for o in out]
        # - pooled: the values in time order (a bar's rows in their order); a window is a slice of them
        k, c = np.nonzero(known.T)
        values, value_bar = v[c, k], k
        lo = np.searchsorted(value_bar, bars - n + 1, side="left")
        hi = np.searchsorted(value_bar, bars, side="right")
        ok = (hi - lo >= self.min_count) & self._after_first(data, known.any(axis=0), bars)
        cuts = window_cuts(values, lo, hi, np.array(self.levels, dtype=np.float64), ok)
        return [cuts[:, j][None, :] for j in range(len(self.levels))]

    def _coin_cuts(self, data: Any, bars: np.ndarray) -> list[np.ndarray]:
        # - over every coin of the field's table, per group of bars seeing the same records (MarketData.coins)
        of_bar, values = data.coins(self.x.name)
        groups, back = np.unique(of_bar[bars], return_inverse=True)
        part = values[:, groups]
        ok = ((~np.isnan(part)).sum(axis=0) >= self.min_count)[back]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # - no coin seen: NaN, as pandas, unannounced
            cuts = [np.nanquantile(part, q, axis=0) if part.shape[0] else np.full(len(groups), np.nan) for q in self.levels]  # fmt: skip
        return [np.where(ok, c[back], np.nan)[None, :] for c in cuts]

    def _after_first(self, data: Any, known: np.ndarray, bars: np.ndarray) -> np.ndarray:
        # - True at the bars when min_period has passed since the first bar with a value (known: per bar)
        if self.min_period is None:
            return np.ones(len(bars), dtype=np.bool_)
        first = np.flatnonzero(known)
        if len(first) == 0:
            return np.zeros(len(bars), dtype=np.bool_)
        seen = data.grid[first[0]] + data.bar_ns - SECOND
        closes = data.grid[bars] + data.bar_ns
        if self.min_period.ns % DAY == 0:
            return closes // DAY - seen // DAY >= self.min_period.ns // DAY
        return closes - seen >= self.min_period.ns

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.quantile({self.levels[self.which]}, over={self.over!r}, across={self.across!r})"


class Several(tuple):
    """
    Several expressions from one call, e.g. quantile((1/3, 2/3), ...): unpacked as a tuple, and a method called on it
    is called on each, giving Several again: lo, hi = x.quantile((1/3, 2/3), ...).at("@00:00:00").
    """

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args, **kwargs: Several(getattr(x, name)(*args, **kwargs) for x in self)


@dataclass(eq=False)
class Aggregate(Expr):
    """
    A sum, mean, count, max, min, std, var or median of the values there are (NaN skipped, as pandas): per row along
    time over the bars of the last `over`, or per bar across the rows of the value's set (across="symbols"). With no
    value the result is NaN, and a count is 0. std and var are pandas' (ddof=1): NaN with fewer than 2 values. A true /
    false value counts as 1 / 0 and every row of it is counted. Along time, a window with fewer than `min_count` values
    gives NaN (pandas' min_periods; None: 1, and 0 for a count).
    """

    x: Expr  # - value aggregated
    how: str  # - "sum", "mean", "count", "max", "min", "std", "var" or "median" (along time)
    over: Any = None  # - window of time, e.g. "1d" (None: across symbols)
    across: str | None = None  # - "symbols" to aggregate across rows
    min_count: int | None = None  # - fewest values in a window for a result, along time

    def __post_init__(self) -> None:
        self.over = Length.of(self.over)
        if self.across is not None:
            Across.check(self.across, self.how)
        if (self.over is None) == (self.across is None):
            raise ValueError(f"{self.how}(...) is either along time, {self.how}(\"1d\"), or across symbols, {self.how}(across=\"symbols\")")  # fmt: skip
        if self.min_count is not None and self.over is None:
            raise ValueError(f"{self.how}(across=..., min_count=...): min_count is for a window along time")

    def evaluate(self, data: Any) -> np.ndarray:
        if self.across:
            v = Across.values(data, self.x)
            known = ~np.isnan(v)
            count = known.sum(axis=0).astype(np.float64)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                match self.how:
                    case "count":
                        out = count
                    case "sum":
                        out = np.where(count > 0, np.nansum(v, axis=0), np.nan)
                    case "mean":
                        out = np.where(count > 0, np.nansum(v, axis=0) / count, np.nan)
                    case "max":
                        out = np.nanmax(v, axis=0)
                    case "min":
                        out = np.nanmin(v, axis=0)
                    case "var":
                        out = np.where(count > 1, np.nanvar(v, axis=0, ddof=1), np.nan)
                    case _:
                        out = np.where(count > 1, np.nanstd(v, axis=0, ddof=1), np.nan)
            return out[None, :]
        v = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))
        least = self.min_count if self.min_count is not None else 0 if self.how == "count" else 1
        return Aggregate.rolled(v, self.how, self.over.bars(data.bar_ns), least)

    ROLLED = ("sum", "mean", "count", "max", "min", "std", "var")

    @staticmethod
    def rolled(v: np.ndarray, how: str, window: int, least: int) -> np.ndarray:
        """
        Per row of `v` (symbols, bars), `how` over the last `window` bars as pandas' DataFrame(v.T).rolling(window,
        min_periods=least) gives it, to the bit: pandas' own algorithms (window_aggregations.pyx: Kahan sums, Welford's
        variance, the monotonic queue for max / min), with infinities as NaN except for count (pandas' _prep_values).
        A median is pandas' itself.
        """
        if how not in Aggregate.ROLLED:
            return getattr(pd.DataFrame(v.T).rolling(window, min_periods=least), how)().to_numpy().T
        rows = np.ascontiguousarray(v)
        if how == "count":
            return Aggregate.rolled_count(rows, window, least)
        rows = np.where(np.isinf(rows), np.nan, rows)
        if how in ("max", "min"):
            return Aggregate.rolled_extreme(rows, window, least, how == "max")
        return Aggregate.rolled_moments(rows, window, least, Aggregate.ROLLED.index(how))

    @staticmethod
    @njit(cache=True, nogil=True)
    def rolled_count(v: np.ndarray, window: int, least: int) -> np.ndarray:
        # - pandas counts with roll_sum over notna(x): every bar in the window is an observation for min_periods
        rows, n = v.shape
        out = np.empty((rows, n))
        for r in range(rows):
            count = 0
            for i in range(n):
                if not np.isnan(v[r, i]):
                    count += 1
                if i >= window and not np.isnan(v[r, i - window]):
                    count -= 1
                bars = min(i + 1, window)
                out[r, i] = 0.0 if bars == 0 == least else float(count) if bars >= least else np.nan
        return out

    @staticmethod
    @njit(cache=True, nogil=True)
    def rolled_extreme(v: np.ndarray, window: int, least: int, largest: bool) -> np.ndarray:
        # - pandas' _roll_min_max_variable: indices of candidates in a queue, the extreme at its front
        rows, n = v.shape
        out = np.empty((rows, n))
        queue = np.empty(n, dtype=np.int64)
        for r in range(rows):
            head, tail, nobs = 0, 0, 0
            for i in range(n):
                x = v[r, i]
                if x == x:
                    nobs += 1
                    a = x
                else:
                    a = -np.inf if largest else np.inf
                while tail > head:
                    b = v[r, queue[tail - 1]]
                    if (a >= b if largest else a <= b) or b != b:
                        tail -= 1
                    else:
                        break
                queue[tail] = i
                tail += 1
                start = i + 1 - window
                while tail > head and queue[head] <= start - 1:
                    head += 1
                if start - 1 >= 0 and v[r, start - 1] == v[r, start - 1]:
                    nobs -= 1
                out[r, i] = v[r, queue[head]] if tail > head and nobs >= least else np.nan
        return out

    @staticmethod
    @njit(cache=True, nogil=True)
    def rolled_moments(v: np.ndarray, window: int, least: int, how: int) -> np.ndarray:
        # - pandas' roll_sum (how 0), roll_mean (1), roll_var with ddof=1 then zsqrt (5) or not (6), as
        # - window_aggregations.pyx computes them: values added and removed with Kahan compensation, runs of one value
        # - given exactly
        rows, n = v.shape
        out = np.empty((rows, n))
        minp = max(least, 1) if how != 0 else least
        for r in range(rows):
            nobs = 0
            neg = 0
            total = add = remove = 0.0
            mean = ssqdm = 0.0
            same = 0
            prev = 0.0
            for i in range(n):
                s = max(0, i + 1 - window)
                if i == 0 or s >= i:
                    # - a fresh window: pandas' setup when the window does not overlap the one before
                    prev = v[r, s]
                    same = 0
                    nobs = neg = 0
                    total = add = remove = mean = ssqdm = 0.0
                    lo = s
                else:
                    # - the bar leaving the window, once it is full
                    lo = i
                    x = v[r, s - 1] if s > 0 else np.nan
                    if x == x:
                        nobs -= 1
                        if how >= 5:
                            if nobs:
                                before = mean - remove
                                y = x - remove
                                t = y - mean
                                remove = t + mean - y
                                mean = mean - t / nobs
                                ssqdm = ssqdm - (x - before) * (x - mean)
                            else:
                                mean = ssqdm = 0.0
                        else:
                            y = -x - remove
                            t = total + y
                            remove = t - total - y
                            total = t
                            if how == 1 and np.signbit(x):
                                neg -= 1
                for j in range(lo, i + 1):
                    x = v[r, j]
                    if x == x:
                        nobs += 1
                        if x == prev:
                            same += 1
                        else:
                            same = 1
                        prev = x
                        if how >= 5:
                            before = mean - add
                            y = x - add
                            t = y - mean
                            add = t + mean - y
                            mean = mean + t / nobs if nobs else 0.0
                            ssqdm = ssqdm + (x - before) * (x - mean)
                        else:
                            y = x - add
                            t = total + y
                            add = t - total - y
                            total = t
                            if how == 1 and np.signbit(x):
                                neg += 1
                if how == 0:
                    if nobs == 0 == minp:
                        out[r, i] = 0.0
                    elif nobs >= minp:
                        out[r, i] = prev * nobs if same >= nobs else total
                    else:
                        out[r, i] = np.nan
                elif how == 1:
                    if nobs >= minp and nobs > 0:
                        m = total / nobs
                        if same >= nobs:
                            m = prev
                        elif neg == 0 and m < 0:
                            m = 0.0
                        elif neg == nobs and m > 0:
                            m = 0.0
                        out[r, i] = m
                    else:
                        out[r, i] = np.nan
                else:
                    if nobs >= minp and nobs > 1:
                        var = 0.0 if same >= nobs else ssqdm / (nobs - 1.0)
                        out[r, i] = var if how == 6 else np.sqrt(var) if var >= 0 else 0.0
                    elif nobs >= minp and nobs == 1:
                        out[r, i] = np.nan
                    else:
                        out[r, i] = np.nan
        return out

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        if self.over is None:
            return f"{self.x!r}.{self.how}(across='symbols')"
        return f"{self.x!r}.{self.how}({self.over!r}{'' if self.min_count is None else f', min_count={self.min_count}'})"


@dataclass(eq=False)
class Ewm(Expr):
    """
    Per row along time, the exponentially weighted mean as pandas' ewm(adjust=False).mean(): s = (1 - alpha) * s +
    alpha * x at each value, starting at the first value (or at `start`); a NaN value keeps s (pandas' ignore_na=True).
    """

    x: Expr  # - value smoothed
    alpha: float  # - weight of the newest value, 2 / (span + 1) for a span
    start: float = np.nan  # - value before the first (NaN: the first value)

    def evaluate(self, data: Any) -> np.ndarray:
        v = np.ascontiguousarray(np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars)))  # fmt: skip
        return ewm_kernel(v, float(self.alpha), float(self.start))

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.ewm(alpha={self.alpha})"


@dataclass(eq=False)
class HalflifeEwm(Expr):
    """
    Per row along time, pandas' ewm(halflife=...) with its defaults (adjust=True, ignore_na=False): the mean, or with
    `how` "std" the standard deviation (bias=False). The halflife is counted in the data's bars. Before `min_count`
    values the result is NaN (pandas' min_periods).
    """

    x: Expr  # - value smoothed
    halflife: Length  # - time for a weight to halve, e.g. "90d"
    how: str = "mean"  # - "mean" or "std"
    min_count: int = 0  # - values seen before a result

    def evaluate(self, data: Any) -> np.ndarray:
        v = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))
        rolled = pd.DataFrame(v.T).ewm(halflife=self.halflife.ns / data.bar_ns, min_periods=self.min_count)
        return (rolled.std() if self.how == "std" else rolled.mean()).to_numpy().T

    def std(self, over: str | None = None, across: str | None = None, min_count: int | None = None) -> Expr:
        # - x.ewm(halflife=...).std(): the weighted standard deviation; with over= or across=, the std of the mean
        if self.how == "mean" and over is None and across is None:
            return HalflifeEwm(self.x, self.halflife, "std", self.min_count)
        return super().std(over, across, min_count)

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        least = f", min_count={self.min_count}" if self.min_count else ""
        return f"{self.x!r}.ewm(halflife={self.halflife.text!r}{least}){'.std()' if self.how == 'std' else ''}"


@dataclass(eq=False)
class RollingCorr(Expr):
    """
    Per row along time, pandas' rolling correlation of two values over the bars of the last `over`, with at least
    `min_count` bars where both have a value (None: the window's bars).
    """

    x: Expr  # - first value
    y: Expr  # - second value
    over: Length  # - window of time, e.g. "90d"
    min_count: int | None = None  # - fewest bars with both values for a result (None: the window's bars)

    def evaluate(self, data: Any) -> np.ndarray:
        n = self.over.bars(data.bar_ns)
        shape = (data.n_symbols, data.bars)
        a = pd.DataFrame(np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), shape).T)
        b = pd.DataFrame(np.broadcast_to(np.asarray(data.value(self.y), dtype=np.float64), shape).T)
        return a.rolling(n, min_periods=self.min_count).corr(b).to_numpy().T

    def children(self) -> tuple[Expr, ...]:
        return (self.x, self.y)

    def __repr__(self) -> str:
        return f"{self.x!r}.corr({self.y!r}, over={self.over.text!r}, min_count={self.min_count})"


@dataclass(eq=False)
class RollingCov(Expr):
    """
    Per row along time, pandas' rolling covariance (ddof=1) of two values over the bars of the last `over`, with at
    least `min_count` bars (None: the window's bars), to the bit: pandas' cov_func, (mean of x y - mean of x x mean of
    y) x n / (n - 1) over the n bars where both have a value, its means rolled as pandas rolls them (Aggregate.rolled).
    """

    x: Expr  # - first value
    y: Expr  # - second value
    over: Length  # - window of time, e.g. "30d"
    min_count: int | None = None  # - fewest bars in the window for a result (None: the window's bars)

    def evaluate(self, data: Any) -> np.ndarray:
        n = self.over.bars(data.bar_ns)
        shape = (data.n_symbols, data.bars)
        a = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), shape)
        b = np.broadcast_to(np.asarray(data.value(self.y), dtype=np.float64), shape)
        return RollingCov.rolled(a, b, n, n if self.min_count is None else self.min_count)

    @staticmethod
    def rolled(a: np.ndarray, b: np.ndarray, window: int, least: int) -> np.ndarray:
        # - pandas pairs the two (x + 0 * y), then turns infinities into NaN (_prep_values)
        with np.errstate(invalid="ignore"):
            x, y = a + 0.0 * b, b + 0.0 * a
        x, y = np.where(np.isinf(x), np.nan, x), np.where(np.isinf(y), np.nan, y)
        both = (~np.isnan(x + y)).astype(np.float64)
        with np.errstate(all="ignore"):
            # - the product is rolled as it is (pandas does not turn its infinities into NaN)
            mean_xy = Aggregate.rolled_moments(np.ascontiguousarray(x * y), window, least, 1)
            mean_x = Aggregate.rolled_moments(x, window, least, 1)
            mean_y = Aggregate.rolled_moments(y, window, least, 1)
            count = Aggregate.rolled_moments(both, window, 0, 0)
            return (mean_xy - mean_x * mean_y) * (count / (count - 1))

    def children(self) -> tuple[Expr, ...]:
        return (self.x, self.y)

    def __repr__(self) -> str:
        return f"{self.x!r}.cov({self.y!r}, over={self.over.text!r}, min_count={self.min_count})"


@dataclass(eq=False)
class Corr(Expr):
    """
    Per bar, the correlation (Pearson's) of two values over the rows of the first one's set where both have a value.
    """

    x: Expr  # - first value
    y: Expr  # - second value

    def evaluate(self, data: Any) -> np.ndarray:
        # - from the deviations from the means, as pandas: equal values have no spread and give NaN, where
        # - mean(ab) - mean(a) mean(b) leaves float noise
        a = Across.values(data, self.x)
        b = np.broadcast_to(np.asarray(data.value(self.y), dtype=np.float64), a.shape)
        both = ~np.isnan(a) & ~np.isnan(b)
        n = both.sum(axis=0)
        with np.errstate(all="ignore"):
            da = np.where(both, a - np.where(both, a, 0.0).sum(axis=0) / n, 0.0)
            db = np.where(both, b - np.where(both, b, 0.0).sum(axis=0) / n, 0.0)
            r = (da * db).sum(axis=0) / np.sqrt((da * da).sum(axis=0) * (db * db).sum(axis=0))
        return np.where(n >= 2, r, np.nan)[None, :]

    def children(self) -> tuple[Expr, ...]:
        return (self.x, self.y)

    def __repr__(self) -> str:
        return f"{self.x!r}.corr({self.y!r}, across='symbols')"


@dataclass(eq=False)
class Clip(Expr):
    """
    A value kept within `lower` and `upper` (numbers or expressions; None: no limit). NaN stays NaN, and a NaN limit
    limits nothing, as pandas' clip.
    """

    x: Expr  # - value clipped
    lower: Any = None  # - lowest value kept
    upper: Any = None  # - highest value kept

    def evaluate(self, data: Any) -> np.ndarray:
        v = np.asarray(data.value(self.x), dtype=np.float64)
        if self.lower is not None:
            lo = np.asarray(data.value(self.lower), dtype=np.float64)
            v = np.where(v < lo, lo, v)
        if self.upper is not None:
            hi = np.asarray(data.value(self.upper), dtype=np.float64)
            v = np.where(v > hi, hi, v)
        return v

    def children(self) -> tuple[Expr, ...]:
        return tuple(e for e in (self.x, self.lower, self.upper) if isinstance(e, Expr))

    def __repr__(self) -> str:
        return f"{self.x!r}.clip({self.lower!r}, {self.upper!r})"


@dataclass(eq=False)
class FFill(Expr):
    """
    Per row, a NaN replaced by the last value before it.
    """

    x: Expr  # - value filled

    def evaluate(self, data: Any) -> np.ndarray:
        v = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))
        return pd.DataFrame(v.T).ffill().to_numpy().T

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.ffill()"


@dataclass(eq=False)
class BetweenTime(Expr):
    """
    A value on the bars whose open time of day lies from `start` to `end`, both included, NaN on the others, as
    pandas' between_time. A `start` after `end` takes the times across midnight. Times in `tz` (None: UTC).
    """

    x: Expr  # - value kept
    start: str  # - first time of day, "HH:MM" or "HH:MM:SS"
    end: str  # - last time of day
    tz: str | None = None  # - time zone the times are in, e.g. "America/New_York"

    def evaluate(self, data: Any) -> np.ndarray:
        index = pd.DatetimeIndex(data.grid).tz_localize("UTC")
        if self.tz is not None:
            index = index.tz_convert(self.tz)
        seconds = index.hour * 3600 + index.minute * 60 + index.second
        a, b = (datetime.time.fromisoformat(t) for t in (self.start, self.end))
        a, b = a.hour * 3600 + a.minute * 60 + a.second, b.hour * 3600 + b.minute * 60 + b.second
        inside = np.asarray((seconds >= a) & (seconds <= b) if a <= b else (seconds >= a) | (seconds <= b))
        v = np.asarray(data.value(self.x), dtype=np.float64)
        return np.where(inside[None, :], v, np.nan)

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.between_time({self.start!r}, {self.end!r}, tz={self.tz!r})"


class GroupBy:
    """
    A value grouped by `key`, as pandas' groupby:

      1. An Instrument field ("base", "quote", "exchange", ...): per bar, across the rows of the value's set with the
         same field value. Methods: all, any, count, sum, mean, min, max, median. Each row gets its group's result.
      2. A part of the bar's open time, as pandas' DatetimeIndex names it ("hour", "date", "dayofweek", "minute",
         ...): per row, along time over the bars with the same part, up to the bar. Methods: ewm, max, min, sum,
         count. groupby("date").max() at a bar reads that day's bars up to it, never later ones.
    """

    ACROSS = ("all", "any", "count", "sum", "mean", "min", "max", "median")  # - methods across rows
    # - parts of the time a value is grouped by, as pandas' DatetimeIndex names them ("date": the day)
    TIME = ("date", "year", "quarter", "month", "day", "dayofweek", "dayofyear", "hour", "minute", "second")
    ALONG = ("max", "min", "sum", "count")  # - methods along time, besides ewm

    def __init__(self, x: Expr, key: str) -> None:
        from jet.expressions import instrument_fields

        self.x, self.key = x, key
        self.across = key in instrument_fields()
        if not self.across and key not in self.TIME:
            raise ValueError(f"groupby({key!r}): an Instrument field ({', '.join(sorted(instrument_fields()))}) or a part of the time (hour, date, dayofweek, ...)")  # fmt: skip

    def __getattr__(self, how: str) -> Any:
        if how.startswith("_"):
            raise AttributeError(how)
        names = self.ACROSS if self.across else self.ALONG
        if how not in names:
            raise AttributeError(f"groupby({self.key!r}) has no {how}(): it has {', '.join(names)}{'' if self.across else ', ewm'}")  # fmt: skip
        return lambda: (AcrossGroups if self.across else AlongGroups)(self.x, self.key, how)

    def ewm(self, alpha: float, start: float = np.nan) -> "Expr":
        """
        Per row and group, the value smoothed along time: s = s + alpha * (x - s) at each bar of the group with a
        value, `start` before the first.
        """
        if self.across:
            raise AttributeError(f"groupby({self.key!r}).ewm: ewm works along time, by a part of the time")
        return AlongGroups(self.x, self.key, "ewm", alpha, start)


@dataclass(eq=False)
class AcrossGroups(Expr):
    """
    Per bar, a result over the rows of a set sharing an Instrument field (GroupBy, 1), given to each of those rows.
    """

    x: Expr  # - value grouped
    key: str  # - Instrument field the rows are grouped by
    how: str  # - one of GroupBy.ACROSS

    HOW = {"sum": 0, "mean": 1, "count": 2, "min": 3, "max": 4, "all": 5, "any": 6}  # - kernel code of each method

    def evaluate(self, data: Any) -> np.ndarray:
        rows = Across.rows(data, self.x)
        raw = np.broadcast_to(np.asarray(data.value(self.x)), rows.shape)
        keys = np.array([None if i is None else getattr(i, self.key) for i in data.instruments()], dtype=object)
        _, group = np.unique(keys.astype(str), return_inverse=True)
        if self.how in self.HOW:
            out = across_groups(raw.astype(np.float64, copy=False), rows, group.astype(np.int64), int(group.max()) + 1, self.HOW[self.how])  # fmt: skip
            return out.astype(np.bool_) if self.how in ("all", "any") else out
        # - median
        v = np.where(rows, raw.astype(np.float64), np.nan)
        by_row = getattr(pd.DataFrame(v).groupby(group), self.how)().to_numpy()[group]
        return np.where(rows, by_row.astype(np.float64), np.nan)

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.groupby({self.key!r}).{self.how}()"


@dataclass(eq=False)
class AlongGroups(Expr):
    """
    Per row, a result along time over the bars sharing a part of their open time (GroupBy, 2), up to each bar.

    Over a value held at times (x.at(...)), only the bars where a value is taken count: target.at("1h +44min +59s")
    .groupby("hour").ewm(...) on 1m bars steps once per hour of the day, not at each of its 60 bars. A non-number
    taken there does not step.
    """

    x: Expr  # - value grouped
    key: str  # - part of the time: "hour", "date", ...
    how: str  # - "ewm" or one of GroupBy.ALONG
    alpha: float = np.nan  # - ewm's step towards each value
    start: float = np.nan  # - ewm's value before the first

    HOW = {"ewm": 0, "max": 1, "min": 2, "sum": 3, "count": 4}  # - kernel code of each method

    def evaluate(self, data: Any) -> np.ndarray:
        from jet.runvalues import Held

        # - over a value held at times (x.at(...)), the steps are at the bars a value is taken only
        raw = self.x.taken(data)[0] if isinstance(self.x, Held) else data.value(self.x)
        v = np.ascontiguousarray(np.broadcast_to(np.asarray(raw, dtype=np.float64), (data.n_symbols, data.bars)))
        if self.key == "date":
            part = data.grid // DAY
        else:
            part = np.asarray(getattr(pd.DatetimeIndex(data.grid), self.key))
        _, group = np.unique(part, return_inverse=True)
        return along_groups(v, group.astype(np.int64), int(group.max()) + 1, self.HOW[self.how], float(self.alpha), float(self.start))  # fmt: skip

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        what = f"ewm(alpha={self.alpha}, start={self.start})" if self.how == "ewm" else f"{self.how}()"
        return f"{self.x!r}.groupby({self.key!r}).{what}"


@dataclass(eq=False)
class DaysUntil(Expr):
    """
    Per row and bar, the days from the bar's date to the row's next date in a frame's `on` column (0 on that date),
    the frame's rows matched to the row by its Instrument field `by`. NaN when there is no next date, and outside the
    rows of the set.
    """

    rows: Expr  # - the set
    frame: pd.DataFrame  # - dated records, e.g. events
    on: str  # - column of the frame with the dates
    by: str = "symbol"  # - column of the frame matched to the row's Instrument field of that name

    def evaluate(self, data: Any) -> np.ndarray:
        from jet.sets import Instruments

        days = pd.to_datetime(self.frame[self.on]).dt.tz_localize(None).values.astype("datetime64[D]").astype(np.int64)  # fmt: skip
        by_key: dict[str, np.ndarray] = {}
        for key, part in pd.Series(days).groupby(self.frame[self.by].astype(str).to_numpy()):
            by_key[key] = np.unique(part.to_numpy())
        bar_day = data.grid // DAY
        out = np.full((data.n_symbols, data.bars), np.nan)
        for c, i in enumerate(data.instruments()):
            dates = None if i is None else by_key.get(str(getattr(i, self.by)))
            if dates is None:
                continue
            j = np.searchsorted(dates, bar_day, side="left")
            has = j < len(dates)
            out[c, has] = dates[j[has]] - bar_day[has]
        return np.where(Instruments.mask_of(data, self.rows), out, np.nan)

    def children(self) -> tuple[Expr, ...]:
        return (self.rows,)

    def __repr__(self) -> str:
        return f"{self.rows!r}.days_until(<frame>, on={self.on!r}, by={self.by!r})"


@njit(cache=True)
def across_groups(v, rows, group, n_groups, how):
    # - per bar, over the rows in `rows` (NaN values skipped), each group's result given to its rows, as pandas'
    # - DataFrame(v).groupby(group) gives it. how: 0 sum, 1 mean, 2 count, 3 min, 4 max, 5 all (min == 1 and a
    # - value), 6 any (max == 1). Sums add the rows in order with pandas' compensation (group_sum, group_mean), so
    # - they are equal to the last bit. Outside `rows`: NaN, or 0 (false) for all / any.
    n, bars = v.shape
    out = np.empty((n, bars))
    block = 256  # - bars at a time, so a row's values are read in order
    acc = np.zeros((n_groups, block))
    comp = np.zeros((n_groups, block))
    nobs = np.zeros((n_groups, block), dtype=np.int64)
    for k0 in range(0, bars, block):
        m = min(block, bars - k0)
        acc[:, :m] = 0.0
        comp[:, :m] = 0.0
        nobs[:, :m] = 0
        for i in range(n):
            g = group[i]
            for j in range(m):
                x = v[i, k0 + j]
                if not rows[i, k0 + j] or x != x:
                    continue
                nobs[g, j] += 1
                if how <= 1:
                    y = x - comp[g, j]
                    t = acc[g, j] + y
                    comp[g, j] = t - acc[g, j] - y
                    if comp[g, j] != comp[g, j]:
                        # - an infinite value: pandas drops the compensation so the sum stays infinite
                        comp[g, j] = 0.0
                    acc[g, j] = t
                elif how == 3 or how == 5:
                    if nobs[g, j] == 1 or x < acc[g, j]:
                        acc[g, j] = x
                elif how == 4 or how == 6:
                    if nobs[g, j] == 1 or x > acc[g, j]:
                        acc[g, j] = x
        for i in range(n):
            g = group[i]
            for j in range(m):
                c = nobs[g, j]
                if not rows[i, k0 + j]:
                    r = 0.0 if how >= 5 else np.nan
                elif how == 0:
                    r = acc[g, j]
                elif how == 1:
                    r = acc[g, j] / c if c > 0 else np.nan
                elif how == 2:
                    r = float(c)
                elif how <= 4:
                    r = acc[g, j] if c > 0 else np.nan
                else:
                    r = 1.0 if c > 0 and acc[g, j] == 1.0 else 0.0
                out[i, k0 + j] = r
    return out


@njit(cache=True)
def along_groups(v, group, n_groups, how, alpha, start):
    # - per row, along time: each group's state is updated at its bars and read there. how: 0 ewm, 1 max, 2 min,
    # - 3 sum, 4 count. ewm starts at `start`; the others start empty (NaN, count 0) and skip NaN values.
    rows, bars = v.shape
    out = np.full((rows, bars), np.nan)
    for c in range(rows):
        state = np.full(n_groups, start if how == 0 else np.nan)
        count = np.zeros(n_groups)
        for k in range(bars):
            g = group[k]
            x = v[c, k]
            if not np.isnan(x):
                s = state[g]
                if how == 0:
                    state[g] = x if np.isnan(s) else s + alpha * (x - s)
                elif how == 1:
                    state[g] = x if np.isnan(s) or x > s else s
                elif how == 2:
                    state[g] = x if np.isnan(s) or x < s else s
                elif how == 3:
                    state[g] = x if np.isnan(s) else s + x
                count[g] += 1
            out[c, k] = count[g] if how == 4 else state[g]
    return out


@njit(cache=True)
def ewm_kernel(v, alpha, start):
    # - per row along time: s = (1 - alpha) * s + alpha * x at each value (pandas' order), NaN values keep s
    rows, bars = v.shape
    out = np.full((rows, bars), np.nan)
    for c in range(rows):
        s = start
        for k in range(bars):
            x = v[c, k]
            if not np.isnan(x):
                s = x if np.isnan(s) else (1.0 - alpha) * s + alpha * x
            out[c, k] = s
    return out
