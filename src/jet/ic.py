"""
The information coefficient of a value, for research: x.ic(targets)(data) ranks a value against returns ahead
(x.forward(...)) along time per symbol, or with across="symbols" across the rows of its set at each bar; both also
over all (bar, row) observations at once.
"""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from jet.expressions import Expr, Forward
from jet.lengths import Length

@dataclass(eq=False)
class IC:
    """
    The information coefficient of `x` against each target, computed when called on data: res = f.ic(r)(data).
    Not an expression: a chain cannot read it. A trigger is written with iff: iff(s, f).ic(r), where the NaN outside
    the trigger are not observations.

      1. across=None: per symbol, the Spearman correlation of its (bar, value) pairs over time; with `over` also over the
         bars of the last `over` at each bar; with aggregate="mean" the summary is the mean across symbols per target.
      2. across="symbols": at each bar, the Spearman correlation across the rows of the set (the cross-sectional IC).

    Every IC is NaN when computed from fewer than `min_count` pairs (at least 2): a symbol's pairs along time, those in
    a rolling window, a bar's symbols across symbols, all observations pooled.
    """

    x: Expr  # - the value ranked, e.g. a feature or an indicator
    targets: Expr | list[Expr]  # - one target or several, e.g. close.forward("1d")
    across: str | None = None  # - "symbols": across the set's rows at each bar; None: per symbol along time
    over: Any = None  # - along time: the window of a rolling IC per symbol, e.g. "90d" (None: none)
    aggregate: str | None = None  # - along time: "mean", the summary as the mean IC across symbols per target
    min_count: int | None = None  # - fewest pairs an IC is computed from (None: 2, the fewest a correlation takes)

    def __post_init__(self) -> None:
        from jet.methods import Across

        self.targets = [self.targets] if isinstance(self.targets, Expr) else list(self.targets)
        if not self.targets:
            raise ValueError("ic(...) has no targets: a generator, (... for k in ...), is empty after its first use; write the targets as a list, [... for k in ...]")  # fmt: skip
        self.over = Length.of(self.over)
        if self.across is not None:
            Across.check(self.across, "ic")
            if self.over is not None or self.aggregate is not None:
                raise ValueError("ic(across='symbols') takes no over= or aggregate=: its rolling mean's window is res.summary(over=...)")  # fmt: skip
        if self.aggregate not in (None, "mean"):
            raise ValueError(f"ic(aggregate={self.aggregate!r}): 'mean' is the one aggregate built")
        if self.min_count is not None and self.min_count < 2:
            raise ValueError(f"ic(min_count={self.min_count}): a correlation takes at least 2 pairs")

    def __call__(self, data: Any) -> "ICResult":
        need = self.min_count or 2
        F = self.x(data)
        f = F.to_numpy(dtype=np.float64)
        cross_sectional_ic, pearson, pooled, lags, along, rolling = {}, {}, {}, {}, {}, {}
        for target, label in zip(self.targets, IC.labels(self.targets)):
            R = target(data)
            r = R.to_numpy(dtype=np.float64)
            both = (F.notna() & R.notna()).to_numpy()
            bars, rows = np.nonzero(both)
            pooled[label] = {"ic": IC.spearman(f[bars, rows], r[bars, rows], need), "n": len(bars)}
            # - neighbouring bars of a return over h bars share h - 1 of them
            lags[label] = max((n.length.bars(data.bar_ns) for n in target.nodes() if isinstance(n, Forward)), default=1) - 1  # fmt: skip
            if self.across == "symbols":
                fb, rb = np.where(both, f, np.nan), np.where(both, r, np.nan)
                cross_sectional_ic[label] = pd.Series(IC.across_rows(fb, rb, need), index=F.index)
                pearson[label] = pd.Series(IC.pearson_rows(fb, rb, need), index=F.index)
                if cross_sectional_ic[label].notna().sum() == 0:
                    warnings.warn(f"{self!r}: no bar has {need} symbols with values to rank across; the IC of each symbol along time is ic(...) without across=", stacklevel=2)  # fmt: skip
                continue
            for k, symbol in enumerate(F.columns):
                ok = both[:, k]
                if not ok.any():
                    continue
                along[(symbol, label)] = IC.along_time(f[ok, k], r[ok, k], lags[label], need)
                if self.over is not None:
                    fk, rk = np.where(ok, f[:, k], np.nan), np.where(ok, r[:, k], np.nan)
                    rolling[(symbol, label)] = IC.rolling_spearman(fk, rk, self.over.bars(data.bar_ns), need)
        # - symbol by symbol, each with its targets in the order given
        keys = sorted(along, key=lambda key: list(F.columns).index(key[0]))
        index = pd.MultiIndex.from_arrays([[s for s, _ in keys], [t for _, t in keys]], names=["symbol", "target"])
        return ICResult(
            self.across,
            pd.DataFrame.from_dict(pooled, orient="index").astype({"n": np.int64}),
            pd.Series(lags, dtype=np.int64),
            cross_sectional_ic=pd.DataFrame(cross_sectional_ic) if self.across == "symbols" else None,
            _pearson=pd.DataFrame(pearson) if self.across == "symbols" else None,
            time_series_ic=None if self.across == "symbols" else pd.DataFrame([along[key] for key in keys], index=index).astype({"n": np.int64}),  # fmt: skip
            rolling_ic=pd.DataFrame(np.column_stack(list(rolling.values())), index=F.index, columns=pd.MultiIndex.from_tuples(list(rolling), names=["symbol", "target"])) if rolling else None,  # fmt: skip
            over=self.over,
            aggregate=self.aggregate,
        )

    @staticmethod
    def name_of(target: Expr) -> str:
        """
        A target's name: the length of the returns ahead it reads ("2h", "1d after 9d") when they all have one length
        and start, e.g. a net return close.forward("1d") - fees.forward("1d"); otherwise its repr.
        """
        aheads = {(str(n.length), n.after and str(n.after)) for n in target.nodes() if isinstance(n, Forward)}
        if len(aheads) == 1:
            length, after = aheads.pop()
            return length if after is None else f"{length} after {after}"
        return repr(target)

    @staticmethod
    def labels(targets: list[Expr]) -> list[str]:
        """
        Each target's label, its name (IC.name_of); a name several targets share is numbered from the second one on:
        "1d", "1d (2)".
        """
        names = [IC.name_of(target) for target in targets]
        return [name if k == 0 else f"{name} ({k + 1})" for name, k in ((name, names[:i].count(name)) for i, name in enumerate(names))]  # fmt: skip

    @staticmethod
    def across_rows(f: np.ndarray, r: np.ndarray, need: int = 2) -> np.ndarray:
        """
        Per bar (row of `f` and `r`, NaN where either has no value), the Spearman correlation across columns: pandas
        ranks with average ties, then Pearson of the ranks. NaN where fewer than `need` pairs or the ranks do not vary.
        """
        return IC.pearson_rows(pd.DataFrame(f).rank(axis=1).to_numpy(), pd.DataFrame(r).rank(axis=1).to_numpy(), need)

    @staticmethod
    def pearson_rows(a: np.ndarray, b: np.ndarray, need: int = 2) -> np.ndarray:
        """
        Per row of `a` and `b` (NaN in both where either has no value), the Pearson correlation across columns. NaN
        where fewer than `need` pairs or a side does not vary.
        """
        count = np.isfinite(a).sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = a - np.nansum(a, axis=1, keepdims=True) / count
            b = b - np.nansum(b, axis=1, keepdims=True) / count
            out = np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
        return np.where(count[:, 0] >= need, out, np.nan)

    @staticmethod
    def along_time(f: np.ndarray, r: np.ndarray, lag: int, need: int = 2) -> dict[str, float]:
        """
        One symbol's IC over its pairs in time order: ic, the Spearman correlation, is the mean over the pairs of
        z = the product of the two ranks (pandas, average ties) each less its mean and over its population std; t is
        that mean over its standard error (std of z with ddof=1 over sqrt(n)), nw_t the same with a Newey-West
        standard error over `lag` lags. pearson is the Pearson correlation of the values themselves, a pair counted by
        how far it moved. NaN with fewer than `need` pairs or ranks (values, for pearson) that do not vary.
        """
        n = len(f)
        pearson = float(IC.pearson_rows(f[None, :], r[None, :], max(need, 2))[0]) if n else np.nan
        a = pd.Series(f).rank().to_numpy()
        b = pd.Series(r).rank().to_numpy()
        a, b = a - a.mean(), b - b.mean()
        sa, sb = np.sqrt(a @ a / n) if n else 0.0, np.sqrt(b @ b / n) if n else 0.0
        if n < max(need, 2) or sa == 0 or sb == 0:
            return {"ic": np.nan, "pearson": pearson, "n": n, "t": np.nan, "nw_t": np.nan}
        z = a * b / (sa * sb)
        sd = z.std(ddof=1)
        return {
            "ic": float(z.mean()),
            "pearson": pearson,
            "n": n,
            "t": float(z.mean() / sd * np.sqrt(n)) if sd > 0 else np.nan,
            "nw_t": IC.newey_west_t(z, lag),
        }

    @staticmethod
    @njit(cache=True, nogil=True)
    def rolling_spearman(f: np.ndarray, r: np.ndarray, k: int, need: int = 2) -> np.ndarray:
        """
        At each bar, the Spearman correlation (average ranks for ties) of the pairs at the last `k` bars, NaN where `f`
        or `r` is. Given from the bar where the window first spans k bars from the first pair; NaN with fewer than
        `need` pairs or ranks that do not vary.
        """
        n = len(f)
        out = np.full(n, np.nan)
        first = -1
        for j in range(n):
            if not (np.isnan(f[j]) or np.isnan(r[j])):
                first = j
                break
        if first < 0:
            return out
        values = np.empty((2, k))
        ranks = np.empty((2, k))
        for j in range(first + k - 1, n):
            m = 0
            for i in range(j - k + 1, j + 1):
                if not (np.isnan(f[i]) or np.isnan(r[i])):
                    values[0, m] = f[i]
                    values[1, m] = r[i]
                    m += 1
            if m < max(need, 2):
                continue
            for s in range(2):
                order = np.argsort(values[s, :m])
                i = 0
                while i < m:
                    e = i
                    while e + 1 < m and values[s, order[e + 1]] == values[s, order[i]]:
                        e += 1
                    for q in range(i, e + 1):
                        ranks[s, order[q]] = (i + e) / 2.0 + 1.0
                    i = e + 1
            c = (m + 1) / 2.0
            ab, aa, bb = 0.0, 0.0, 0.0
            for i in range(m):
                da, db = ranks[0, i] - c, ranks[1, i] - c
                ab += da * db
                aa += da * da
                bb += db * db
            if aa > 0 and bb > 0:
                out[j] = ab / np.sqrt(aa * bb)
        return out

    @staticmethod
    def spearman(a: np.ndarray, b: np.ndarray, need: int = 2) -> float:
        """
        Spearman correlation of paired values: pandas ranks with average ties, then Pearson of the ranks. NaN with
        fewer than `need` pairs or ranks that do not vary.
        """
        if len(a) < max(need, 2):
            return np.nan
        ra = pd.Series(a).rank().to_numpy() - (len(a) + 1) / 2
        rb = pd.Series(b).rank().to_numpy() - (len(b) + 1) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))

    @staticmethod
    def newey_west_t(x: np.ndarray, lag: int) -> float:
        """
        t-statistic of the mean of `x` with a Newey-West standard error (Bartlett kernel, population variance) over
        `lag` lags. NaN with fewer than 2 values or zero variance.
        """
        n = len(x)
        if n < 2:
            return np.nan
        e = x - x.mean()
        s = e @ e / n
        for j in range(1, min(lag, n - 1) + 1):
            s += 2.0 * (1.0 - j / (lag + 1.0)) * (e[j:] @ e[:-j]) / n
        return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan

    def __repr__(self) -> str:
        extra = "".join(f", {k}={v!r}" for k, v in (("across", self.across), ("over", self.over and str(self.over)), ("aggregate", self.aggregate), ("min_count", self.min_count)) if v is not None)  # fmt: skip
        return f"{self.x!r}.ic({self.targets!r}{extra})"


@dataclass
class ICResult:
    """
    IC of a value against its targets, along time per symbol or across symbols. A target is labelled by its name
    (IC.labels: "2h", "1d after 9d", "1d (2)" for the second target named "1d").
    """

    across: str | None  # - "symbols": the cross-sectional IC; None: per symbol along time
    pooled: pd.DataFrame  # - targets x (ic, n): Spearman over all observations, and their count
    lags: pd.Series  # - targets: Newey-West lag, the bars of the target's return ahead - 1 (0 without forward)
    cross_sectional_ic: pd.DataFrame | None = None  # - across="symbols", bars x targets: Spearman across the set's rows
    # - across="symbols", bars x targets: Pearson across the set's rows (the summary's pearson)
    _pearson: pd.DataFrame | None = None
    time_series_ic: pd.DataFrame | None = None  # - along time, (symbol, target) x (ic, pearson, n, t, nw_t) (IC.along_time)
    rolling_ic: pd.DataFrame | None = None  # - along time with over, bars x (symbol, target): IC.rolling_spearman
    over: Length | None = None  # - along time: the rolling IC's window
    aggregate: str | None = None  # - along time: "mean", the summary as the mean across symbols

    title_color = "mediumseagreen"  # - the chart's titles, read on the dark and the light theme

    def summary(self, chart: bool = True, over: str | None = None) -> pd.DataFrame:
        """
        Along time: per (symbol, target) with an ic, ic, pearson, n, t, nw_t (IC.along_time; all rows, with their n,
        in res.time_series_ic); with aggregate="mean", per target the mean ic and pearson across the symbols that have
        an ic and their count. The chart: the ic of each symbol and target as a heatmap, and with ic(..., over=) each symbol's rolling
        IC.

        Across symbols: per target mean, std (ddof=1), ir = mean / std, t = ir x sqrt(n) and Newey-West t of the
        cross-sectional IC over its n bars, pearson the mean of each bar's Pearson correlation across the rows (a row
        counted by how far it moved: far below the mean, the largest moves go against the ranking), the pooled IC and
        its count. The chart: the mean IC of each target and each
        target's cumulative cross-sectional IC and its rolling mean over `over` (default "30d").
        """
        if self.across is None:
            if over is not None:
                raise ValueError("along time the rolling IC's window is ic(..., over=...), not summary(over=...)")
            # - a symbol without an ic (fewer than min_count pairs) is in res.time_series_ic only, with its n
            table = self.time_series_ic.dropna(subset=["ic"])
            if self.aggregate == "mean":
                table = table.groupby(level="target", sort=False).agg(ic=("ic", "mean"), pearson=("pearson", "mean"), symbols=("ic", "count"))  # fmt: skip
            if chart:
                self.chart()
            return table
        rows = {}
        for label in self.cross_sectional_ic.columns:
            x = self.cross_sectional_ic[label].dropna().to_numpy()
            n = len(x)
            mean = float(x.mean()) if n else np.nan
            std = float(x.std(ddof=1)) if n > 1 else np.nan
            ir = mean / std if std > 0 else np.nan
            p = self._pearson[label].dropna().to_numpy()
            rows[label] = {
                "mean": mean,
                "pearson": float(p.mean()) if len(p) else np.nan,
                "std": std,
                "ir": ir,
                "t": ir * np.sqrt(n),
                "nw_t": IC.newey_west_t(x, int(self.lags[label])),
                "n": n,
                "pooled_ic": self.pooled.loc[label, "ic"],
                "pooled_n": self.pooled.loc[label, "n"],
            }
        if chart:
            self.chart(over)
        return pd.DataFrame.from_dict(rows, orient="index")

    def chart(self, over: str | None = None) -> None:
        """
        Along time: a heatmap of the ic of each symbol (rows) and target (columns); with ic(..., over=) a plot per
        symbol, two in a row, of its rolling IC, a line per target.

        Across symbols: with two targets or more, the mean cross-sectional IC of each target as bars with its t above,
        as xfactor's "mean rank-ic by horizon". Then a plot per target, two in a row (one target: the whole width),
        titled by the target's name, mean IC and t: the cross-sectional IC's rolling mean over `over` (a time, e.g.
        "90d"; default "30d") as a line on the left axis, over its cumulative sum as a shaded area on the right axis,
        both axes with 0 at the same height.

        Colours come from the current matplotlib style, so the chart follows the notebook's dark or light theme.
        """
        if self.across is None:
            self.along_time_chart()
        else:
            self.cross_sectional_chart("30d" if over is None else over)

    def along_time_chart(self) -> None:
        import matplotlib.pyplot as plt

        table = self.time_series_ic
        if table is None or table.empty:
            return
        ic = table["ic"].unstack("target")
        ic = ic.loc[table.index.get_level_values("symbol").unique(), table.index.get_level_values("target").unique()]
        # - largest sum of ic over the targets on top; a symbol with no ic (fewer than 2 pairs) is in the table only
        total = ic.sum(axis=1, min_count=1)
        ic = ic.loc[total.dropna().sort_values(ascending=False, kind="stable").index]
        if not ic.empty:
            self.heatmap(ic)
        if self.rolling_ic is not None:
            self.rolling_plots(list(ic.index), list(ic.columns))
        # - shown, not returned: a notebook would draw a returned figure a second time
        plt.show()

    def heatmap(self, ic: pd.DataFrame) -> None:
        """
        ic of each symbol (rows) and target (columns) in cells of about 0.5 x 0.3 inch, each with its value.
        """
        import matplotlib.pyplot as plt

        rows, columns = ic.shape
        labels, fonts = ICResult.drawable([str(symbol) for symbol in ic.index])
        values = ic.to_numpy()
        limit = float(np.nanmax(np.abs(values))) or 1.0
        # - target names above the cells, and below too on a tall heatmap; turned upright past 6 targets
        turned, below = columns > 6, rows > 25
        names = (0.12 * max(len(str(c)) for c in ic.columns) if turned else 0.3) + 0.15
        fig = plt.figure(figsize=(2.6 + 0.5 * columns, 0.3 * rows + names * (1 + below) + 0.45), layout="constrained")
        heat = fig.add_subplot()
        image = heat.imshow(values, cmap="RdYlGn", vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
        heat.set_xticks(range(columns), list(ic.columns), fontsize=8, rotation=90 if turned else 0)
        heat.tick_params(axis="x", top=True, labeltop=True, bottom=below, labelbottom=below)
        heat.set_yticks(range(rows), labels, fontsize=7, fontfamily=list(plt.rcParams["font.family"]) + fonts)
        heat.grid(False)
        colors = image.cmap(image.norm(values))
        for (y, x), value in np.ndenumerate(values):
            if np.isfinite(value):
                # - white on the dark ends of the colour map, black on its light middle
                light = colors[y, x, :3] @ np.array([0.299, 0.587, 0.114]) > 0.5
                heat.text(x, y, f"{value:.3f}", ha="center", va="center", fontsize=6, color="black" if light else "white")  # fmt: skip
        # - a colour bar of about 3 inches at the top right, however many symbols
        height = min(1.0, 3.0 / (0.3 * rows + 0.4))
        bar = fig.colorbar(image, cax=heat.inset_axes((1.04, 1.0 - height, 0.6 / (0.5 * columns + 0.6), height)))
        bar.ax.tick_params(labelsize=7)
        heat.set_title("IC by symbol, largest sum on top", fontsize=9, loc="left", color=self.title_color)

    def rolling_plots(self, symbols: list[str], targets: list[str]) -> None:
        """
        Each symbol's rolling IC over `over`, a line per target, two plots in a row (an odd last one: the whole row).
        """
        import matplotlib.pyplot as plt

        if not symbols:
            return
        labels, fonts = ICResult.drawable(symbols)
        rows = (len(symbols) + 1) // 2
        fig = plt.figure(figsize=(15, 3.0 * rows + 0.4), layout="constrained")
        fig.get_layout_engine().set(hspace=0.06, wspace=0.04)
        grid = fig.add_gridspec(rows, 2)
        colors = ICResult.target_colors(len(targets))
        for k, symbol in enumerate(symbols):
            line = fig.add_subplot(grid[k // 2, :] if k == len(symbols) - 1 and k % 2 == 0 else grid[k // 2, k % 2])
            for label, color in zip(targets, colors):
                if (symbol, label) in self.rolling_ic.columns:
                    series = self.rolling_ic[(symbol, label)].dropna()
                    line.plot(series.index, series.to_numpy(), lw=0.8, color=color, label=label)
            line.axhline(0, color="gray", lw=0.6)
            line.set_ylabel(f"IC over {self.over}", fontsize=8, color="gray")
            line.set_title(labels[k], fontsize=9, loc="left", color=self.title_color, fontfamily=list(plt.rcParams["font.family"]) + fonts)  # fmt: skip
            ICResult.dates_on(line)
            line.tick_params(axis="y", labelsize=7)
        if len(targets) > 1:
            # - one legend for the figure: every plot has the same targets in the same colours
            handles = [plt.Line2D([], [], color=color, lw=1.5) for color in colors]
            fig.legend(handles, targets, loc="outside upper center", ncols=min(len(targets), 10), fontsize=7, frameon=False)  # fmt: skip

    @staticmethod
    def target_colors(n: int) -> list[Any]:
        """
        Line colours of `n` targets: the style's own colours up to 4 targets; past that, steps along one colour scale in
        the targets' order, so neighbouring returns ahead have neighbouring colours ("cool" on a dark background,
        "viridis" on a light one).
        """
        import matplotlib
        import matplotlib.pyplot as plt

        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        if n <= min(4, len(cycle)):
            return cycle[:n]
        dark = np.mean(matplotlib.colors.to_rgb(plt.rcParams["axes.facecolor"])) < 0.5
        scale, lo, hi = ("cool", 0.0, 1.0) if dark else ("viridis", 0.0, 0.85)
        return [matplotlib.colormaps[scale](x) for x in np.linspace(lo, hi, n)]

    @staticmethod
    def drawable(texts: list[str]) -> tuple[list[str], list[str]]:
        """
        `texts` with each character that neither the plot's font nor an installed CJK font has a glyph for written as
        "?" (matplotlib would draw an empty box and warn; e.g. a symbol named in Chinese characters), and the names of
        those CJK fonts, to put after the plot's font as fallbacks.
        """
        from matplotlib import font_manager
        from matplotlib.ft2font import FT2Font

        fonts = sorted({f.name for f in font_manager.fontManager.ttflist if "CJK" in f.name})
        paths = [font_manager.findfont(font_manager.FontProperties())]
        paths += [font_manager.findfont(font_manager.FontProperties(family=name)) for name in fonts]
        faces = [FT2Font(path) for path in dict.fromkeys(paths)]
        return ["".join(c if any(f.get_char_index(ord(c)) for f in faces) else "?" for c in text) for text in texts], fonts  # fmt: skip

    def cross_sectional_chart(self, over: str) -> None:
        import matplotlib
        import matplotlib.pyplot as plt

        window = pd.Timedelta(Length.of(over).ns, unit="ns")
        labels = list(self.cross_sectional_ic.columns)
        table = self.summary(chart=False)
        color = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
        columns = 1 if len(labels) == 1 else 2
        plots = (len(labels) + columns - 1) // columns
        top = len(labels) > 1
        heights = [2.2] * top + [3.0] * plots
        fig = plt.figure(figsize=(15, sum(heights) + 0.3), layout="constrained")
        fig.get_layout_engine().set(hspace=0.06, wspace=0.04)
        grid = fig.add_gridspec(len(heights), columns, height_ratios=heights)
        if top:
            bars = fig.add_subplot(grid[0, :])
            means = table["mean"].to_numpy()
            # - a faint fill with a full-colour outline, quieter than a solid bar on the dark theme
            drawn = bars.bar(range(len(labels)), means, width=0.45, color=matplotlib.colors.to_rgba(color, 0.22), edgecolor=color, lw=1.2)  # fmt: skip
            bars.bar_label(drawn, labels=[f"t {t:.1f}" for t in table["t"]], padding=3, fontsize=8, color="gray")
            bars.set_xticks(range(len(labels)), labels, fontsize=9)
            bars.set_xlim(-0.6, len(labels) - 0.4)
            # - room above and below the bars for the t labels, inside the axes and clear of the title
            bars.margins(y=0.25)
            bars.axhline(0, color="gray", lw=0.6)
            bars.grid(axis="x", visible=False)
            bars.tick_params(axis="y", labelsize=7)
            bars.set_title("mean IC by target", fontsize=9, loc="left", color=self.title_color)
        for k, label in enumerate(labels):
            row, col = top + k // columns, k % columns
            # - an odd last target takes the whole row
            line = fig.add_subplot(grid[row, :] if columns == 2 and k == len(labels) - 1 and k % 2 == 0 else grid[row, col])  # fmt: skip
            area = line.twinx()
            ic = self.cross_sectional_ic[label].dropna()
            cum = ic.cumsum()
            area.fill_between(cum.index, cum.to_numpy(), 0.0, color="gray", alpha=0.3, lw=0)
            area.set_ylabel("cumulative IC", fontsize=8, color="gray")
            area.grid(False)
            mean = ic.rolling(window).mean()
            # - drawn once the window spans `over` from the first IC: pandas' min_periods counts values, which a
            # - sparse trigger may never reach in the window
            if len(ic):
                mean = mean[mean.index >= ic.index[0] + window]
            line.plot(mean.index, mean, color=color, lw=1.0)
            line.axhline(0, color="gray", lw=0.6)
            line.set_ylabel(f"mean IC over {over}", fontsize=8, color=color)
            line.set_xlim(area.get_xlim())
            # - the line over the area: the left axes drawn above the twin, with a see-through background
            line.set_zorder(area.get_zorder() + 1)
            line.patch.set_visible(False)
            ICResult.zero_at_same_height(line, area)
            stats = table.loc[label]
            line.set_title(f"{label}    mean IC {stats['mean']:.4f}    t {stats['t']:.1f}", fontsize=9, loc="left", color=self.title_color)  # fmt: skip
            ICResult.dates_on(line)
            for ax in (line, area):
                ax.tick_params(axis="y", labelsize=7)
        # - shown, not returned: a notebook would draw a returned figure a second time
        plt.show()

    @staticmethod
    def dates_on(ax: Any) -> None:
        """
        Dates on the x-axis as matplotlib's concise formatter writes them: the year or month once, not on every tick.
        """
        import matplotlib.dates as mdates

        # - minticks=3: with the default 5 a span under 5 years falls to months, where no interval keeps 8 ticks
        locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.tick_params(axis="x", labelsize=8)
        ax.xaxis.get_offset_text().set_fontsize(8)

    @staticmethod
    def zero_at_same_height(*axes: Any) -> None:
        """
        Widens the y-limits of `axes` (each made to include 0) so that 0 sits at the same height on all of them: the
        share of each axis below 0 becomes the largest one among them.
        """
        limits = [(min(lo, 0.0), max(hi, 0.0)) for lo, hi in (ax.get_ylim() for ax in axes)]
        below = [-lo / (hi - lo) if hi > lo else 0.5 for lo, hi in limits]
        share = min(max(below), 0.95)
        for ax, (lo, hi), b in zip(axes, limits, below):
            if hi <= lo:
                continue
            if b < share:
                lo = -hi * share / (1.0 - share)
            elif b > share:
                hi = -lo * (1.0 - share) / share
            ax.set_ylim(lo, hi)

    def __repr__(self) -> str:
        return self.summary(chart=False).to_string()
