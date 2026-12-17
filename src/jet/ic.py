"""
The information coefficient of a value, for research: x.ic(targets)(data) ranks a value against returns ahead
(x.forward(...)) across the rows of its set at each bar, and over all (bar, row) observations at once.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from jet.expressions import Expr, Forward
from jet.lengths import Length


@dataclass(eq=False)
class IC:
    """
    The information coefficient of `x` against each target, computed when called on data: res = f.ic(r)(data).
    Not an expression: a chain cannot read it. A trigger is written with iff: iff(s, f).ic(r), where the NaN outside
    the trigger are not observations.
    """

    x: Expr  # - the value ranked, e.g. a feature or an indicator
    targets: Expr | list[Expr]  # - one target or several, e.g. close.forward("1d")

    def __post_init__(self) -> None:
        self.targets = [self.targets] if isinstance(self.targets, Expr) else list(self.targets)

    def __call__(self, data: Any) -> "ICResult":
        F = self.x(data)
        per_bar, pooled, lags, names = {}, {}, {}, {}
        for target in self.targets:
            label = repr(target)
            R = target(data)
            both = (F.notna() & R.notna()).to_numpy()
            f, r = F.to_numpy(dtype=np.float64), R.to_numpy(dtype=np.float64)
            per_bar[label] = pd.Series(IC.across(np.where(both, f, np.nan), np.where(both, r, np.nan)), index=F.index)
            bars, rows = np.nonzero(both)
            pooled[label] = {"ic": IC.spearman(f[bars, rows], r[bars, rows]), "n": len(bars)}
            names[label] = IC.name_of(target)
            # - neighbouring bars of a return over h bars share h - 1 of them
            lags[label] = max((n.length.bars(data.bar_ns) for n in target.nodes() if isinstance(n, Forward)), default=1) - 1  # fmt: skip
        return ICResult(
            pd.DataFrame(per_bar),
            pd.DataFrame.from_dict(pooled, orient="index").astype({"n": np.int64}),
            pd.Series(lags, dtype=np.int64),
            pd.Series(names, dtype=object),
        )

    @staticmethod
    def name_of(target: Expr) -> str:
        """
        A target's name on the chart: a return ahead by its length ("2h", "1d after 9d"), another target by its repr.
        """
        if isinstance(target, Forward):
            return str(target.length) if target.after is None else f"{target.length} after {target.after}"
        return repr(target)

    @staticmethod
    def across(f: np.ndarray, r: np.ndarray) -> np.ndarray:
        """
        Per bar (row of `f` and `r`, NaN where either has no value), the Spearman correlation across columns: pandas
        ranks with average ties, then Pearson of the ranks. NaN where fewer than 2 pairs or the ranks do not vary.
        """
        a = pd.DataFrame(f).rank(axis=1).to_numpy()
        b = pd.DataFrame(r).rank(axis=1).to_numpy()
        count = np.isfinite(a).sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = a - np.nansum(a, axis=1, keepdims=True) / count
            b = b - np.nansum(b, axis=1, keepdims=True) / count
            out = np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
        return np.where(count[:, 0] >= 2, out, np.nan)

    @staticmethod
    def spearman(a: np.ndarray, b: np.ndarray) -> float:
        """
        Spearman correlation of paired values: pandas ranks with average ties, then Pearson of the ranks. NaN with
        fewer than 2 pairs or ranks that do not vary.
        """
        if len(a) < 2:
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
        return f"{self.x!r}.ic({self.targets!r})"


@dataclass
class ICResult:
    """
    IC of a value against its targets (one column or row each, labelled by the target's repr).
    """

    per_bar: pd.DataFrame  # - bars x targets: Spearman across the rows at each bar
    pooled: pd.DataFrame  # - targets x (ic, n): Spearman over all observations, and their count
    lags: pd.Series  # - targets: Newey-West lag, the bars of the target's return ahead - 1 (0 without forward)
    names: pd.Series  # - targets: name on the chart (IC.name_of)

    def summary(self, chart: bool = True, over: str = "30d") -> pd.DataFrame:
        """
        Per target: mean, std (ddof=1), ir = mean / std, t = ir x sqrt(n) and Newey-West t of the per-bar IC over its n
        bars, the pooled IC and its count. With chart, draws the mean IC of each target and each target's cumulative
        per-bar IC and its rolling mean over `over`.
        """
        rows = {}
        for label in self.per_bar.columns:
            x = self.per_bar[label].dropna().to_numpy()
            n = len(x)
            mean = float(x.mean()) if n else np.nan
            std = float(x.std(ddof=1)) if n > 1 else np.nan
            ir = mean / std if std > 0 else np.nan
            rows[label] = {
                "mean": mean,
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

    def chart(self, over: str = "30d") -> None:
        """
        The mean per-bar IC of each target as bars with its t above, as xfactor's "mean rank-ic by horizon"; then a plot
        per target, two in a row: the per-bar IC's rolling mean over `over` (a time, e.g. "90d") as a line on the left
        axis, over its cumulative sum as a shaded area on the right axis, both axes with 0 at the same height.
        """
        import matplotlib.pyplot as plt

        window = pd.Timedelta(Length.of(over).ns, unit="ns")
        labels = list(self.per_bar.columns)
        table = self.summary(chart=False)
        rows = 1 + (len(labels) + 1) // 2
        fig = plt.figure(figsize=(15, 3.2 * rows))
        grid = fig.add_gridspec(rows, 2)
        bars = fig.add_subplot(grid[0, :])
        means = table["mean"].to_numpy()
        bars.bar(self.names[labels].to_list(), means, width=0.6)
        pad = 0.04 * max(np.nanmax(np.abs(means)) if len(means) else 0.0, 1e-9)
        for x, (mean, t) in enumerate(zip(means, table["t"].to_numpy())):
            bars.text(x, mean + pad if mean >= 0 else mean - pad, f"t {t:.1f}", ha="center", va="bottom" if mean >= 0 else "top", fontsize=8)  # fmt: skip
        bars.axhline(0, color="gray", lw=0.5)
        bars.set_title("mean IC by target", fontsize=9)
        for k, label in enumerate(labels):
            line = fig.add_subplot(grid[1 + k // 2, k % 2])
            area = line.twinx()
            ic = self.per_bar[label].dropna()
            cum = ic.cumsum()
            area.fill_between(cum.index, cum.to_numpy(), 0.0, color="tab:blue", alpha=0.15, lw=0)
            area.set_ylabel("cumulative IC", fontsize=8, color="gray")
            mean = ic.rolling(window).mean()
            # - drawn once the window spans `over` from the first IC: pandas' min_periods counts values, which a
            # - sparse trigger may never reach in the window
            if len(ic):
                mean = mean[mean.index >= ic.index[0] + window]
            line.plot(mean.index, mean, color="tab:blue", lw=1.2)
            line.axhline(0, color="gray", lw=0.5)
            line.set_ylabel(f"mean over {over}", fontsize=8)
            line.set_xlim(area.get_xlim())
            # - the line over the area: the left axes drawn above the twin, with a see-through background
            line.set_zorder(area.get_zorder() + 1)
            line.patch.set_visible(False)
            ICResult.zero_at_same_height(line, area)
            line.set_title(self.names[label], fontsize=9, loc="left")
            line.tick_params(axis="x", labelrotation=30, labelsize=7)
            for ax in (line, area):
                ax.tick_params(axis="y", labelsize=7)
        fig.tight_layout()
        # - shown, not returned: a notebook would draw a returned figure a second time
        plt.show()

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
