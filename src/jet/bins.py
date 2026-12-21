"""
Returns ahead by quantile bin of a value, for research: x.bins(targets, q=10)(data) splits each bar's symbols into q
bins by x, takes each bin's mean return ahead on that bar, and summarizes, per bin, the distribution of those means
over the bars.
"""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from jet.expressions import Expr
from jet.ic import IC, ICResult


@dataclass(eq=False)
class Bins:
    """
    At each bar, the symbols with a value of both `x` and a target are split into `q` bins by `x` as pandas'
    qcut(values, q, labels=False): bin 0 holds the lowest values, bin q - 1 the highest. A bar whose bin edges repeat
    (tied values, where qcut raises) is left out, so a bin is the same quantile on every bar. A bin's point on a bar is
    the mean of the target over its symbols there (an equal-weight portfolio of the bin); a bin without a symbol on
    a bar has none. Not an expression: res = f.bins(r, q=10)(data), then res.summary(). A trigger is written with iff:
    iff(s, f).bins(r, q=5), where the NaN outside the trigger are not observations.
    """

    x: Expr  # - the value binned, e.g. a feature or a strategy's score
    targets: Expr | list[Expr]  # - one target or several, e.g. close.forward("1d")
    q: int  # - number of bins

    def __post_init__(self) -> None:
        self.targets = [self.targets] if isinstance(self.targets, Expr) else list(self.targets)
        if not self.targets:
            raise ValueError("bins(...) has no targets: a generator, (... for k in ...), is empty after its first use; write the targets as a list, [... for k in ...]")  # fmt: skip
        if isinstance(self.q, bool) or not float(self.q).is_integer() or self.q < 2:
            raise ValueError(f"bins(q={self.q!r}): q is a whole number of bins, at least 2")
        self.q = int(self.q)

    def __call__(self, data: Any) -> "BinsResult":
        F = self.x(data)
        f = F.to_numpy(dtype=np.float64)
        means = {}
        for target, label in zip(self.targets, IC.labels(self.targets)):
            r = target(data).to_numpy(dtype=np.float64)
            means[label] = pd.DataFrame(Bins.bin_means(f, r, self.q), index=F.index, columns=range(self.q))
            if means[label].isna().all().all():
                warnings.warn(f"{self!r}: no bar has symbols with values that split into {self.q} bins without repeated edges", stacklevel=2)  # fmt: skip
        return BinsResult(pd.concat(means, axis=1, names=["target", "bin"]), self.q)

    @staticmethod
    def bin_means(f: np.ndarray, r: np.ndarray, q: int) -> np.ndarray:
        """
        Per bar (row of `f` and `r`), the mean of `r` in each of the `q` bins of `f` over the columns where both have a
        value: bars x q, NaN for a bin without a value, and on a bar left out (fewer than 2 values, or repeated edges).
        """
        out = np.full((len(f), q), np.nan)
        # - pandas' qcut takes its edges with Series.quantile, i.e. np.percentile at these levels
        levels = np.linspace(0.0, 1.0, q + 1) * 100.0
        for i in range(len(f)):
            ok = ~(np.isnan(f[i]) | np.isnan(r[i]))
            if ok.sum() < 2:
                continue
            v, w = f[i, ok], r[i, ok]
            edges = np.percentile(v, levels)
            if (np.diff(edges) <= 0).any():
                continue
            # - bins closed on the right, the lowest value in bin 0, as qcut(..., labels=False)
            k = np.maximum(np.searchsorted(edges, v, side="left") - 1, 0)
            count = np.bincount(k, minlength=q)
            total = np.bincount(k, weights=w, minlength=q)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[i] = np.where(count > 0, total / count, np.nan)
        return out

    def __repr__(self) -> str:
        return f"{self.x!r}.bins({self.targets!r}, q={self.q})"


@dataclass
class BinsResult:
    """
    Each bin's mean return ahead per bar and their distribution over the bars, per target. A target is labelled by
    its label as in ic (IC.labels: "1d", "1d after 9d", "1d (2)" for the second target named "1d").
    """

    _means: pd.DataFrame  # - bars x (target, bin): the bin's mean of the target on the bar (Bins.bin_means)
    q: int  # - number of bins

    quantiles = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)  # - the summary's quantile columns, 0.5 as "median"

    def summary(self, chart: bool = True) -> pd.DataFrame:
        """
        Per (target, bin), over the bars where the bin has a mean: n, their mean, std (ddof=1), the 1 / 5 / 25 / 50
        (median) / 75 / 95 / 99 % quantiles (pandas' linear), and the share of bars where it is above 0. The chart: per
        target a box per bin, from these numbers.
        """
        rows = {}
        for label, b in self._means.columns:
            x = self._means[(label, b)].dropna().to_numpy()
            n = len(x)
            row = {"n": n, "mean": float(x.mean()) if n else np.nan, "std": float(x.std(ddof=1)) if n > 1 else np.nan}
            values = np.quantile(x, self.quantiles) if n else np.full(len(self.quantiles), np.nan)
            for level, value in zip(self.quantiles, values):
                row["median" if level == 0.5 else f"{level:.0%}"] = float(value)
            row["share > 0"] = float((x > 0).mean()) if n else np.nan
            rows[(label, b)] = row
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index = pd.MultiIndex.from_tuples(list(rows), names=["target", "bin"])
        if chart:
            self.chart(table)
        return table

    def chart(self, table: pd.DataFrame) -> None:
        """
        Per target, two plots in a row (one target: the whole width), titled by the target's name: per bin a box from
        the 25 % to the 75 % quantile with the median as a line, whiskers at 5 % and 95 %, and the mean as a dot.
        Colours come from the current matplotlib style (the notebook's dark or light theme).
        """
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter

        labels = list(table.index.get_level_values("target").unique())
        rows = (len(labels) + 1) // 2
        fig = plt.figure(figsize=(15, 3.6 * rows + 0.3), layout="constrained")
        fig.get_layout_engine().set(hspace=0.06, wspace=0.04)
        grid = fig.add_gridspec(rows, 2)
        color = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
        for k, label in enumerate(labels):
            plot = fig.add_subplot(grid[k // 2, :] if k == len(labels) - 1 and k % 2 == 0 else grid[k // 2, k % 2])
            part = table.loc[label]
            part = part[part["n"] > 0]
            boxes = [
                {"med": s["median"], "q1": s["25%"], "q3": s["75%"], "whislo": s["5%"], "whishi": s["95%"], "mean": s["mean"], "fliers": [], "label": str(b)}  # fmt: skip
                for b, s in part.iterrows()
            ]
            plot.bxp(
                boxes,
                positions=list(part.index),
                showmeans=True,
                patch_artist=True,
                boxprops={"facecolor": color, "alpha": 0.35, "edgecolor": color},
                medianprops={"color": color, "lw": 1.5},
                whiskerprops={"color": color},
                capprops={"color": color},
                meanprops={"marker": "o", "markersize": 4, "markerfacecolor": plt.rcParams["text.color"], "markeredgecolor": "none"},  # fmt: skip
            )
            plot.axhline(0, color="gray", lw=0.6)
            plot.yaxis.set_major_formatter(PercentFormatter(1.0))
            plot.set_xlabel("bin (0: lowest value)", fontsize=8, color="gray")
            plot.set_ylabel("bin's mean per bar", fontsize=8, color="gray")
            plot.tick_params(labelsize=7)
            plot.set_title(f"{label}: box 25-75 %, whiskers 5-95 %, dot the mean", fontsize=9, loc="left", color=ICResult.title_color)  # fmt: skip
        # - shown, not returned: a notebook would draw a returned figure a second time
        plt.show()
