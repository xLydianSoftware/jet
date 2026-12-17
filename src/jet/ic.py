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
        months = F.index.to_period("M")
        per_bar, monthly, pooled, lags = {}, {}, {}, {}
        for target in self.targets:
            label = repr(target)
            R = target(data)
            both = (F.notna() & R.notna()).to_numpy()
            f, r = F.to_numpy(dtype=np.float64), R.to_numpy(dtype=np.float64)
            per_bar[label] = pd.Series(IC.across(np.where(both, f, np.nan), np.where(both, r, np.nan)), index=F.index)
            bars, rows = np.nonzero(both)
            fv, rv, at = f[bars, rows], r[bars, rows], months[bars]
            pooled[label] = {"ic": IC.spearman(fv, rv), "n": len(fv)}
            monthly[label] = pd.Series({m: IC.spearman(fv[at == m], rv[at == m]) for m in at.unique()}, dtype=np.float64)  # fmt: skip
            # - neighbouring bars of a return over h bars share h - 1 of them
            lags[label] = max((n.length.bars(data.bar_ns) for n in target.nodes() if isinstance(n, Forward)), default=1) - 1  # fmt: skip
        return ICResult(
            pd.DataFrame(per_bar),
            pd.DataFrame(monthly).sort_index(),
            pd.DataFrame.from_dict(pooled, orient="index").astype({"n": np.int64}),
            pd.Series(lags, dtype=np.int64),
        )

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
    monthly: pd.DataFrame  # - calendar months (UTC) x targets: Spearman over the month's (bar, row) observations
    pooled: pd.DataFrame  # - targets x (ic, n): Spearman over all observations, and their count
    lags: pd.Series  # - targets: Newey-West lag, the bars of the target's return ahead - 1 (0 without forward)

    def summary(self, chart: bool = True, over: str = "30d") -> pd.DataFrame:
        """
        Per target: mean, std (ddof=1), ir = mean / std, t = ir x sqrt(n) and Newey-West t of the per-bar IC over its n
        bars, the pooled IC and its count, the share of months with a positive IC. With chart, draws each target's
        cumulative per-bar IC, its rolling mean over `over` and the monthly IC.
        """
        rows = {}
        for label in self.per_bar.columns:
            x = self.per_bar[label].dropna().to_numpy()
            n = len(x)
            mean = float(x.mean()) if n else np.nan
            std = float(x.std(ddof=1)) if n > 1 else np.nan
            ir = mean / std if std > 0 else np.nan
            months = self.monthly[label].dropna()
            rows[label] = {
                "mean": mean,
                "std": std,
                "ir": ir,
                "t": ir * np.sqrt(n),
                "nw_t": IC.newey_west_t(x, int(self.lags[label])),
                "n": n,
                "pooled_ic": self.pooled.loc[label, "ic"],
                "pooled_n": self.pooled.loc[label, "n"],
                "months_positive": float((months > 0).mean()) if len(months) else np.nan,
            }
        if chart:
            self.chart(over)
        return pd.DataFrame.from_dict(rows, orient="index")

    def chart(self, over: str = "30d") -> None:
        """
        One row of plots per target: cumulative per-bar IC, its rolling mean over `over` (a time, e.g. "90d"), the
        monthly IC as bars.
        """
        import matplotlib.pyplot as plt

        window = pd.Timedelta(Length.of(over).ns, unit="ns")
        labels = list(self.per_bar.columns)
        fig, axes = plt.subplots(len(labels), 3, figsize=(15, 3.2 * len(labels)), squeeze=False)
        for (cum, rolling, monthly), label in zip(axes, labels):
            ic = self.per_bar[label].dropna()
            cum.plot(ic.index, ic.cumsum())
            cum.set_title(f"{label}: cumulative IC", fontsize=8, loc="left")
            mean = ic.rolling(window).mean()
            # - drawn once the window spans `over` from the first IC: pandas' min_periods counts values, which a
            # - sparse trigger may never reach in the window
            if len(ic):
                mean = mean[mean.index >= ic.index[0] + window]
            rolling.plot(mean.index, mean)
            rolling.set_xlim(cum.get_xlim())
            rolling.axhline(0, color="gray", lw=0.5)
            rolling.set_title(f"mean over {over}", fontsize=9)
            m = self.monthly[label]
            monthly.bar(m.index.astype(str), m.to_numpy(), color=np.where(m.to_numpy() > 0, "tab:green", "tab:red"))
            monthly.tick_params(axis="x", labelrotation=90, labelsize=7)
            monthly.set_title("monthly IC", fontsize=9)
            for ax in (cum, rolling):
                ax.tick_params(axis="x", labelrotation=30, labelsize=7)
        fig.tight_layout()
        # - shown, not returned: a notebook would draw a returned figure a second time
        plt.show()

    def __repr__(self) -> str:
        return self.summary(chart=False).to_string()
