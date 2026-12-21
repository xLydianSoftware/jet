"""
Returns ahead by quantile bin of a value, for research: x.bins(targets, q)(data), checked against pandas' qcut and
groupby on the same panel.
"""

import pandas as pd
import pytest

from jet import iff
from test_ic import U, panel


def by_pandas(F: pd.DataFrame, R: pd.DataFrame, q: int) -> tuple[pd.DataFrame, int]:
    """
    Per bin, the distribution over bars of the bin's mean of R, the bins being pd.qcut(F's row, q, labels=False) over
    the symbols with both values; a bar where qcut raises (repeated edges) is left out, and counted.
    """
    means, raised = {}, 0
    for t in F.index:
        ok = F.loc[t].notna() & R.loc[t].notna()
        if ok.sum() < 2:
            continue
        try:
            b = pd.qcut(F.loc[t][ok], q, labels=False)
        except ValueError:
            raised += 1
            continue
        means[t] = R.loc[t][ok].groupby(b).mean()
    M = pd.DataFrame(means).T.reindex(columns=range(q))
    rows = {}
    for b in range(q):
        s = M[b].dropna()
        rows[b] = {"n": len(s), "mean": s.mean(), "std": s.std()}
        for level, name in ((0.01, "1%"), (0.05, "5%"), (0.25, "25%"), (0.5, "median"), (0.75, "75%"), (0.95, "95%"), (0.99, "99%")):  # fmt: skip
            rows[b][name] = s.quantile(level)
        rows[b]["share > 0"] = (s > 0).mean()
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("bin"), raised


class TestBins:
    """
    6 symbols over 70 days of hourly bars, the 2-hour return ahead by bins of the 2-hour return; a second value is 0
    wherever the last hour's return was not positive, so some bars have tied values and repeated edges.
    """

    data = panel(6, 24 * 70, seed=7)
    r = U.close.forward("2h")

    @pytest.mark.parametrize("ties", [False, True])
    def test_each_bins_distribution_as_pandas_qcut(self, ties):
        f = iff(U.close.ret("1h") > 0, U.close.ret("2h"), 0.0) if ties else U.close.ret("2h")
        want, raised = by_pandas(f(self.data), self.r(self.data), 3)
        assert (raised > 100) if ties else (raised == 0)
        got = f.bins(self.r, q=3)(self.data).summary(chart=False)
        assert list(got.index.get_level_values("target").unique()) == ["2h"]
        pd.testing.assert_frame_equal(got.loc["2h"], want, check_dtype=False, check_index_type=False, rtol=1e-12)
        assert want["n"].min() > 500

    def test_several_targets_one_block_each(self):
        f = U.close.ret("2h")
        targets = [U.close.forward("1h"), U.close.forward("2h")]
        got = f.bins(targets, q=3)(self.data).summary(chart=False)
        for target, label in zip(targets, ("1h", "2h")):
            want, _ = by_pandas(f(self.data), target(self.data), 3)
            pd.testing.assert_frame_equal(got.loc[label], want, check_dtype=False, check_index_type=False, rtol=1e-12)

    @pytest.mark.parametrize("q", [1, 2.5, True])
    def test_q_a_whole_number_of_at_least_2(self, q):
        with pytest.raises(ValueError, match="whole number of bins"):
            U.close.ret("2h").bins(self.r, q=q)

    def test_no_targets_raises(self):
        with pytest.raises(ValueError, match="no targets"):
            U.close.ret("2h").bins((r for r in ()), q=3)
