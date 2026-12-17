"""
The information coefficient of a value, for research: x.forward(...) (a return ahead) and x.ic(...)(data), checked
against pandas computations of the same panel.
"""

import numpy as np
import pandas as pd
import pytest

from jet import FixedLeverage, MarketData, entry_by, exchanges, iff, market, simulate

U = exchanges.perps("BINANCE.UM")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT"]


def panel(n: int = 2, bars: int = 48, seed: int = 1) -> MarketData:
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(rng.normal(0, 0.01, (n, bars)).cumsum(axis=1))
    one = np.ones(n)
    return MarketData("2024-03-01", "1h", SYMBOLS[:n], closes, closes, closes, closes, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM")  # fmt: skip


class TestForward:
    def test_the_return_ahead_as_pandas_shift(self):
        data = panel()
        close = pd.DataFrame(data.close.T, index=pd.to_datetime(data.grid), columns=data.symbols)
        got = U.close.forward("3h")(data)
        pd.testing.assert_frame_equal(got, close.shift(-3) / close - 1, check_freq=False)
        assert got.iloc[-3:].isna().all().all()

    def test_a_return_that_starts_later(self):
        data = panel()
        close = pd.DataFrame(data.close.T, index=pd.to_datetime(data.grid), columns=data.symbols)
        got = U.close.forward("1h", after="2h")(data)
        pd.testing.assert_frame_equal(got, close.shift(-3) / close.shift(-2) - 1, check_freq=False)

    def test_a_chain_reading_it_raises(self):
        data = panel()
        chain = entry_by(market(iff(U.close.forward("1h") > 0, 1) * FixedLeverage(1.0)))
        with pytest.raises(ValueError, match="forward\\(...\\) looks ahead"):
            simulate(data, chain, capital=10_000.0, instruments=("BTCUSDT",))


class TestIC:
    """
    f = the 2-hour return, r = the 2-hour return ahead, on 6 symbols over 70 days of hourly bars.
    """

    data = panel(6, 24 * 70, seed=7)
    f = U.close.ret("2h")
    r = U.close.forward("2h")

    @staticmethod
    def spearman_per_bar(F: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
        from scipy import stats

        out = []
        for t in F.index:
            ok = (F.loc[t].notna() & R.loc[t].notna()).to_numpy()
            x, y = F.loc[t].to_numpy()[ok], R.loc[t].to_numpy()[ok]
            out.append(stats.spearmanr(x, y).statistic if ok.sum() >= 2 else np.nan)
        return pd.Series(out, index=F.index)

    def test_per_bar_across_symbols(self):
        res = self.f.ic(self.r)(self.data)
        want = self.spearman_per_bar(self.f(self.data), self.r(self.data))
        np.testing.assert_allclose(res.per_bar.iloc[:, 0].to_numpy(), want.to_numpy(), rtol=1e-12, equal_nan=True)
        assert res.per_bar.iloc[:, 0].notna().sum() > 1500

    def test_a_trigger_written_with_iff(self):
        s = U.close.ret("1h") > 0
        res = iff(s, self.f).ic(self.r)(self.data)
        F = self.f(self.data).where(s(self.data).astype(bool))
        want = self.spearman_per_bar(F, self.r(self.data))
        np.testing.assert_allclose(res.per_bar.iloc[:, 0].to_numpy(), want.to_numpy(), rtol=1e-12, equal_nan=True)

    def test_pooled_and_monthly(self):
        from scipy import stats

        res = self.f.ic(self.r)(self.data)
        F, R = self.f(self.data).stack(future_stack=True), self.r(self.data).stack(future_stack=True)
        ok = F.notna() & R.notna()
        F, R = F[ok], R[ok]
        assert res.pooled.iloc[0]["ic"] == pytest.approx(stats.spearmanr(F, R).statistic, rel=1e-12)
        assert res.pooled.iloc[0]["n"] == len(F)
        months = F.index.get_level_values(0).to_period("M")
        want = {m: stats.spearmanr(F[months == m], R[months == m]).statistic for m in months.unique()}
        assert len(want) == 3
        np.testing.assert_allclose(res.monthly.iloc[:, 0].to_numpy(), [want[m] for m in res.monthly.index], rtol=1e-12)

    def test_summary(self):
        res = self.f.ic(self.r)(self.data)
        row = res.summary(chart=False).iloc[0]
        x = res.per_bar.iloc[:, 0].dropna().to_numpy()
        n, mean, std = len(x), x.mean(), x.std(ddof=1)
        # - Newey-West with the Bartlett kernel over lag = the horizon's bars - 1 = 1, population variance
        lag, e = 1, x - x.mean()
        s = (e @ e) / n + sum(2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lag + 1))
        assert row["n"] == n
        assert row["mean"] == pytest.approx(mean, rel=1e-12) and row["std"] == pytest.approx(std, rel=1e-12)
        assert row["ir"] == pytest.approx(mean / std, rel=1e-12)
        assert row["t"] == pytest.approx(mean / std * np.sqrt(n), rel=1e-12)
        assert row["nw_t"] == pytest.approx(mean / np.sqrt(s / n), rel=1e-12)
        assert row["pooled_ic"] == res.pooled.iloc[0]["ic"] and row["pooled_n"] == res.pooled.iloc[0]["n"]
        assert row["months_positive"] == pytest.approx((res.monthly.iloc[:, 0] > 0).mean())

    def test_several_targets_one_column_each(self):
        res = self.f.ic([self.r, U.close.forward("1h", after="1h")])(self.data)
        assert res.per_bar.shape[1] == 2 and len(res.summary(chart=False)) == 2
