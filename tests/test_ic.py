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
    Across symbols: f = the 2-hour return, r = the 2-hour return ahead, on 6 symbols over 70 days of hourly bars.
    """

    data = panel(6, 24 * 70, seed=7)
    f = U.close.ret("2h")
    r = U.close.forward("2h")

    @staticmethod
    def spearman_across_symbols(F: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
        from scipy import stats

        out = []
        for t in F.index:
            ok = (F.loc[t].notna() & R.loc[t].notna()).to_numpy()
            x, y = F.loc[t].to_numpy()[ok], R.loc[t].to_numpy()[ok]
            out.append(stats.spearmanr(x, y).statistic if ok.sum() >= 2 else np.nan)
        return pd.Series(out, index=F.index)

    def test_cross_sectional_ic_across_symbols(self):
        res = self.f.ic(self.r, across="symbols")(self.data)
        want = self.spearman_across_symbols(self.f(self.data), self.r(self.data))
        np.testing.assert_allclose(res.cross_sectional_ic.iloc[:, 0].to_numpy(), want.to_numpy(), rtol=1e-12, equal_nan=True)
        assert res.cross_sectional_ic.iloc[:, 0].notna().sum() > 1500

    def test_a_trigger_written_with_iff(self):
        s = U.close.ret("1h") > 0
        res = iff(s, self.f).ic(self.r, across="symbols")(self.data)
        F = self.f(self.data).where(s(self.data).astype(bool))
        want = self.spearman_across_symbols(F, self.r(self.data))
        np.testing.assert_allclose(res.cross_sectional_ic.iloc[:, 0].to_numpy(), want.to_numpy(), rtol=1e-12, equal_nan=True)

    def test_pooled(self):
        from scipy import stats

        res = self.f.ic(self.r, across="symbols")(self.data)
        F, R = self.f(self.data).stack(future_stack=True), self.r(self.data).stack(future_stack=True)
        ok = F.notna() & R.notna()
        F, R = F[ok], R[ok]
        assert res.pooled.iloc[0]["ic"] == pytest.approx(stats.spearmanr(F, R).statistic, rel=1e-12)
        assert res.pooled.iloc[0]["n"] == len(F)

    def test_summary(self):
        res = self.f.ic(self.r, across="symbols")(self.data)
        row = res.summary(chart=False).iloc[0]
        x = res.cross_sectional_ic.iloc[:, 0].dropna().to_numpy()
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

    def test_several_targets_one_column_each(self):
        res = self.f.ic([self.r, U.close.forward("1h", after="1h")], across="symbols")(self.data)
        assert res.cross_sectional_ic.shape[1] == 2 and len(res.summary(chart=False)) == 2

    def test_one_symbol_warns(self):
        with pytest.warns(UserWarning, match="no bar has 2 symbols"):
            self.f.ic(self.r, across="symbols")(panel(1, 24 * 10))

    def test_over_and_aggregate_are_along_time(self):
        with pytest.raises(ValueError, match="takes no over= or aggregate="):
            self.f.ic(self.r, across="symbols", over="1d")


class TestICAlongTime:
    """
    Per symbol along time (the default): f = the 2-hour return, r = the 2-hour return ahead, on 3 symbols over 30 days
    of hourly bars, with a trigger so that each symbol has bars without a pair.
    """

    data = panel(3, 24 * 30, seed=11)
    f = iff(U.close.ret("1h") > 0, U.close.ret("2h"))
    r = U.close.forward("2h")

    def pairs(self, symbol: str) -> tuple[pd.Series, pd.Series]:
        F, R = self.f(self.data)[symbol], self.r(self.data)[symbol]
        ok = F.notna() & R.notna()
        return F.where(ok), R.where(ok)

    def test_ic_per_symbol_as_scipy(self):
        from scipy import stats

        table = self.f.ic(self.r)(self.data).summary(chart=False)
        for symbol in self.data.symbols:
            F, R = self.pairs(symbol)
            row = table.loc[(symbol, "2h")]
            assert row["ic"] == pytest.approx(stats.spearmanr(F.dropna(), R.dropna()).statistic, rel=1e-12)
            assert row["n"] == F.notna().sum()

    def test_t_and_newey_west_t(self):
        from scipy import stats

        row = self.f.ic(self.r)(self.data).summary(chart=False).iloc[0]
        F, R = self.pairs(self.data.symbols[0])
        # - the Spearman correlation as the mean of the products of the standardized ranks
        a, b = stats.rankdata(F.dropna()), stats.rankdata(R.dropna())
        z = (a - a.mean()) / a.std() * (b - b.mean()) / b.std()
        n, lag, e = len(z), 1, z - z.mean()
        s = (e @ e) / n + sum(2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lag + 1))
        assert row["t"] == pytest.approx(z.mean() / z.std(ddof=1) * np.sqrt(n), rel=1e-12)
        assert row["nw_t"] == pytest.approx(z.mean() / np.sqrt(s / n), rel=1e-12)

    def test_rolling_ic_as_scipy_over_each_window(self):
        from scipy import stats

        res = self.f.ic(self.r, over="2d")(self.data)
        symbol = self.data.symbols[1]
        F, R = self.pairs(symbol)
        got = res.rolling_ic[(symbol, "2h")]
        first = F.notna().to_numpy().argmax()
        want = np.full(len(F), np.nan)
        for j in range(first + 47, len(F)):
            x, y = F.iloc[j - 47 : j + 1], R.iloc[j - 47 : j + 1]
            ok = x.notna()
            if ok.sum() >= 2:
                want[j] = stats.spearmanr(x[ok], y[ok]).statistic
        np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-12, atol=1e-14, equal_nan=True)
        assert np.isfinite(want).sum() > 500

    def test_aggregate_mean_across_symbols(self):
        from scipy import stats

        table = self.f.ic(self.r, aggregate="mean")(self.data).summary(chart=False)
        ics = [stats.spearmanr(*(s.dropna() for s in self.pairs(symbol))).statistic for symbol in self.data.symbols]
        assert table.loc["2h", "ic"] == pytest.approx(np.mean(ics), rel=1e-12)
        assert table.loc["2h", "symbols"] == 3

    def test_rows_symbol_by_symbol_labelled_by_name(self):
        table = self.f.ic([self.r, U.close.forward("1h", after="1h")])(self.data).summary(chart=False)
        assert list(table.index)[:4] == [("BTCUSDT", "2h"), ("BTCUSDT", "1h after 1h"), ("ETHUSDT", "2h"), ("ETHUSDT", "1h after 1h")]  # fmt: skip

    def test_targets_sharing_a_name_numbered(self):
        other = U.high.forward("2h")
        table = self.f.ic([self.r, other])(self.data).summary(chart=False)
        assert list(table.index.get_level_values("target").unique()) == ["2h", "2h (2)"]

    def test_an_expression_of_returns_ahead_of_one_length_named_by_it(self):
        net = U.close.forward("2h") - U.high.forward("2h")
        mixed = U.close.forward("2h") - U.high.forward("1h")
        labels = self.f.ic([net, U.close.forward("1h", after="1h") * 2, mixed], across="symbols")(self.data).cross_sectional_ic.columns  # fmt: skip
        assert list(labels) == ["2h", "1h after 1h", repr(mixed)]

    def test_min_count_per_symbol_and_pooled(self):
        from scipy import stats

        n = self.f.ic(self.r)(self.data).summary(chart=False)["n"]
        res = self.f.ic(self.r, min_count=int(n.max()))(self.data)
        table = res.time_series_ic
        assert (n < n.max()).any()
        assert res.summary(chart=False).index.equals(table.index[table["n"] >= n.max()])
        for key, row in table.iterrows():
            F, R = self.pairs(key[0])
            want = stats.spearmanr(F.dropna(), R.dropna()).statistic if row["n"] >= n.max() else np.nan
            np.testing.assert_allclose(row["ic"], want, rtol=1e-12, equal_nan=True)
            assert np.isnan(row["t"]) == np.isnan(want) and np.isnan(row["nw_t"]) == np.isnan(want)
        assert np.isnan(self.f.ic(self.r, min_count=10**6)(self.data).pooled.iloc[0]["ic"])

    def test_min_count_in_the_rolling_window(self):
        from scipy import stats

        res = self.f.ic(self.r, over="2d", min_count=30)(self.data)
        symbol = self.data.symbols[0]
        F, R = self.pairs(symbol)
        first = F.notna().to_numpy().argmax()
        want = np.full(len(F), np.nan)
        for j in range(first + 47, len(F)):
            x, y = F.iloc[j - 47 : j + 1], R.iloc[j - 47 : j + 1]
            ok = x.notna()
            if ok.sum() >= 30:
                want[j] = stats.spearmanr(x[ok], y[ok]).statistic
        np.testing.assert_allclose(res.rolling_ic[(symbol, "2h")].to_numpy(), want, rtol=1e-12, atol=1e-14, equal_nan=True)  # fmt: skip
        assert 0 < np.isfinite(want).sum() < len(want) - 47

    def test_min_count_across_symbols(self):
        f = iff(U.close.ret("1h") > 0, U.close.ret("2h"))
        res = f.ic(U.close.forward("2h"), across="symbols", min_count=2)(self.data)
        three = f.ic(U.close.forward("2h"), across="symbols", min_count=3)(self.data)
        F, R = f(self.data), U.close.forward("2h")(self.data)
        count = (F.notna() & R.notna()).sum(axis=1).to_numpy()
        a, b = res.cross_sectional_ic.iloc[:, 0].to_numpy(), three.cross_sectional_ic.iloc[:, 0].to_numpy()
        assert (count == 2).any()
        np.testing.assert_allclose(b, np.where(count >= 3, a, np.nan), equal_nan=True)

    def test_min_count_below_two_raises(self):
        with pytest.raises(ValueError, match="at least 2 pairs"):
            self.f.ic(self.r, min_count=1)

    def test_a_used_generator_of_targets_raises(self):
        targets = (U.close.forward("1h", after=f"{k}h") for k in range(1, 3))
        self.f.ic(targets)
        with pytest.raises(ValueError, match="has no targets"):
            self.f.ic(targets)


class TestPearson:
    """
    The summary's pearson: the correlation of the values themselves, beside the rank IC. Across symbols, the mean of
    each bar's Pearson correlation across the rows; along time, each symbol's Pearson correlation over its bars.
    """

    data = panel(6, 24 * 70, seed=7)
    f = iff(U.close.ret("1h") > 0, U.close.ret("2h"))
    r = U.close.forward("2h")

    def test_across_symbols_the_mean_of_each_bars_pearson(self):
        from scipy import stats

        res = self.f.ic(self.r, across="symbols")(self.data)
        F, R = self.f(self.data), self.r(self.data)
        want = []
        for t in F.index:
            ok = (F.loc[t].notna() & R.loc[t].notna()).to_numpy()
            if ok.sum() >= 2:
                x, y = F.loc[t].to_numpy()[ok], R.loc[t].to_numpy()[ok]
                want.append(stats.pearsonr(x, y).statistic if x.std() > 0 and y.std() > 0 else np.nan)
        want = np.array(want, dtype=float)
        assert np.isfinite(want).sum() > 500
        assert res.summary(chart=False).iloc[0]["pearson"] == pytest.approx(np.nanmean(want), rel=1e-12)

    def test_along_time_each_symbols_pearson(self):
        from scipy import stats

        res = self.f.ic(self.r)(self.data)
        table = res.summary(chart=False)
        F, R = self.f(self.data), self.r(self.data)
        values = []
        for symbol in self.data.symbols:
            ok = F[symbol].notna() & R[symbol].notna()
            want = stats.pearsonr(F[symbol][ok], R[symbol][ok]).statistic
            assert table.loc[(symbol, "2h"), "pearson"] == pytest.approx(want, rel=1e-12)
            values.append(want)
        mean = self.f.ic(self.r, aggregate="mean")(self.data).summary(chart=False)
        assert mean.loc["2h", "pearson"] == pytest.approx(np.mean(values), rel=1e-12)

    def test_under_min_count_nan(self):
        res = self.f.ic(self.r, min_count=10**6)(self.data)
        assert res.time_series_ic["pearson"].isna().all()
