"""
fit(features, label, model=, every=, over=): a model refitted every `every` on the last `over` of rows whose label is
known by then, its predictions an expression; checked against the same loop written with sklearn by hand.
"""

import copy

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from jet import FixedLeverage, MarketData, costs, entry_by, exchanges, fit, iff, market, simulate

U = exchanges.perps("BINANCE.UM")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]


def panel(n: int = 4, bars: int = 24 * 40, seed: int = 3) -> MarketData:
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(rng.normal(0, 0.01, (n, bars)).cumsum(axis=1))
    one = np.ones(n)
    return MarketData("2024-03-01", "1h", SYMBOLS[:n], closes, closes, closes, closes, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM")  # fmt: skip


class Recorder:
    """
    A classifier that predicts 0.5 and records, at each fit, the largest value of its first feature it trained on.
    """

    seen: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Recorder":
        Recorder.seen.append(float(X[:, 0].max()))
        self.classes_ = np.array([False, True])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(X), 2), 0.5)


class TestFit:
    data = panel()
    r1 = U.close.ret("1h")
    # - r1 NaN on some rows: they neither train nor get a prediction
    features = {"r1": iff(r1 > -0.004, r1), "r4": U.close.ret("4h")}

    @staticmethod
    def by_hand(data, features, label, model, every: int, known: int, over: int | None = None, min_train: int | None = None):  # fmt: skip
        """
        The loop written out: a refit at bar T (from bar over - 1 or min_train - 1, every `every` bars) on the rows of
        bars T - over + 1 (or 0) .. T - known with every feature and the label, predicting bars T .. T + every - 1.
        """
        X = np.stack([f(data).to_numpy() for f in features], axis=-1)
        y = label(data).to_numpy().astype(np.float64)
        bars, symbols = y.shape
        out = np.full((bars, symbols), np.nan)
        for T in range((over or min_train) - 1, bars, every):
            lo, hi = (T - over + 1 if over else 0), T - known
            Xt, yt = X[lo : hi + 1].reshape(-1, X.shape[-1]), y[lo : hi + 1].reshape(-1)
            ok = np.isfinite(Xt).all(axis=1) & np.isfinite(yt)
            m = copy.deepcopy(model).fit(Xt[ok], yt[ok] > 0.5 if isinstance(model, LogisticRegression) else yt[ok])
            Xp = X[T : T + every]
            rows = np.isfinite(Xp).all(axis=-1)
            p = m.predict_proba(Xp[rows])[:, 1] if isinstance(model, LogisticRegression) else m.predict(Xp[rows])
            block = np.full(rows.shape, np.nan)
            block[rows] = p
            out[T : T + every] = block
        return out

    @pytest.mark.parametrize(
        "model, label",
        [(LogisticRegression(), U.close.forward("2h") > 0), (LinearRegression(), U.close.forward("2h"))],
        ids=["classifier", "regressor"],
    )
    def test_rolling_equals_the_loop_by_hand(self, model, label):
        p = fit(self.features, label, model=model, every="2d", over="10d")
        want = self.by_hand(self.data, list(self.features.values()), label, model, every=48, known=2, over=240)
        got = p(self.data).to_numpy()
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12, equal_nan=True)
        assert np.isnan(got[:239]).all() and np.isfinite(got[239:]).sum() > 1000

    def test_a_row_trains_only_once_its_label_is_known(self):
        Recorder.seen = []
        label = U.close.forward("1d", after="1d") > 0  # - known 48 bars after its bar
        fit([U.time, self.r1], label, model=Recorder(), every="1d", over="10d")(self.data)
        grid = self.data.grid
        refits = range(239, self.data.bars, 24)
        assert Recorder.seen == [float(grid[T - 48]) for T in refits]

    def test_a_chain_reads_it(self):
        p = fit(self.features, U.close.forward("2h") > 0, model=LogisticRegression(), every="2d", over="10d")
        run = simulate(self.data, entry_by(market(iff(p > 0.5, 1, -1) * FixedLeverage(0.2))), capital=10_000.0)
        assert len(run.fills) > 0

    def test_a_feature_reading_forward_raises(self):
        with pytest.raises(ValueError, match="feature.*forward"):
            fit([U.close.forward("1h")], U.close.forward("2h") > 0, model=LogisticRegression(), every="1d", over="5d")

    def test_expanding_equals_the_loop_by_hand(self):
        label = U.close.forward("2h") > 0
        p = fit(self.features, label, model=LogisticRegression(), every="3d", min_train="10d")
        want = self.by_hand(self.data, list(self.features.values()), label, LogisticRegression(), every=72, known=2, min_train=240)  # fmt: skip
        np.testing.assert_allclose(p(self.data).to_numpy(), want, rtol=1e-9, atol=1e-12, equal_nan=True)

    def test_over_or_min_train(self):
        for window in ({}, {"over": "10d", "min_train": "10d"}):
            with pytest.raises(ValueError, match="over=.*min_train="):
                fit(self.features, U.close.forward("2h") > 0, model=LogisticRegression(), every="1d", **window)


class TestTrades:
    """
    A run flipping long / short on the 4-hour return, at 20 % of equity per symbol, flat over the last 10 bars.
    """

    data = panel()
    side = iff(U.close.ret("4h") > 0, 1, -1)
    chain = entry_by(market(iff(U.time < float(data.grid[-10]), side, 0) * FixedLeverage(0.2))) >> costs(U.fees(maker=0.0002, taker=0.0005))  # fmt: skip
    run = simulate(data, chain, capital=10_000.0)

    def test_pnl_adds_up_to_the_runs_gain(self):
        trades = self.run.trades()
        assert trades["closed"].notna().all() and len(trades) > 100
        assert trades["pnl"].sum() == pytest.approx(self.run.equity.iloc[-1] - 10_000.0, rel=1e-9)

    def test_a_trade_opens_where_a_position_leaves_0(self):
        fills, trades = self.run.fills, self.run.trades()
        for symbol, f in fills.groupby("symbol"):
            after = f["qty"].cumsum().to_numpy()
            before = np.r_[0.0, after[:-1]]
            tol = 1e-9 * np.abs(f["qty"].to_numpy()).max()
            # - a fill from a flat position, or one crossing 0 (the next trade opens on it)
            opens = (np.abs(before) <= tol) | ((np.sign(before) * np.sign(after) < 0) & (np.abs(after) > tol))
            want = f["time"].to_numpy()[opens]
            got = trades.loc[trades["symbol"] == symbol, "opened"].to_numpy()
            np.testing.assert_array_equal(got, want)

    def test_a_trade_label_trains_once_the_trade_closed(self):
        Recorder.seen = []
        trades, grid = self.run.trades(), self.data.grid
        fit([U.time, U.close.ret("1h")], self.run.trades.pnl > 0, model=Recorder(), every="1d", over="10d")(self.data)
        opened = np.searchsorted(grid, trades["opened"].to_numpy(dtype="datetime64[ns]").astype(np.int64), side="right") - 1  # fmt: skip
        closed = np.searchsorted(grid, trades["closed"].to_numpy(dtype="datetime64[ns]").astype(np.int64), side="right") - 1  # fmt: skip
        want = [float(grid[opened[(closed <= T) & (opened >= T - 239) & (opened >= 1)].max()]) for T in range(239, self.data.bars, 24)]  # fmt: skip
        assert Recorder.seen == want

    def test_a_chain_reading_a_trade_field_raises(self):
        chain = entry_by(market(iff(self.run.trades.pnl > 0, 1) * FixedLeverage(0.2)))
        with pytest.raises(ValueError, match="pnl looks ahead"):
            simulate(self.data, chain, capital=10_000.0)


class TestReport:
    data = panel()
    features = TestFit.features

    def test_classifier_scores_as_sklearn(self):
        from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

        label = U.close.forward("2h") > 0
        p = fit(self.features, label, model=LogisticRegression(), every="5d", over="10d")
        folds = p.report(self.data).folds
        P, Y = p(self.data).to_numpy(), label(self.data).to_numpy()
        assert len(folds) == len(range(239, self.data.bars, 120))
        for k, T in enumerate(range(239, self.data.bars, 120)):
            pk, yk = P[T : T + 120], Y[T : T + 120]
            ok = np.isfinite(pk) & (np.arange(T, T + len(pk))[:, None] + 2 < self.data.bars)
            row = folds.iloc[k]
            assert row["test_rows"] == ok.sum()
            if not ok.any():
                # - a last refit with no label in the data yet: no scores
                assert np.isnan(row["auc"]) and np.isnan(row["log_loss"])
                continue
            assert row["auc"] == pytest.approx(roc_auc_score(yk[ok], pk[ok]), rel=1e-12)
            assert row["accuracy"] == pytest.approx(accuracy_score(yk[ok], pk[ok] > 0.5), rel=1e-12)
            assert row["log_loss"] == pytest.approx(log_loss(yk[ok], pk[ok], labels=[False, True]), rel=1e-9)

    def test_regressor_scores_and_importances(self):
        from scipy import stats
        from sklearn.metrics import r2_score

        label = U.close.forward("2h")
        p = fit(self.features, label, model=LinearRegression(), every="5d", over="10d")
        report = p.report(self.data)
        P, Y = p(self.data).to_numpy(), label(self.data).to_numpy()
        T = 239
        pk, yk = P[T : T + 120], Y[T : T + 120]
        ok = np.isfinite(pk) & np.isfinite(yk)
        assert report.folds.iloc[0]["ic"] == pytest.approx(stats.spearmanr(pk[ok], yk[ok]).statistic, rel=1e-12)
        assert report.folds.iloc[0]["r2"] == pytest.approx(r2_score(yk[ok], pk[ok]), rel=1e-12)
        # - the first refit's coefficients, the model fitted by hand on its rows
        X = np.stack([f(self.data).to_numpy() for f in self.features.values()], axis=-1)[0 : T - 1].reshape(-1, 2)
        y = Y[0 : T - 1].reshape(-1)
        rows = np.isfinite(X).all(axis=1) & np.isfinite(y)
        want = LinearRegression().fit(X[rows], y[rows]).coef_
        np.testing.assert_allclose(report.importances.iloc[0].to_numpy(), want, rtol=1e-9)
        assert list(report.importances.columns) == ["r1", "r4"]

    def test_the_report_reuses_the_refits(self):
        Recorder.seen = []
        p = fit([U.time, U.close.ret("1h")], U.close.forward("2h") > 0, model=Recorder(), every="1d", over="10d")
        p(self.data)
        n = len(Recorder.seen)
        p.report(self.data)
        assert len(Recorder.seen) == n > 0
