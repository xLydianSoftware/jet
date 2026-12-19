"""
Runs read by name and by position, and a run's display.
"""

import numpy as np

from jet import Array, FixedLeverage, MarketData, Results, Simulator, after, costs, entry_by, exchanges, exit_by, market

U = exchanges.perps("BINANCE.UM")


def data(n: int = 1, bars: int = 96) -> MarketData:
    closes = 100 * np.exp(np.random.default_rng(3).normal(0, 0.01, (n, bars)).cumsum(axis=1))
    one = np.ones(n)
    return MarketData("2024-03-01", "1h", ["BTCUSDT", "ETHUSDT"][:n], closes, closes, closes, closes, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM")  # fmt: skip


def chain(every: int, n: int = 1, bars: int = 96):
    side = np.full((n, bars), np.nan)
    side[:, ::every] = 1.0
    side[-1, ::every] = -1.0
    return entry_by(market(Array(side, "side") * FixedLeverage(1.0))) >> exit_by(after("2h")) >> costs(U.fees(maker=0.0002, taker=0.0005))  # fmt: skip


class TestResults:
    def test_by_position_and_by_name(self):
        named = Simulator.simulate(data(), a=chain(6), b=chain(12), capital=10_000.0, instruments=("BTCUSDT",))
        assert isinstance(named, Results) and named[0] is named["a"] and named[-1] is named["b"]
        listed = Simulator.simulate(data(), chain(6), chain(12), capital=10_000.0, instruments=("BTCUSDT",))
        assert isinstance(listed, Results) and listed[1] is listed["1"]
        assert len(named[0].fills) == len(listed[0].fills) > 0

    def test_display_shows_the_tearsheets_figures(self):
        two = ("BTCUSDT", "ETHUSDT")
        run = Simulator.simulate(data(2, 24 * 20), chain(7, 2, 24 * 20), capital=10_000.0, instruments=two)
        s, perf = run.summary(), run.to_qubx().performance()
        assert np.allclose(
            [s["ret"], s["cagr"], s["sharpe"], s["dd"]],
            [100 * perf["gain"] / 10_000.0, perf["cagr"], perf["sharpe"], perf["mdd_pct"]], rtol=1e-9, atol=0,
        )  # fmt: skip
        assert f"{s['ret']:+,.2f} %" in repr(run) and "<table" in run._repr_html_()

    def test_runs_added(self):
        # - a run with no name is named by its position, as simulate(data, a, b) names them; a name taken already gives
        # - the run its position
        run = lambda every, **named: Simulator.simulate(data(), chain(every), capital=10_000.0, instruments=("BTCUSDT",))  # noqa: E731
        a, b = run(6), run(12)
        two = a + b
        assert isinstance(two, Results) and list(two) == ["0", "1"] and two[0] is a and two[1] is b
        named = Simulator.simulate(data(), x=chain(6), y=chain(12), capital=10_000.0, instruments=("BTCUSDT",))
        more = named + a + two
        assert list(more) == ["x", "y", "2", "0", "1"] and more["2"] is a and more["1"] is b
        assert list(two + two) == ["0", "1", "2", "3"]
        assert [s.name for s in two.to_qubx()] == ["0", "1"]

    def test_by_symbol_against_the_fills_and_the_tearsheet(self):
        import matplotlib

        matplotlib.use("Agg")
        from jet.result import Result

        two = ("BTCUSDT", "ETHUSDT")
        run = Simulator.simulate(data(2, 24 * 20), chain(7, 2, 24 * 20), capital=10_000.0, instruments=two)
        session = run.to_qubx()
        sheet = run.tearsheet().iloc[0]
        table = Result.by_symbol(session)
        fills = run.fills.assign(notional=(run.fills["qty"] * run.fills["price"]).abs())
        volume = fills.groupby("symbol")["notional"].sum()
        assert np.allclose(table.loc["Volume %", list(two)], 100 * volume[list(two)] / volume.sum(), rtol=1e-12)
        assert list(table.loc["N trades", list(two)]) == list(fills.groupby("symbol").size()[list(two)])
        assert table.loc["N trades"].sum() == sheet["Execs"]
        # - of the starting capital: the symbols' sum is the tearsheet's gain, a losing symbol negative
        assert np.isclose(table.loc["Gain %"].sum(), 100.0 * sheet["Gain"] / 10_000.0, atol=1e-4)   # - the tearsheet's Gain in cents
        gross = table.loc["Bps/volume", list(two)] * volume[list(two)] / 1e4
        assert np.isclose(gross.sum() / volume.sum() * 1e4, sheet["Bps volume"], atol=0.05)
        # - a losing run: the largest gain first, Gain % keeping each symbol's sign
        assert sheet["Gain"] < 0 and list(table.columns) == list(table.loc["Gain %"].sort_values(ascending=False).index)
        # - a symbol never traded, gain 0, is left out
        three = MarketData("2024-03-01", "1h", ["BTCUSDT", "ETHUSDT", "SOLUSDT"], *([np.vstack([data(2, 24 * 20).close, data(2, 24 * 20).close[:1]])] * 4), 0.1 * np.ones(3), 0.001 * np.ones(3), 0.001 * np.ones(3), 5 * np.ones(3), exchange="BINANCE.UM")  # fmt: skip
        side = np.full((3, 24 * 20), np.nan)
        side[:2, ::7], side[1, ::7] = 1.0, -1.0
        never = entry_by(market(Array(side, "side") * FixedLeverage(1.0))) >> exit_by(after("2h")) >> costs(U.fees(maker=0.0002, taker=0.0005))  # fmt: skip
        run3 = Simulator.simulate(three, never, capital=10_000.0, instruments=("BTCUSDT", "ETHUSDT", "SOLUSDT"))
        assert "SOLUSDT" not in Result.by_symbol(run3.to_qubx()).columns
