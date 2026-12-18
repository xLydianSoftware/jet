"""
A universe changing at a bar's last second, after the bar's last price update (on daily bars the four updates end at
23:54:59.9 and a schedule of "1d" falls at 23:59:59), against Qubx.

Each day the universe becomes the symbols whose close rose on the day. At each decision every symbol of the universe
gets a target of 0.2 times the equity, and a symbol leaving it with a position gets 0 (Qubx's FixedLeverageSizer),
traded at the market. Decisions at 00:01, before the next bar's first update, or at the bar's last second.
"""

import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, at, costs, entry_by, exchanges, iff, market

U = exchanges.perps("BINANCE.UM")
MANY = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT")


class RoseToday(IStrategy):
    """
    The strategy above as a Qubx strategy, its universe from `lists` (day -> the symbols that rose on it), set at
    23:59:59 of the day.
    """

    lists: dict | None = None
    decide: str = "1 0 * * *"  # - the decisions' schedule

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1d"])
        initializer.set_event_schedule(self.decide)
        initializer.schedule("59 23 * * * 59", self._universe)

    def on_start(self, ctx: IStrategyContext) -> None:
        self._universe(ctx)

    def on_event(self, ctx: IStrategyContext, event) -> list:
        members = {i.symbol for i in self._members(ctx)}
        return [i.signal(ctx, 0.2 if i.symbol in members else 0.0) for i in ctx.instruments]

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))

    def _members(self, ctx: IStrategyContext) -> list:
        from qubx.core.lookups import lookup

        # - the day whose close decided the list: a callback at 23:59:59 runs at the next day's first update (00:05)
        day = (pd.Timestamp(ctx.time()) - pd.Timedelta("10min")).floor("1d")
        names = self.lists.get(day, [])
        return [i for i in (lookup.find_symbol("BINANCE.UM", s) for s in MANY) if i.symbol in names]

    def _universe(self, ctx: IStrategyContext) -> None:
        ctx.set_universe(self._members(ctx), if_has_position_then="wait_for_change")


class TestUniverseAfterLastUpdate:
    panel = Panel(symbols=MANY, prices=(30_000.0, 2_000.0, 100.0, 0.5, 0.1, 0.6), hours=24 * 40, seed=5, step=0.03, bar="1d", run_from="2024-03-03")  # fmt: skip

    def lists(self) -> dict:
        closes = pd.DataFrame({s: f["close"] for s, f in self.panel.frames().items()})
        rose = closes > closes.shift(1)
        return {day: [s for s in MANY if rose.loc[day, s]] for day in closes.index}

    def jet_strategy(self, decide: str | None) -> Chain:
        p = self.panel
        universe = (U.close > U.close.lag("1d")).at("1d")
        chain = universe >> at(decide) if decide else universe
        return chain >> entry_by(market(iff(universe, 0.2, 0.0) * FixedLeverage(1.0))) >> costs(U.fees(maker=p.maker, taker=p.taker))  # fmt: skip

    @pytest.mark.parametrize("jet_at, qubx_at", [("@00:01", "1 0 * * *"), (None, "59 23 * * * 59")])
    def test_fills_equal_to_qubx(self, jet_at: str | None, qubx_at: str) -> None:
        lists = self.lists()
        # - up to the data's last bar: jet's run ends at its open, the panel's Qubx run at its end (a 00:01 decision on it)
        before = lambda fills: fills[fills["time"] < self.panel.grid[-1]].reset_index(drop=True)  # noqa: E731
        qubx = before(self.panel.qubx(RoseToday(lists=lists, decide=qubx_at)))
        jet = before(self.panel.jet(self.jet_strategy(jet_at)))
        # - the universe changes many times, and most symbols are traded
        assert len({tuple(v) for v in lists.values()}) > 10 and qubx["symbol"].nunique() == len(MANY)
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
