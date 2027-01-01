"""
Decisions just after a bar's first update (at(..., after="open")) on every bar, through a gap of empty bars, against
Qubx: each symbol is held at +0.4 times the equity, then -0.4 from the first bar after the gap, so the order of the
gapped symbol is sent at the first decision after its gap. A bar with no price gives no new target.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, at, costs, entry_by, exchanges, market
from jet.expressions import Array

GAP = ("2024-03-01 03:00", "2024-03-01 03:10")  # - the first symbol has no bar in [from, to)


class FlipAfterGap(IStrategy):
    """
    The strategy above, as a Qubx strategy: a symbol is given a target only on a minute it has a bar of.
    """

    flip: str = GAP[1]

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("* * * * * 6")

    def on_event(self, ctx: IStrategyContext, event) -> list:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        minute = now - now % 60_000_000_000
        out = []
        for i in ctx.instruments:
            bars = ctx.ohlc(i, "1Min")
            if len(bars) and bars[0].time == minute:
                out.append(i.signal(ctx, -0.4 if now >= pd.Timestamp(self.flip).value else 0.4))
        return out

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))


class TestAfterOpenThroughAGap:
    def jet_strategy(self, panel: Panel) -> Chain:
        U = exchanges.perps("BINANCE.UM")
        side = Array(np.where(panel.grid >= pd.Timestamp(GAP[1]), -0.4, 0.4), "side") + U.close * 0  # - NaN: no bar
        return at("* * * * * 6", after="open") >> entry_by(market(side * FixedLeverage(1.0))) >> costs(U.fees(maker=panel.maker, taker=panel.taker))  # fmt: skip

    def check(self, panel: Panel) -> None:
        qubx = panel.qubx(FlipAfterGap())
        jet = panel.jet(self.jet_strategy(panel))
        first = qubx[(qubx["symbol"] == "BTCUSDT") & (qubx["time"] >= pd.Timestamp(GAP[1]))].iloc[0]
        # - Qubx sells at the first decision after the gap at the bid of the symbol's first price after it, its open
        half = panel.instruments[0].tick_size / 2
        assert first["time"] == pd.Timestamp(GAP[1]) + pd.Timedelta("6s") and first["qty"] < 0
        assert first["price"] == pytest.approx(panel.frames()["BTCUSDT"].loc[GAP[1], "open"] - half, abs=1e-9)
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_one_symbol_through_a_gap(self) -> None:
        self.check(Panel(symbols=("BTCUSDT",), prices=(30_000.0,), hours=6, gaps=(("BTCUSDT", *GAP),)))

    def test_a_gapped_symbol_beside_one_trading_through(self) -> None:
        self.check(Panel(hours=6, gaps=(("BTCUSDT", *GAP),)))
