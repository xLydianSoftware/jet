"""
Market with its stop and take at prices of the market data, against Qubx's SignalRiskPositionTracker.

Signals come at set minutes. Each carries a stop and a take price read at its decision: a multiple of the decision
bar's close, or none. Qubx's strategy puts them on its signal (signal.stop, signal.take), and a SignalRiskPositionTracker
per side places them at the venue once the position reaches its target. The plan has a stop and a take already passed
when they are placed, signals without a stop or a take, a reversal and a repeated side.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer
from qubx.trackers.composite import CompositeTrackerPerSide
from qubx.trackers.riskctrl import SignalRiskPositionTracker
from qubx.trackers.sizers import FixedLeverageSizer, FixedRiskSizer

from jet import Array, Chain, FixedLeverage, FixedRisk, by_side, costs, entry_by, exchanges, exit_by, market, stop, take

U = exchanges.perps("BINANCE.UM")


class SignalLevels(IStrategy):
    """
    Emits the planned signal of each symbol at each decision, with its stop and take prices (None for none), on 1m
    bars. A decision is at a bar's last second.
    """

    plan: dict = {}  # - (side, stop, take) by decision time (ns) and symbol
    sizing: str = "risk"  # - "risk": FixedRiskSizer(risk_pct); "leverage": FixedLeverageSizer(leverage)
    risk_pct: float = 0.4  # - percent of equity risked at the stop
    leverage: float = 0.5  # - position value per unit of signal, as a multiple of the equity

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("1Min -1s")

    def on_event(self, ctx: IStrategyContext, event):
        now = int(ctx.time().astype("datetime64[ns]").astype(np.int64))
        out = []
        for i in ctx.instruments:
            if (now, i.symbol) in self.plan:
                side, stop, take = self.plan[(now, i.symbol)]
                if self.sizing == "risk" and side != 0 and stop is None:
                    # - Qubx's RiskController fails the run on a FixedRiskSizer signal without a stop (IndexError in
                    # - process_signals); jet drops the signal
                    continue
                out.append(i.signal(ctx.time(), side, stop=stop, take=take))
        return out

    def tracker(self, ctx: IStrategyContext):
        sizer = FixedRiskSizer(self.risk_pct, divide_by_symbols=True) if self.sizing == "risk" else FixedLeverageSizer(self.leverage, split_by_symbols=False)  # fmt: skip
        return CompositeTrackerPerSide(
            long_trackers=[SignalRiskPositionTracker(sizer, purpose="-LONG")],
            short_trackers=[SignalRiskPositionTracker(sizer, purpose="-SHORT")],
        )


class TestMarketLevels:
    panel = Panel()  # - bars shared by the Jet and Qubx runs
    # - (hour, minute, symbol, side, stop, take): the stop and take as multiples of the decision bar's close, None for
    # - none. BTC's long of 9:45 has its take under the bid, its long of 12:00 its stop over the bid, and ETH's short of
    # - 12:00 its stop under the ask: each fills as it is placed. ETH's short of 7:00 has no stop (FixedRisk drops it).
    plan = (
        (2, 10, "BTCUSDT", 1, 0.996, 1.006), (2, 10, "ETHUSDT", -1, 1.003, 0.995), (4, 0, "BTCUSDT", -1, 1.004, 0.994),
        (5, 30, "ETHUSDT", 1, 0.997, None), (7, 0, "ETHUSDT", -1, None, 0.996), (9, 45, "BTCUSDT", 1, 0.996, 0.9996),
        (12, 0, "BTCUSDT", 1, 1.0004, 1.006), (12, 0, "ETHUSDT", -1, 0.9996, 0.994), (16, 20, "ETHUSDT", 1, 0.995, 1.004),
        (17, 0, "ETHUSDT", 0, None, None), (20, 0, "BTCUSDT", -1, 1.003, 0.996), (25, 0, "ETHUSDT", -1, 1.004, 0.993),
        (28, 0, "BTCUSDT", 1, 0.996, 1.005), (30, 0, "BTCUSDT", 1, 0.994, 1.008),
    )  # fmt: skip

    def at(self, h: int, m: int) -> int:
        return int((pd.Timestamp(self.panel.start) + pd.Timedelta(3600 * h + 60 * m + 59, "s")).value)

    def levels(self) -> dict[tuple[int, str], tuple[float, float | None, float | None]]:
        """
        (side, stop, take) per decision time (ns) and symbol, the prices as the plan's multiples of the bar's close.
        """
        closes = {s: f["close"] for s, f in self.panel.frames().items()}
        out = {}
        for h, m, s, x, st, tk in self.plan:
            close = closes[s].iloc[closes[s].index.searchsorted(pd.Timestamp(self.at(h, m)), side="right") - 1]
            out[(self.at(h, m), s)] = (x, None if st is None else close * st, None if tk is None else close * tk)
        return out

    def jet_strategy(self, sizing: str, sides: bool) -> Chain:
        """
        The plan as a chain: stop and take prices as arrays over the bars, the decision bars' from the plan, the other
        bars' made up (a stop or take read at another bar than its decision's changes the run). With `sides`, the prices
        split into by_side(long=..., short=...).
        """
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        shape = (len(p.symbols), len(grid))
        signal = np.full(shape, np.nan)
        closes = np.array([f["close"].to_numpy() for f in p.frames().values()])
        stops, takes = closes * 0.97, closes * 1.03
        for (t, s), (x, st, tk) in self.levels().items():
            c, k = p.symbols.index(s), np.searchsorted(grid, t) - 1
            signal[c, k], stops[c, k], takes[c, k] = x, np.nan if st is None else st, np.nan if tk is None else tk
        sized = FixedRisk(0.004, per_symbol=True) if sizing == "risk" else FixedLeverage(0.5)
        stop_at, take_at = Array(stops, "stop"), Array(takes, "take")
        risk = by_side(long=stop(stop_at) | take(take_at), short=stop(stop_at) | take(take_at)) if sides else stop(stop_at) | take(take_at)  # fmt: skip
        return (
            entry_by(market(Array(signal, "signal") * sized))
            >> exit_by(risk)
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    @pytest.mark.parametrize("sides", [False, True])
    @pytest.mark.parametrize("sizing", ["risk", "leverage"])
    def test_fills_equal_to_qubx(self, sizing: str, sides: bool) -> None:
        qubx = self.panel.qubx(SignalLevels(plan=self.levels(), sizing=sizing))
        jet = self.panel.jet(self.jet_strategy(sizing, sides))
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
