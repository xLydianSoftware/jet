"""
Ladder against Qubx.

A symbol's ladder, in order:

  1. While the symbol's entry holds, a first bid rests under the last close and is moved at each decision.
  2. Once the first bid fills, two adds rest under the first fill's price, and a take rests above the average entry.
  3. The take's price depends on how many adds have filled. A buy cancels the take until the next decision.
  4. After 40 minutes half the position is sold at the market, and the adds still to come are halved.
  5. After 90 minutes the rest of the position is sold.

One ladder is open at a time: when one opens, the other symbol's first bid is cancelled. Decisions are one second
before a bar's end.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType, Deal, Instrument, Order
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer

from jet import Array, Chain, after, costs, entry_by, exit_by, iff, ladder, position, rules, take, exchanges
from jet.lengths import Length

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals


@dataclass
class SymbolLadder:
    """
    State of one symbol's ladder.

    The ladder starts with a first bid, a limit buy under the last close. Once the first bid fills, an add (a limit
    buy) rests at each of PlannedLadder's `levels` under the fill price, and a take sells the whole position above its
    average price.
    """

    on: bool = False  # - True while a ladder is open (first bid filled, position not yet closed)
    started: int = 0  # - open time (ns) of the bar where the first bid filled
    unit: float = 0.0  # - cash size of the filled first bid, the base for add sizes
    notional: float = np.nan  # - cash size of the resting first bid (NaN if none)
    entry_made: bool = False  # - True once a first bid has been placed
    level_price: list[float] = field(default_factory=list)  # - price of each add
    level_qty: list[float] = field(default_factory=list)  # - total quantity each add buys
    level_filled: list[float] = field(default_factory=list)  # - quantity each add has bought so far
    level_order: list[Order | None] = field(default_factory=list)  # - resting order of each add (None if none)
    add_filled: list[float] = field(default_factory=list)  # - quantity filled by each add's orders since the first bid
    first: Order | None = None  # - resting first bid (None if none)
    levels: list[float] | None = None  # - add levels of the resting first bid, read at its decision (None: the plan's)
    take: Order | None = None  # - resting take (None if none)
    half_done: bool = False  # - True once half the position has been sold


class PlannedLadder(IStrategy):
    """
    The ladder above, as a Qubx strategy.

    The first bid's notional is a fixed share of the starting capital. The entry is planned per decision time and
    symbol.
    """

    plan: set = set()  # - decision times (ns) and symbols where a first bid is placed
    capital: float = 10_000.0  # - starting capital the first bid is sized from
    size: float = 0.1  # - first bid size as a share of capital
    first_below: float = 0.002  # - how far under the last close the first bid sits, as a fraction
    levels: tuple = (-0.004, -0.008)  # - add prices relative to the first fill (-0.004 is 0.4% below)
    sizes: tuple = (1.0, 2.0)  # - add sizes as multiples of the first bid
    takes: tuple = (1.006, 1.008, 1.010)  # - take price as a multiple of the average entry, by number of adds filled
    half_after: str = "40min"  # - time after the first fill when half the position is sold
    all_after: str = "90min"  # - time after the first fill when the rest is sold
    max_positions: int = 1  # - maximum number of ladders open at once
    # - True: a buy under the venue's minimum, at its own price and at the mid, is sent at it, rounded up to the lot
    raise_to_min: bool = False
    # - multiplier of every add level at a decision time (ns) and symbol where a first bid is placed (missing: 1)
    scales: dict = {}
    _symbols: dict  # - ladder state per instrument
    _tags: dict[str, tuple[str, int]]  # - kind (first, add, take, sell) and add level of each order, by client order id
    _placing: tuple[str, int] | None  # - kind and add level of the order being sent (None otherwise)

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("1Min -1s")

    def on_start(self, ctx: IStrategyContext) -> None:
        n = len(self.levels)
        self._symbols = {
            i: SymbolLadder(
                level_price=[0.0] * n,
                level_qty=[0.0] * n,
                level_filled=[0.0] * n,
                level_order=[None] * n,
                add_filled=[0.0] * n,
            )  # fmt: skip
            for i in ctx.instruments
        }
        self._tags: dict[str, tuple[str, int]] = {}
        self._placing: tuple[str, int] | None = None

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        for i, x in self._symbols.items():
            if x.on:
                self._run(ctx, i, x, now)
        opened = self._opened()
        entered = set()
        for i, x in self._symbols.items():
            if (now, i.symbol) not in self.plan or opened >= self.max_positions or x.on:
                continue
            if any(self._tags.get(o.client_order_id, ("", 0))[0] != "first" for o in ctx.get_orders(i).values()):
                continue
            entered.add(i)
            # - the levels of the bid placed now, kept for the ladder its fill starts
            x.levels = [lv * self.scales.get((now, i.symbol), 1.0) for lv in self.levels]
            self._first_bid(ctx, i, x, ctx.ohlc(i, "1Min")[0].close * (1 - self.first_below), self.capital * self.size)
            opened = self._opened()
        for i, x in self._symbols.items():
            if x.first is None or i in entered or x.on:
                continue
            if self._live(ctx, i, x.first):
                ctx.cancel_order(client_order_id=x.first.client_order_id)
                x.notional = np.nan
            x.first = None

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        order = ctx.find_order_by_id(deal.order_id)
        tag, level = self._placing if order is None or order.client_order_id not in self._tags else self._tags[order.client_order_id]  # fmt: skip
        x = self._symbols[instrument]
        started = self._after_fill(ctx, instrument, x, deal, tag, level)
        if deal.amount <= 0:
            return
        if started:
            if self._opened() >= self.max_positions:
                for o, y in self._symbols.items():
                    if not y.on:
                        self._cancel(ctx, o, y.first)
                        y.notional = np.nan
            self._place_adds(ctx, instrument, x)
        self._cancel(ctx, instrument, x.take)

    def _after_fill(self, ctx: IStrategyContext, i: Instrument, x: SymbolLadder, deal: Deal, tag: str, level: int) -> bool:  # fmt: skip
        if tag == "add":
            x.add_filled[level] += deal.amount
        started = False
        if deal.amount > 0 and not x.on and x.entry_made:
            self._start(x, deal)
            started = True
        if x.on:
            x.level_filled = list(x.add_filled)
            if deal.amount < 0 and abs(ctx.get_position(i).quantity) < i.min_size:
                ctx.cancel_orders(i)
                x.on = False
        return started

    def _start(self, x: SymbolLadder, deal: Deal) -> None:
        t = deal.time.astype("datetime64[ns]").astype(np.int64).item()
        x.on, x.started, x.half_done = True, t - t % 60_000_000_000, False
        x.unit = deal.amount * deal.price if np.isnan(x.notional) else x.notional
        for k, (lv, size) in enumerate(zip(self.levels if x.levels is None else x.levels, self.sizes)):
            x.level_price[k] = deal.price * (1 + lv)
            x.level_qty[k] = x.unit * size / x.level_price[k]
            x.level_filled[k] = 0.0

    def _run(self, ctx: IStrategyContext, i: Instrument, x: SymbolLadder, now: int) -> None:
        age = now - x.started
        if not x.half_done and age >= pd.Timedelta(Length.of(self.half_after).ns, "ns").value:
            x.half_done = True
            held = ctx.get_position(i).quantity
            for k in range(len(self.levels)):
                if not self._done(i, x, k):
                    x.level_qty[k] = x.level_filled[k] + (x.level_qty[k] - x.level_filled[k]) * 0.5
            self._cancel(ctx, i, x.take)
            for o in x.level_order:
                self._cancel(ctx, i, o)
            self._send(ctx, i, -held * 0.5, None, ("sell", 0))
            if not x.on:
                return
        if age >= pd.Timedelta(Length.of(self.all_after).ns, "ns").value:
            ctx.cancel_orders(i)
            self._send(ctx, i, -ctx.get_position(i).quantity, None, ("sell", 0))
            return
        self._place_adds(ctx, i, x)
        self._place_take(ctx, i, x)

    def _place_adds(self, ctx: IStrategyContext, i: Instrument, x: SymbolLadder) -> None:
        for k in range(len(self.levels)):
            if self._done(i, x, k) or self._live(ctx, i, x.level_order[k]):
                continue
            rest = x.level_qty[k] - x.level_filled[k]
            if rest < i.min_size and not self.raise_to_min:
                continue
            # - an add over the market fills inside ctx.trade: its fill is in level_filled when the order comes back
            filled = x.level_filled[k]
            order = self._send(ctx, i, self._buy(ctx, i, rest, x.level_price[k]), x.level_price[k], ("add", k))
            if order is None:
                continue
            x.level_order[k] = order
            x.level_qty[k] = filled + order.quantity

    def _place_take(self, ctx: IStrategyContext, i: Instrument, x: SymbolLadder) -> None:
        p = ctx.get_position(i)
        if self._live(ctx, i, x.take) or p.quantity < i.min_size:
            return
        n = 0
        while n < len(self.levels) and self._done(i, x, n):
            n += 1
        x.take = self._send(ctx, i, -p.quantity, p.position_avg_price * self.takes[min(n, len(self.takes) - 1)], ("take", 0))  # fmt: skip

    def _first_bid(self, ctx: IStrategyContext, i: Instrument, x: SymbolLadder, price: float, notional: float) -> None:
        if self._live(ctx, i, x.first):
            ctx.cancel_order(client_order_id=x.first.client_order_id)
            order = self._send(ctx, i, self._buy(ctx, i, notional / price, price), price, ("first", 0))
            if order is not None:
                x.first, x.notional = order, notional
            return
        x.add_filled = [0.0] * len(self.levels)
        x.notional, x.entry_made = notional, True
        x.first = self._send(ctx, i, self._buy(ctx, i, notional / price, price), price, ("first", 0))
        if x.first is None:
            x.notional = np.nan

    def _send(self, ctx: IStrategyContext, i: Instrument, amount: float, price: float | None, tag: tuple[str, int]) -> Order | None:  # fmt: skip
        # - a fill inside ctx.trade arrives before the order is returned: its tag is the one being placed
        self._placing = tag
        try:
            order = ctx.trade(i, amount, price=price)
        finally:
            self._placing = None
        if order is not None:
            self._tags[order.client_order_id] = tag
        return order

    def _buy(self, ctx: IStrategyContext, i: Instrument, amount: float, price: float) -> float:
        # - the venue checks the minimum notional at the order's own limit price, Qubx's get_min_size at the mid
        if not self.raise_to_min:
            return amount
        least = max(ctx.get_min_size(i, amount), i.min_size)
        if i.min_notional > 0:
            least = max(least, i.min_notional / (i.round_price_down(price) * i.quantity_multiplier))
        return amount if i.round_size_down(amount) >= least else i.round_size_up(least)

    def _done(self, i: Instrument, x: SymbolLadder, k: int) -> bool:
        return x.level_qty[k] - x.level_filled[k] < i.lot_size / 2 or x.level_filled[k] >= x.level_qty[k]

    def _opened(self) -> int:
        return sum(x.on for x in self._symbols.values())

    @staticmethod
    def _live(ctx: IStrategyContext, i: Instrument, order: Order | None) -> bool:
        return order is not None and any(o.client_order_id == order.client_order_id for o in ctx.get_orders(i).values())  # fmt: skip

    def _cancel(self, ctx: IStrategyContext, i: Instrument, order: Order | None) -> None:
        if self._live(ctx, i, order):
            ctx.cancel_order(client_order_id=order.client_order_id)


class RepricedTake(PlannedLadder):
    """
    The ladder with its take cancelled and placed again at each decision, at the average entry times
    1 + max(0, margins[n] - coef x d x close / scale x hours held): n the adds filled, d the share of the whole ladder
    (first bid and every add) bought by then, `scale` a number per symbol.
    """

    margins: tuple = (0.006, 0.008, 0.010)  # - take over the average entry by number of adds filled, before the age term
    # - how fast the take falls per hour held, for a whole ladder at close = scale: on TestLadder's panel 4 of the 12
    # - takes fill at the average entry, where the take stops falling
    coef: float = 0.1
    scale: dict = {}  # - number each symbol's close is divided by

    def _place_take(self, ctx: IStrategyContext, i: Instrument, x: SymbolLadder) -> None:
        self._cancel(ctx, i, x.take)
        p = ctx.get_position(i)
        if p.quantity < i.min_size:
            return
        n = 0
        while n < len(self.levels) and self._done(i, x, n):
            n += 1
        bought = np.cumsum([1.0, *self.sizes])
        d = float(bought[n] / bought[-1])
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        close = ctx.ohlc(i, "1Min")[0].close
        m = self.margins[n] - (self.coef * d) * (close / self.scale[i.symbol]) * ((now - x.started) / 3_600_000_000_000)
        x.take = self._send(ctx, i, -p.quantity, p.position_avg_price * (1.0 + (m if m > 0 else 0.0)), ("take", 0))


class TestLadder:
    panel = Panel(seed=5)  # - bars shared by the Jet and Qubx runs
    # - (symbol, first decision, last decision) of each stretch the entry holds, as "hours:minutes" into the panel
    entries = (
        ("BTCUSDT", "2:00", "2:30"), ("ETHUSDT", "2:10", "2:40"), ("ETHUSDT", "6:00", "6:20"),
        ("BTCUSDT", "6:05", "6:25"), ("BTCUSDT", "11:00", "11:20"), ("ETHUSDT", "15:00", "15:20"),
        ("BTCUSDT", "19:30", "19:50"), ("ETHUSDT", "19:35", "19:55"), ("ETHUSDT", "25:00", "25:30"),
        ("BTCUSDT", "29:00", "29:20"),
    )  # fmt: skip

    def decisions(self) -> set[tuple[int, str]]:
        """
        Decision times (ns, one second before a bar's end) and symbols where the entry holds.
        """
        day = pd.Timestamp(self.panel.start)
        at = lambda hm: day + pd.Timedelta(3600 * int(hm.split(":")[0]) + 60 * int(hm.split(":")[1]) + 59, "s")  # noqa: E731
        out = set()
        for s, a, b in self.entries:
            for t in pd.date_range(at(a), at(b), freq="1min"):
                out.add((int(t.value), s))
        return out

    def jet_strategy(self, raise_to_min: bool = False) -> Chain:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        entry = np.zeros((len(p.symbols), len(grid)), dtype=bool)
        for t, s in self.decisions():
            entry[p.symbols.index(s), np.searchsorted(grid, t) - 1] = True
        dip = Array(entry, "entry")
        return (
            entry_by(ladder(dip, size=0.1, first_below=0.002, adds=[(-0.004, 1.0), (-0.008, 2.0)], raise_to_min=raise_to_min))
            >> rules(max_positions=1)
            >> exit_by(take([position.avg_price * x for x in (1.006, 1.008, 1.010)]) | after("40min", part=0.5) | after("90min"))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )  # fmt: skip

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(PlannedLadder(plan=self.decisions(), capital=self.panel.capital))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)



class TestLadderAddsFilledWhenPlaced(TestLadder):
    """
    Bars moving 0.5 % a minute: adds placed under a first fill the price has already passed fill as they are placed
    (Qubx fills them inside ctx.trade, before the order comes back), and each level is bought once.
    """

    panel = Panel(seed=5, step=0.005)

    def test_each_level_is_bought_once(self) -> None:
        run = self.panel.jet_result(self.jet_strategy())
        assert run.counts["add_filled_at_placement"] > 0
        bought, held = set(), {}
        for f in run.fills.itertuples():
            if f.qty > 0 and held.get(f.symbol, 0.0) <= 0:
                bought = {b for b in bought if b[0] != f.symbol}
            if f.tag == "add":
                assert (f.symbol, f.level) not in bought, f"{f.symbol} add {f.level} bought again at {f.time}"
                bought.add((f.symbol, f.level))
            held[f.symbol] = round(held.get(f.symbol, 0.0) + f.qty, 9)


class TestLadderRaisedToMinimum(TestLadder):
    # - 150 of capital: first bids of 15, more than a lot under BTCUSDT's 50 and ETHUSDT's 20 minimums (Qubx rounds an
    # - order up by one lot when that reaches the minimum, and refuses it otherwise). ETHUSDT at 20: its lot is 0.1 % of
    # - the minimum, so the minimum at a bid's own price (0.2 % to 0.8 % under the mid) is lots above the mid's
    panel = Panel(seed=5, capital=150.0, prices=(30_000.0, 20.0))

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(PlannedLadder(plan=self.decisions(), capital=self.panel.capital, raise_to_min=True))
        jet = self.panel.jet(self.jet_strategy(raise_to_min=True))
        assert (qubx["symbol"] == "BTCUSDT").sum() > 5 and (qubx["symbol"] == "ETHUSDT").sum() > 5
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_without_it_a_buy_under_the_minimum_is_not_placed(self) -> None:
        # - every first bid is refused, as Qubx refuses it (adjust_size), so no ladder starts
        assert len(self.panel.jet(self.jet_strategy())) == 0


class TestLadderLevelsPerLadder(TestLadder):
    """
    Add levels as expressions: each ladder takes them from the decision that placed the first bid which filled, and
    keeps them while it is open, whatever the levels' later values.
    """

    def scales(self) -> dict:
        rng = np.random.default_rng(11)
        return {key: float(rng.choice([1.0, 1.5, 2.5])) for key in sorted(self.decisions())}

    def jet_levels(self, scales: dict) -> Chain:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        # - off the decisions the multiplier is 3, a value no ladder may read
        mult = np.full((len(p.symbols), len(grid)), 3.0)
        for (t, s), m in scales.items():
            mult[p.symbols.index(s), np.searchsorted(grid, t) - 1] = m
        m = Array(mult, "mult")
        return self.jet_strategy().replace(adds=[(-0.004 * m, 1.0), (-0.008 * m, 2.0)])

    def test_levels_per_ladder_equal_to_qubx(self) -> None:
        scales = self.scales()
        qubx = self.panel.qubx(PlannedLadder(plan=self.decisions(), capital=self.panel.capital, scales=scales))
        jet = self.panel.jet(self.jet_levels(scales))
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
        # - the scaled levels move the adds: the run differs from the one with fixed levels
        assert not jet.equals(self.panel.jet(self.jet_strategy()))

    def test_constant_levels_as_expressions_equal_numbers(self) -> None:
        p = self.panel
        one = Array(np.ones((len(p.symbols), len(p.grid))), "one")
        numbers = self.panel.jet(self.jet_strategy())
        expressions = self.panel.jet(self.jet_strategy().replace(adds=[(-0.004 * one, 1.0), (-0.008 * one, 2.0)]))
        pd.testing.assert_frame_equal(expressions, numbers, check_exact=True)


class TestLadderTakeByAge(TestLadder):
    """
    A take whose multiple of position.avg_price varies by bar and symbol and reads position.age: placed again at each
    decision, against a Qubx strategy that re-prices its take the same way (RepricedTake).
    """

    scale = {"BTCUSDT": 30_000.0, "ETHUSDT": 2_000.0}

    def jet_repriced(self) -> Chain:
        p, q = self.panel, RepricedTake
        scale = Array(np.array([[self.scale[s]] for s in p.symbols]) * np.ones((1, len(p.grid))), "scale")
        var = U.close / scale
        hours = position.age / "1h"
        bought = np.cumsum([1.0, *q.sizes])
        margins = [m - (q.coef * float(b / bought[-1])) * var * hours for m, b in zip(q.margins, bought)]
        return (
            entry_by(ladder(Array(self.entries_array(), "entry"), size=0.1, first_below=0.002, adds=[(-0.004, 1.0), (-0.008, 2.0)]))
            >> rules(max_positions=1)
            >> exit_by(take([position.avg_price * (1 + iff(m > 0, m, 0)) for m in margins]) | after("40min", part=0.5) | after("90min"))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )  # fmt: skip

    def entries_array(self) -> np.ndarray:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        entry = np.zeros((len(p.symbols), len(grid)), dtype=bool)
        for t, s in self.decisions():
            entry[p.symbols.index(s), np.searchsorted(grid, t) - 1] = True
        return entry

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(RepricedTake(plan=self.decisions(), capital=self.panel.capital, scale=self.scale))
        jet = self.panel.jet(self.jet_repriced())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
        # - the re-priced take moves the exits: the run differs from the one with takes fixed by number of adds
        assert not jet.equals(self.panel.jet(self.jet_strategy()))

    def test_a_chain_sharing_the_ladder_with_another_take_runs_as_alone(self) -> None:
        # - replace(exit_by=...) keeps the ladder object: each run reads its own take, in either order
        fixed = self.jet_repriced().replace(exit_by=exit_by(take([position.avg_price * x for x in (1.006, 1.008, 1.010)]) | after("40min", part=0.5) | after("90min")))  # fmt: skip
        moving = fixed.replace(exit_by=self.jet_repriced().steps[-2])
        alone_fixed, alone_moving = self.panel.jet(fixed), self.panel.jet(self.jet_repriced())
        for _ in range(2):
            pd.testing.assert_frame_equal(self.panel.jet(moving), alone_moving, check_exact=True)
            pd.testing.assert_frame_equal(self.panel.jet(fixed), alone_fixed, check_exact=True)
