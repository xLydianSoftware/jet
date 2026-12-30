"""
The chain's rules(...) step.

  1. Spelling: entry_by(...)'s old limits raise an error giving their rules(...) spelling; a rule a tactic does not read
     raises an error naming both.
  2. market with rules(only_flat=..., max_entries=..., per="1d") against a Qubx strategy that applies the same rules to
     the signals it emits, with stops and takes at the venue, time exits and planned exits at the market.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import Deal, Instrument
from qubx.core.interfaces import IStrategyContext
from test_market import PlannedSignals

from jet import (
    Array,
    Chain,
    FixedLeverage,
    FixedRisk,
    Stagger,
    after,
    by_side,
    costs,
    entry_by,
    exchanges,
    exit_by,
    ladder,
    limit,
    market,
    position,
    rules,
    stop,
    stops,
    take,
    when,
)

U = exchanges.perps("BINANCE.UM")
DAY = 86_400_000_000_000
MINUTE = 60_000_000_000


class TestSpelling:
    signal = Array(np.ones((1, 3)), "signal")

    def test_old_limits_of_entry_by_give_the_rules_spelling(self) -> None:
        tactic = ladder(Array(np.ones((1, 3), dtype=bool), "entry"), size=0.1, first_below=0.002)
        with pytest.raises(TypeError, match=r"entry_by\(ladder\(...\)\) >> rules\(max_positions=4, rank_by=...\)"):
            entry_by(tactic, max_entries=4, rank_by=self.signal)
        with pytest.raises(TypeError, match=r"rules\(max_entries=1, per='1d'\)"):
            entry_by(stops(long=self.signal) * FixedLeverage(1.0), max_entries=1, per="1d")
        with pytest.raises(TypeError, match=r"rules\(max_positions=10, unique_legs=True\)"):
            entry_by(tactic, max_entries=10, unique_legs=True)

    @pytest.mark.parametrize(
        "tactic, given, says",
        [
            ("ladder", dict(only_flat=True), r"only_flat=\) with ladder\(...\) is not built: ladder reads max_pos"),
            ("ladder", dict(max_entries=2, per="1d"), r"rules\(max_entries=, per=\) with ladder"),
            ("market", dict(max_positions=3), r"rules\(max_positions=\) with market"),
            ("market", dict(rank_by=1.0), r"rules\(rank_by=\) with market"),
            ("stops", dict(only_flat=True), r"rules\(only_flat=\) with stops"),
            ("ladder", dict(unique_legs=True), r"rules\(unique_legs=\) with ladder"),
            ("limit", dict(max_positions=3), r"limit reads no rules"),
        ],
    )
    def test_a_rule_the_tactic_does_not_read_raises(self, tactic: str, given: dict, says: str) -> None:
        tactics = {
            "ladder": ladder(Array(np.ones((1, 3), dtype=bool), "entry"), size=0.1, first_below=0.002),
            "market": market(self.signal * FixedLeverage(1.0)),
            "stops": stops(long=self.signal) * FixedLeverage(1.0),
            "limit": limit(Stagger(1, self.signal)),
        }
        with pytest.raises(NotImplementedError, match=says):
            entry_by(tactics[tactic]) >> rules(**given)

    def test_max_entries_counts_per_period(self) -> None:
        with pytest.raises(ValueError, match="give per="):
            rules(max_entries=2)
        with pytest.raises(ValueError, match="give max_entries="):
            rules(per="1d")


class RuledSignals(PlannedSignals):
    """
    PlannedSignals with exits made by the strategy itself and the rules applied to the signals it emits.

    At each decision:

      1. A position held `hold` ns (from the bar of its opening fill, or of the entry that last replaced an exit), or
         with a planned exit, is closed at the market, unless a signal of the symbol at this decision replaces the close:
         never with `only_flat`; a signal of the other side only while the day has entries left, taking one.
      2. `only_flat`: a signal other than 0 on a symbol still holding a position is not emitted.
      3. `max_entries`: a signal opening a position (flat, or the other side held) is not emitted once the UTC day's
         entries are used, those filled today and those this decision has emitted, in the order of `symbols`. An
         entry counts at its fill.

    The symbols are read in the order of `symbols`, jet's order of the data: the order of ctx.instruments changes from
    one process to the next (with PYTHONHASHSEED).
    """

    hold: int = 0  # - time (ns) a position is held before it is closed (0: none)
    exits: dict = {}  # - planned exits by decision time (ns) and symbol
    only_flat: bool = False
    max_entries: int = -1  # - entries a UTC day (-1: no limit)
    symbols: tuple = ()  # - the order the symbols are read in

    def on_start(self, ctx: IStrategyContext) -> None:
        self._restart: dict[str, int] = {}  # - symbol -> time of the entry that last replaced an exit
        self._filled: dict[int, int] = {}  # - UTC day -> entries filled
        self._sent: dict[str, int] = {}  # - symbol -> side (+1, -1) of the entry emitted at the last decision

    def on_event(self, ctx: IStrategyContext, event):
        now = int(ctx.time().astype("datetime64[ns]").astype(np.int64))
        taken = 0

        def left() -> bool:
            return self.max_entries < 0 or self._filled.get(now // DAY, 0) + taken < self.max_entries

        held, replaced = {}, set()
        self._sent = {}
        instruments = sorted(ctx.instruments, key=lambda i: self.symbols.index(i.symbol))
        for i in instruments:
            p = ctx.positions[i]
            side = -1 if abs(p.quantity) < i.min_size else (0 if p.quantity > 0 else 1)
            s = self.plan.get((now, i.symbol))
            if side >= 0:
                start = max(int(p.episode_start_time.astype("datetime64[ns]").astype(np.int64)), self._restart.get(i.symbol, 0))  # fmt: skip
                due = (now, i.symbol) in self.exits or (self.hold > 0 and now - (start - start % MINUTE) >= self.hold)
                if due:
                    enters = bool(s) and not self.only_flat
                    if enters and (0 if s > 0 else 1) != side:
                        enters = left()
                        taken += int(enters)
                    if enters:
                        self._restart[i.symbol] = now
                        replaced.add(i.symbol)
                    else:
                        ctx.trade(i, -p.quantity)
                        side = -1
            held[i.symbol] = side
        out = []
        for i in instruments:
            s = self.plan.get((now, i.symbol))
            if s is None:
                continue
            if s != 0:
                x = 0 if s > 0 else 1
                if self.only_flat and held[i.symbol] >= 0:
                    continue
                if held[i.symbol] != x and i.symbol not in replaced:
                    if not left():
                        continue
                    taken += 1
                if held[i.symbol] != x:
                    self._sent[i.symbol] = 1 if x == 0 else -1
            out.append(i.signal(ctx.time(), s))
        return out

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        # - the entry's own fill: a take filled as it is placed comes the other way
        if self._sent.get(instrument.symbol) == np.sign(deal.amount):
            day = deal.time.astype("datetime64[ns]").astype(np.int64).item() // DAY
            self._filled[day] = self._filled.get(day, 0) + 1
            self._sent.pop(instrument.symbol)


class TestMarketRules:
    """
    market with rules(...) against RuledSignals: longs and shorts, repeated sides, reversals and closes, two days.
    Stops and takes rest at the venue (3 and 5 volatilities for a long, 2 and 4 for a short), positions close after 3h,
    and planned exits close at the market. At 25:30 both symbols signal an entry; at 3:00, 27:00 and 28:00 a planned
    exit and a signal of the same symbol come at one decision (at 3:00 the other side of ETH's short: with 3 entries a
    day it takes the day's last entry and replaces the exit, with 2 the exit closes).
    """

    panel = Panel()
    volatility = {"BTCUSDT": 90.0, "ETHUSDT": 7.0}
    # - (hour, minute, symbol, side), hours from the first day's midnight UTC
    plan = (
        (2, 10, "BTCUSDT", 1), (2, 10, "ETHUSDT", -1), (2, 40, "BTCUSDT", 1), (3, 0, "ETHUSDT", 1), (4, 0, "BTCUSDT", 0),
        (5, 0, "BTCUSDT", -1), (6, 0, "ETHUSDT", 0), (8, 0, "ETHUSDT", 1), (9, 30, "BTCUSDT", 1), (13, 0, "ETHUSDT", -1),
        (22, 0, "BTCUSDT", -1), (24, 10, "BTCUSDT", 1), (25, 0, "BTCUSDT", 0), (25, 30, "BTCUSDT", -1),
        (25, 30, "ETHUSDT", -1), (27, 0, "BTCUSDT", -1), (28, 0, "ETHUSDT", 1), (29, 0, "ETHUSDT", 1),
        (31, 0, "BTCUSDT", 1), (33, 0, "BTCUSDT", -1),
    )  # fmt: skip
    exits = ((3, 0, "ETHUSDT"), (9, 0, "ETHUSDT"), (27, 0, "BTCUSDT"), (28, 0, "ETHUSDT"))

    def at(self, h: int, m: int) -> int:
        return int((pd.Timestamp(self.panel.start) + pd.Timedelta(3600 * h + 60 * m + 59, "s")).value)

    def qubx_strategy(self, only_flat: bool, max_entries: int | None) -> RuledSignals:
        return RuledSignals(
            plan={(self.at(h, m), s): x for h, m, s, x in self.plan}, volatility=self.volatility, hold=3 * 3600 * 10**9,
            exits={(self.at(h, m), s) for h, m, s in self.exits}, only_flat=only_flat,
            max_entries=-1 if max_entries is None else max_entries, symbols=self.panel.symbols,
        )  # fmt: skip

    def jet_strategy(self, only_flat: bool, max_entries: int | None) -> Chain:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        bar = lambda h, m: np.searchsorted(grid, self.at(h, m)) - 1  # noqa: E731
        signal = np.full((len(p.symbols), len(grid)), np.nan)
        for h, m, s, x in self.plan:
            signal[p.symbols.index(s), bar(h, m)] = x
        exits = np.zeros(signal.shape, dtype=bool)
        for h, m, s in self.exits:
            exits[p.symbols.index(s), bar(h, m)] = True
        vol = Array(np.array([[self.volatility[s]] * len(grid) for s in p.symbols]), "volatility")
        chain = entry_by(market(Array(signal, "signal") * FixedRisk(0.04, per_symbol=True)))
        if only_flat or max_entries is not None:
            chain = chain >> rules(only_flat=only_flat, max_entries=max_entries, per="1d" if max_entries else None)
        return (
            chain
            >> exit_by(by_side(
                long=stop(position.open_price - 3.0 * vol) | take(position.open_price + 5.0 * vol),
                short=stop(position.open_price + 2.0 * vol) | take(position.open_price - 4.0 * vol),
            ) | after("3h") | when(Array(exits, "exit")))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )  # fmt: skip

    def entries_a_day(self, fills: pd.DataFrame) -> pd.Series:
        """
        Fills that leave their symbol on a side it did not hold before, per UTC day.
        """
        out = []
        for _, f in fills.groupby("symbol", sort=False):
            q = f["qty"].cumsum().round(9)
            before, after = np.sign(q.shift(fill_value=0.0)), np.sign(q)
            out.append(f["time"][(after != 0) & (after != before)])
        return pd.concat(out).dt.floor("1D").value_counts().sort_index()

    @pytest.mark.parametrize("only_flat, max_entries", [(True, None), (False, 2), (False, 3), (True, 2)])
    def test_fills_equal_to_qubx(self, only_flat: bool, max_entries: int | None) -> None:
        qubx = self.panel.qubx(self.qubx_strategy(only_flat, max_entries))
        jet = self.panel.jet(self.jet_strategy(only_flat, max_entries))
        assert len(qubx) >= 8
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
        # - the rules change the run
        free = self.panel.jet(self.jet_strategy(False, None))
        assert not jet.equals(free)
        if max_entries is not None:
            entries = self.entries_a_day(jet)
            assert entries.max() == max_entries and self.entries_a_day(free).max() > max_entries

    def test_no_rules_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(self.qubx_strategy(False, None))
        jet = self.panel.jet(self.jet_strategy(False, None))
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
