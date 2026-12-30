"""
Daily bars cut on a clock: U.ohlc("1d", tz=...), each day from midnight to midnight on that clock, against pandas on
1-minute bars.

The clock is New York's time plus 6 hours, whose midnight is 18:00 in New York: a day of 23 hours on 2025-03-09 and of
25 hours on 2025-11-02, when New York's clock changes. A decision reads the last day closed by its time.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel

from jet import FixedLeverage, entry_by, exchanges, iff, market
from jet.simulation import SimulationSettings, Simulator

U = exchanges.perps("BINANCE.UM")
CLOCK = "America/New_York+6h"  # - midnight on this clock is 18:00 in New York
NEW_YORK = "America/New_York"
SECOND = 1_000_000_000


def panel(start: str, days: int) -> Panel:
    return Panel(start=start, hours=24 * days, run_from=start)


def days_by_pandas(p: Panel, symbol: str) -> pd.DataFrame:
    """
    The symbol's 1-minute bars aggregated by date on the clock with pandas: open, high, low and close, and each day's
    open and close in UTC (the clock's midnights).
    """
    f = p.frames()[symbol]
    wall = f.index.tz_localize("UTC").tz_convert(NEW_YORK).tz_localize(None) + pd.Timedelta(hours=6)
    g = f.groupby(wall.normalize())
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last()})  # fmt: skip
    midnight = lambda d: (d - pd.Timedelta(hours=6)).tz_localize(NEW_YORK).tz_convert("UTC").tz_localize(None)  # noqa: E731
    out["opens"] = midnight(out.index)
    out["closes"] = midnight(out.index + pd.Timedelta(days=1))
    return out


def as_of_closed(days: pd.DataFrame, p: Panel) -> np.ndarray:
    """
    The close of the last day closed at each decision of the 1-minute bars (a bar's last second), NaN before the first.
    """
    decisions = p.grid.values.astype(np.int64) + 59 * SECOND
    j = np.searchsorted(days["closes"].values.astype(np.int64), decisions, side="right") - 1
    return np.where(j >= 0, days["close"].to_numpy()[np.maximum(j, 0)], np.nan)


class TestDaysOnAClock:
    @pytest.mark.parametrize("start", ["2025-03-06", "2025-10-29"])
    def test_days_equal_to_pandas_across_the_clock_changes(self, start: str) -> None:
        p = panel(start, 7)
        days = p.market_data().coarse("1d", tz=CLOCK)
        for c, s in enumerate(p.symbols):
            want = days_by_pandas(p, s)
            assert days.bars == len(want)
            for name in ("open", "high", "low", "close"):
                np.testing.assert_array_equal(getattr(days, name)[c], want[name].to_numpy())
            np.testing.assert_array_equal(days.opens, want["opens"].values.astype(np.int64))
            np.testing.assert_array_equal(days.closes, want["closes"].values.astype(np.int64))
        hours = pd.Series((days.closes - days.opens) / 3_600e9, index=pd.to_datetime(days.grid).date)
        changed = pd.Timestamp("2025-03-09" if start < "2025-06" else "2025-11-02").date()
        assert hours[changed] == (23 if start < "2025-06" else 25)
        assert (hours.drop(changed) == 24).all()

    @pytest.mark.parametrize("day, utc", [("2025-03-07", "23:00"), ("2025-03-10", "22:00")])
    def test_a_decision_reads_the_day_only_from_18_00_new_york(self, day: str, utc: str) -> None:
        # - 18:00 New York is 23:00 UTC before the change of 2025-03-09 and 22:00 UTC after it
        p = panel("2025-03-05", 7)
        data = p.market_data()
        got = U.ohlc("1d", tz=CLOCK).close(data)
        one = U["ETHUSDT"].ohlc("1d", tz=CLOCK).close(data)
        days = days_by_pandas(p, "BTCUSDT")
        at = pd.Timestamp(f"{day} {utc}")
        before, on = at - pd.Timedelta(minutes=1), at
        assert got.loc[before, "BTCUSDT"] == days.loc[pd.Timestamp(day) - pd.Timedelta(days=1), "close"]
        assert got.loc[on, "BTCUSDT"] == days.loc[pd.Timestamp(day), "close"] == p.frames()["BTCUSDT"].loc[before, "close"]  # fmt: skip
        eth = days_by_pandas(p, "ETHUSDT")
        assert (one.loc[before] == eth.loc[pd.Timestamp(day) - pd.Timedelta(days=1), "close"]).all()
        assert (one.loc[on] == eth.loc[pd.Timestamp(day), "close"]).all()

    def test_every_decision_reads_the_last_day_closed(self) -> None:
        p = panel("2025-10-29", 7)
        got = U.ohlc("1d", tz=CLOCK).close(p.market_data())
        for s in p.symbols:
            np.testing.assert_array_equal(got[s].to_numpy(), as_of_closed(days_by_pandas(p, s), p))

    def test_two_clocks_in_one_chain(self) -> None:
        p = panel("2025-03-05", 7)
        data = p.market_data()
        on_clock, on_utc = U.ohlc("1d", tz=CLOCK).close, U.ohlc("1d").close
        side = iff(on_clock > on_utc, 1.0, -1.0)
        chain = U[list(p.symbols)] >> entry_by(market(side * FixedLeverage(0.5)))
        ev = Simulator(data, SimulationSettings(instruments=p.symbols)).evaluation(chain.slots)
        # - the UTC days read first, then the clock's, then both in one value: none takes the other's bars
        utc, clock, both = ev.value(on_utc), ev.value(on_clock), ev.value(side)
        for c, s in enumerate(p.symbols):
            f = p.frames()[s]
            daily = f.resample("1D").agg({"close": "last"})
            daily["closes"] = daily.index + pd.Timedelta(days=1)
            want_utc, want_clock = as_of_closed(daily, p), as_of_closed(days_by_pandas(p, s), p)
            np.testing.assert_array_equal(utc[c], want_utc)
            np.testing.assert_array_equal(clock[c], want_clock)
            ok = ~np.isnan(want_utc) & ~np.isnan(want_clock)
            np.testing.assert_array_equal(both[c][ok], np.where(want_clock > want_utc, 1.0, -1.0)[ok])
            assert not np.array_equal(utc[c][ok], clock[c][ok])
        assert len(p.jet(chain)) > 0

    def test_no_clock_gives_the_utc_days(self) -> None:
        p = panel("2025-03-05", 7)
        data = p.market_data()
        days = data.coarse("1d")
        assert days.opens is None and days.closes is None and days.tz is None
        assert data.coarse("1d", tz=None) is days
        for c, s in enumerate(p.symbols):
            want = p.frames()[s].resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            np.testing.assert_array_equal(days.grid, want.index.values.astype(np.int64))
            for name in ("open", "high", "low", "close"):
                np.testing.assert_array_equal(getattr(days, name)[c], want[name].to_numpy())


class TestDaysOnAClockRefuse:
    def test_daily_data(self) -> None:
        p = Panel(bar="1d", hours=24 * 10, run_from="2024-03-01")
        with pytest.raises(ValueError, match="daily already"):
            U.ohlc("1d", tz=CLOCK).close(p.market_data())

    def test_bars_crossing_the_clocks_midnight(self) -> None:
        # - 4-hour bars from 00:00 UTC: the clock's midnight, 23:00 or 22:00 UTC, falls inside one
        p = Panel(bar="4h", hours=24 * 10, run_from="2024-03-01")
        with pytest.raises(ValueError, match="cross"):
            U.ohlc("1d", tz=CLOCK).close(p.market_data())

    def test_other_timeframes_on_a_clock(self) -> None:
        with pytest.raises(NotImplementedError, match="'1d'"):
            U.ohlc("4h", tz=CLOCK)
        with pytest.raises(NotImplementedError, match="'1d'"):
            U["BTCUSDT"].ohlc("4h", tz=CLOCK)

    def test_a_clock_without_a_timeframe(self) -> None:
        with pytest.raises(ValueError, match="tz="):
            U.ohlc(tz=CLOCK)

    def test_a_clock_not_known(self) -> None:
        with pytest.raises(ValueError, match="time zone"):
            U.ohlc("1d", tz="New York")

    def test_a_symbol_not_in_the_data(self) -> None:
        # - days on a clock are cut from the data's own row of the symbol, never from a series loaded on UTC days
        with pytest.raises(KeyError, match="cut from the data's row"):
            panel("2025-03-05", 3).market_data().one_series("SOLUSDT", "1d", tz=CLOCK)
