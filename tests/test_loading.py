"""
load(...) reads what it is told.

load(...) reads the bars of the timeframe for the symbols, their volumes when asked, and other bars with the history
asked. Tables kept in a folder are read back instead of the storage.
"""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.data.storages.handy import HandyStorage

from jet import Bars, exchanges, load


class RefusingStorage:
    """
    A storage that fails on every read.

    A load that only reads kept tables never touches the storage.
    """

    def __getitem__(self, key):
        raise AssertionError(f"storage read for {key}")


class RecordingStorage:
    """
    A storage that passes reads on and records the symbols, start and stop of each.
    """

    inner: Any  # - storage the reads are forwarded to
    reads: list[tuple]  # - symbols, start and stop of each read, in order

    def __init__(self, inner) -> None:
        self.inner = inner
        self.reads: list[tuple] = []

    def __getitem__(self, key):
        storage = self

        class Reader:
            def read(self, ids, dtype, start, stop, **kw):
                storage.reads.append((tuple(ids), start, stop))
                return storage.inner[key].read(ids, dtype, start, stop, **kw)

        return Reader()


class TestLoad:
    panel = Panel(hours=6)  # - 1-minute bars held by the storage
    # - period to load (stop is exclusive)
    start, stop = "2024-03-01 01:00", "2024-03-01 05:00"

    def frames(self) -> dict[str, pd.DataFrame]:
        rng = np.random.default_rng(1)
        out = {}
        for sym, f in self.panel.frames().items():
            f = f.copy()
            f["volume"] = rng.uniform(1, 10, len(f))
            f["taker_buy_volume"] = f["volume"] * rng.uniform(0, 1, len(f))
            out[sym] = f
        return out

    def daily(self) -> pd.DataFrame:
        days = pd.date_range("2024-02-20", "2024-03-02", freq="1D", name="timestamp")
        return pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": np.arange(len(days)) + 1.0, "volume": 1.0}, index=days)  # fmt: skip

    def storage(self) -> HandyStorage:
        f = self.frames()
        return HandyStorage({"BTCUSDT": [f["BTCUSDT"], self.daily()], "ETHUSDT": f["ETHUSDT"]}, exchange="BINANCE.UM:SWAP")  # fmt: skip

    def settings(self, **more) -> dict:
        # - folder=None: a test keeps nothing unless it says where
        base = dict(storage=self.storage(), start=self.start, stop=self.stop, symbols=("BTCUSDT", "ETHUSDT"), exchange="BINANCE.UM", folder=None)  # fmt: skip
        return base | more

    def test_bars_and_volumes_on_the_timeframes_grid(self) -> None:
        data = load(timeframe="1m", volumes=True, **self.settings())
        f = self.frames()
        grid = pd.date_range(self.start, self.stop, freq="1min", inclusive="left")
        assert data.grid.tolist() == grid.values.astype(np.int64).tolist()
        for j, s in enumerate(data.symbols):
            assert np.array_equal(data.close[j], f[s]["close"].reindex(grid).to_numpy())
            assert np.array_equal(data.bought_volume[j], f[s]["taker_buy_volume"].reindex(grid).to_numpy())

    def test_a_symbol_with_no_rows_in_the_period(self) -> None:
        # - SOLUSDT is in Qubx's lookup but has no bars in the storage: its row is NaN, the load goes on
        data = load(**self.settings(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")))
        assert data.symbols == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
        assert np.isnan(data.close[2]).all() and not np.isnan(data.close[0]).all()

    def test_series_from_the_history_asked(self) -> None:
        data = load(series=(Bars("1d", symbol="BTCUSDT"),), series_history="4d", **self.settings())
        assert data.series[("BTCUSDT", "1d")].index[0] == pd.Timestamp("2024-02-26")

    def test_kept_tables_read_back(self, tmp_path) -> None:
        first = load(volumes=True, **self.settings(folder=str(tmp_path)))
        again = load(volumes=True, **self.settings(folder=str(tmp_path), storage=RefusingStorage()))
        assert np.array_equal(first.open, again.open, equal_nan=True)
        assert np.array_equal(first.volume, again.volume, equal_nan=True)

    def test_inside_a_kept_range_nothing_is_read(self, tmp_path) -> None:
        load(volumes=True, **self.settings(folder=str(tmp_path)))
        inside = load(volumes=True, **self.settings(folder=str(tmp_path), storage=RefusingStorage(), start="2024-03-01 02:00", stop="2024-03-01 03:00"))  # fmt: skip
        fresh = load(volumes=True, **self.settings(start="2024-03-01 02:00", stop="2024-03-01 03:00"))
        assert np.array_equal(inside.close, fresh.close, equal_nan=True)
        assert np.array_equal(inside.volume, fresh.volume, equal_nan=True)

    def test_past_a_kept_range_only_the_rest_is_read(self, tmp_path) -> None:
        load(**self.settings(folder=str(tmp_path), stop="2024-03-01 03:00"))
        asked = RecordingStorage(self.storage())
        wider = load(**self.settings(folder=str(tmp_path), storage=asked))
        assert {(a, b) for _, a, b in asked.reads} == {("2024-03-01 03:00:00", "2024-03-01 05:00:00")}
        fresh = load(**self.settings())
        assert np.array_equal(wider.close, fresh.close, equal_nan=True)

    def test_a_data_type_read_from_its_own_storage(self) -> None:
        data = load(**self.settings(storage=RefusingStorage(), storages={"ohlc(1m)": self.storage()}))
        fresh = load(**self.settings())
        np.testing.assert_array_equal(data.close, fresh.close)

    def test_its_kept_tables_are_not_the_default_storages(self, tmp_path) -> None:
        load(**self.settings(folder=str(tmp_path), storage=RefusingStorage(), storages={"ohlc(1m)": self.storage()}))
        with pytest.raises(AssertionError, match="storage read"):
            load(**self.settings(folder=str(tmp_path), storage=RefusingStorage()))

    def test_no_universe_and_no_symbols(self) -> None:
        with pytest.raises(ValueError, match="no symbols to load"):
            load(**self.settings(symbols=()))


class TestRowsTheLookupLacks:
    """
    Rows of a set with no instruments in Qubx's lookup (stocks), picked by symbol: read from the exchange the store
    names, with the set's sizes and calendar.
    """

    def storage(self) -> HandyStorage:
        days = pd.date_range("2024-03-01", "2024-03-15", freq="1D", name="timestamp")
        days = days[days.dayofweek < 5]
        f = pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": np.arange(len(days)) + 10.0, "volume": 1.0}, index=days)  # fmt: skip
        return HandyStorage({"AAPL": f, "MSFT": 2 * f}, exchange="YAHOO:STOCK")

    def load(self, U):
        return load(universe=U[["AAPL", "MSFT"]], timeframe="1d", storage=self.storage(), exchange="YAHOO", start="2024-03-01", stop="2024-03-16", folder=None)  # fmt: skip

    def test_picked_rows_read_from_the_stores_exchange_with_the_sets_sizes_and_calendar(self) -> None:
        data = self.load(exchanges.stocks("NASDAQ", calendar="XNAS", tick_size=0.01, lot_size=1, min_size=1, min_notional=5))  # fmt: skip
        assert data.symbols == ["AAPL", "MSFT"]
        msft = data.close[1]
        np.testing.assert_array_equal(msft[~np.isnan(msft)], 2 * (np.arange(11) + 10.0))
        i = data.instruments()[1]
        assert (i.exchange, i.market_type.name, i.symbol) == ("NASDAQ", "STOCK", "MSFT")
        assert (i.tick_size, i.lot_size, i.min_size, i.min_notional, i.calendar) == (0.01, 1.0, 1.0, 5.0, "XNAS")
        assert data.calendar_of_rows() == "XNAS"

    def test_an_expression_on_session_rows_reads_the_sessions(self) -> None:
        # - the data holds 15 calendar days; a run works on XNAS's 11 sessions among them, and expr(data) shows each
        # - session's value on its own day, as data.close does
        S = exchanges.stocks("NASDAQ", calendar="XNAS", tick_size=0.01, lot_size=1, min_size=1, min_notional=5)
        data = self.load(S)
        got = S[["AAPL", "MSFT"]].close(data)
        np.testing.assert_array_equal(got.to_numpy().T, data.close)
        assert got["MSFT"].notna().sum() == 11 and got["MSFT"].isna().sum() == 4

    def test_from_a_set_with_no_sizes_they_raise(self) -> None:
        with pytest.raises(ValueError, match="no instrument in Qubx's lookup for .*tick_size="):
            self.load(exchanges.stocks("NASDAQ", calendar="XNAS"))

    def cfd(self, U):
        bars = pd.date_range("2024-03-01", periods=48, freq="30min", name="timestamp")
        f = pd.DataFrame({"open": 2000.0, "high": 2001.0, "low": 1999.0, "close": 2000.0 + np.arange(48), "volume": 1.0}, index=bars)  # fmt: skip
        storage = HandyStorage({"XAUUSD": f}, exchange="DUKASCOPY:CFD")
        return load(universe=U["XAUUSD"], timeframe="30min", storage=storage, start="2024-03-01", stop="2024-03-02", folder=None)  # fmt: skip

    def test_cfd_rows_take_the_sets_sizes(self) -> None:
        data = self.cfd(exchanges.cfd("DUKASCOPY", tick_size=0.001, lot_size=0.01, min_size=0.01, min_notional=1))
        np.testing.assert_array_equal(data.close[0], 2000.0 + np.arange(48))
        i = data.instruments()[0]
        assert (i.exchange, i.market_type.name, i.symbol) == ("DUKASCOPY", "CFD", "XAUUSD")
        assert (i.tick_size, i.lot_size, i.min_size, i.min_notional) == (0.001, 0.01, 0.01, 1.0)

    def test_cfd_rows_take_the_sets_calendar_as_stocks(self) -> None:
        data = self.cfd(exchanges.cfd("DUKASCOPY", calendar="XNYS", tick_size=0.001, lot_size=0.01, min_size=0.01, min_notional=1))  # fmt: skip
        assert data.instruments()[0].calendar == "XNYS" and data.calendar_of_rows() == "XNYS"

    def test_an_expression_on_cfd_rows_reads_them(self) -> None:
        U = exchanges.cfd("DUKASCOPY", tick_size=0.001, lot_size=0.01, min_size=0.01, min_notional=1)
        data = self.cfd(U)
        np.testing.assert_array_equal(U["XAUUSD"].close(data).to_numpy()[:, 0], data.close[0])

    def test_cfd_rows_without_sizes_raise_naming_cfd(self) -> None:
        with pytest.raises(ValueError, match=r"exchanges\.cfd\(exchange, calendar=, tick_size="):
            self.cfd(exchanges.cfd("DUKASCOPY"))
        with pytest.raises(ValueError, match="give all four sizes"):
            exchanges.cfd("DUKASCOPY", tick_size=0.001)


class FundamentalStorage:
    """
    A store of market caps, as Qubx's fundamental tables come.

    There is a row per metric at each time and asset.
    """

    class Reader:
        def read(self, ids, dtype, start, stop):
            times = pd.date_range("2024-01-01", "2024-01-10", freq="1D")
            rows = [(t, a, m, v) for t in times for a, v in (("BTC", 100.0), ("ETH", 50.0)) for m in ("total_volume", "market_cap")]  # fmt: skip
            frame = pd.DataFrame(rows, columns=["timestamp", "asset", "metric", "value"]).set_index(["timestamp", "asset"])  # fmt: skip
            inside = (frame.index.get_level_values(0) >= pd.Timestamp(start)) & (frame.index.get_level_values(0) < pd.Timestamp(stop))  # fmt: skip
            part = frame[inside]
            return type("Raw", (), {"to_pd": lambda self, symbol_in_index: part})()

    def __getitem__(self, key):
        return self.Reader()


class TestCaps:
    def test_every_market_cap_row_kept(self) -> None:
        from jet import Loader

        caps = Loader(storage=None, aux=FundamentalStorage(), start="2024-01-01", stop="2024-01-11", folder=None)._caps(pd.Timestamp("2024-01-01"))  # fmt: skip
        assert len(caps) == 20 and set(caps["metric"]) == {"market_cap"}

    def test_total_volumes_kept_beside_the_caps(self) -> None:
        from jet import Loader

        coins = Loader(storage=None, aux=FundamentalStorage(), start="2024-01-01", stop="2024-01-11", folder=None)._coins(pd.Timestamp("2024-01-03"))  # fmt: skip
        assert set(coins) == {"caps", "total_volume"}
        assert len(coins["caps"]) == 16 and set(coins["caps"]["metric"]) == {"market_cap"}
        assert len(coins["total_volume"]) == 16 and set(coins["total_volume"]["metric"]) == {"total_volume"}


class TableStorage:
    """
    A store with daily bars and a daily funding table, whose rate column is named funding_rate.
    """

    days = pd.date_range("2024-03-01", "2024-03-06", freq="1D", name="timestamp")

    class Reader:
        def __init__(self, store: "TableStorage") -> None:
            self.store = store

        def get_data_types(self, data_id):
            return ["ohlc(1m)", "funding(1m)"]

        def read(self, ids, dtype, start, stop, **kw):
            d = self.store.days
            match dtype.partition("(")[0]:
                case "funding":
                    frame = pd.DataFrame({"funding_rate": np.arange(len(d)) * 1e-4, "funding_interval_hours": 8.0, "close": 2.0}, index=d)  # fmt: skip
                case _:
                    frame = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=d)
            frame = frame[(frame.index >= pd.Timestamp(start)) & (frame.index < pd.Timestamp(stop))]
            frame = pd.concat({s: frame for s in ids}, names=["symbol"]).swaplevel(0, 1)
            return type("Raw", (), {"to_pd": lambda self, symbol_in_index: frame if symbol_in_index else frame.droplevel(1)})()  # fmt: skip

    def __getitem__(self, key):
        return self.Reader(self)


class TestTableFields:
    def load(self, *fields: str):
        return load(storage=TableStorage(), start="2024-03-01", stop="2024-03-06", timeframe="1d", symbols=("BTCUSDT",), exchange="BINANCE.UM", fields=fields, folder=None)  # fmt: skip

    def test_a_field_is_read_from_the_store_table_holding_a_column_of_its_name(self) -> None:
        data = self.load("funding_rate")
        np.testing.assert_allclose(data.tables["funding_rate"][0], np.arange(5) * 1e-4)
        np.testing.assert_allclose(data.column("funding_rate")[0], np.arange(5) * 1e-4)

    def test_a_column_of_two_tables_raises_unless_its_table_is_named(self) -> None:
        with pytest.raises(ValueError, match="'close' is in several tables \\(ohlc, funding\\): name one, e.g. 'ohlc.close'"):
            self.load("close")
        np.testing.assert_allclose(self.load("funding.close").tables["close"][0], np.full(5, 2.0))

    def test_a_name_no_table_holds_raises_naming_the_tables_and_their_columns(self) -> None:
        with pytest.raises(ValueError, match="'basis' is in no table.*funding: funding_rate, funding_interval_hours, close"):
            self.load("basis")


class TestCapsNeeded:
    """
    A universe reading the coins' market caps or total volumes needs load(..., caps=True): load says so before reading.
    """

    U = exchanges.perps("BINANCE.UM")

    @pytest.mark.parametrize(
        "universe, fields",
        [
            ((U.capitalization >= U.capitalization.quantile(0.5, across="coins")).at("SUN @ 00:00"), ["capitalization"]),
            (U[U.total_volume.mean("3d") > 1e6].at("1d"), ["total_volume"]),
        ],
    )
    def test_refused_without_caps(self, universe, fields) -> None:
        with pytest.raises(ValueError, match="caps=True") as e:
            load(universe=universe, storage=RefusingStorage(), timeframe="1d", start="2024-01-01", stop="2024-02-01")
        assert all(f".{f}" in str(e.value) for f in fields)

    def test_with_caps_the_check_passes(self) -> None:
        from jet.loading import Loader

        universe = (self.U.capitalization > 0).at("1d")
        Loader(universe=universe, storage=RefusingStorage(), caps=True, timeframe="1d", start="2024-01-01", stop="2024-02-01")


class TestSpecsAt:
    """
    load(..., specs_at=): each row's tick, lot, minimum size and minimum notional as the instrument service's version
    valid at a time. The service's listings are made up here: BTCUSDT changed its specs on 2026-12-16, ETHUSDT has one
    version.
    """

    case = TestLoad()

    def listings(self) -> dict[str, dict]:
        from qubx.core.lookups import lookup

        btc, eth = lookup.find_symbol("BINANCE.UM", "BTCUSDT"), lookup.find_symbol("BINANCE.UM", "ETHUSDT")
        old = {"tick_size": 0.5, "lot_size": 0.01, "min_size": 0.01, "min_notional": 50.0}
        now = {"tick_size": 0.1, "lot_size": 0.001, "min_size": 0.001, "min_notional": 100.0}
        return {
            btc.listing_id: {"id": btc.listing_id, "versions": [
                {"valid_from": "2026-07-09T08:00:00Z", "valid_to": "2026-12-16T08:30:00Z", **old},
                {"valid_from": "2026-12-16T08:30:00Z", "valid_to": None, **now},
            ]},
            eth.listing_id: {"id": eth.listing_id, "versions": [
                {"valid_from": "2026-07-09T08:00:00Z", "valid_to": None, "tick_size": 0.01, "lot_size": 0.001, "min_size": 0.001, "min_notional": 20.0},  # fmt: skip
            ]},
        }  # fmt: skip

    def sizes(self, data, symbol: str) -> list[float]:
        j = data.symbols.index(symbol)
        i = data.instruments()[j]
        arrays = [float(data.tick_size[j]), float(data.lot_size[j]), float(data.min_size[j]), float(data.min_notional[j])]
        assert arrays == [i.tick_size, i.lot_size, i.min_size, i.min_notional]   # - the Instruments carry the same
        return arrays

    def test_the_version_valid_at_the_time(self, monkeypatch) -> None:
        from jet.specs import Specs

        monkeypatch.setattr(Specs, "listings", staticmethod(lambda exchanges: self.listings()))
        before = load(specs_at="2026-12-10 18:52", **self.case.settings())
        after = load(specs_at="2026-12-17", **self.case.settings())
        assert self.sizes(before, "BTCUSDT") == [0.5, 0.01, 0.01, 50.0]
        assert self.sizes(after, "BTCUSDT") == [0.1, 0.001, 0.001, 100.0]
        assert self.sizes(before, "ETHUSDT") == self.sizes(after, "ETHUSDT") == [0.01, 0.001, 0.001, 20.0]

    def test_before_the_first_version_the_earliest_with_a_warning(self, monkeypatch) -> None:
        from jet.specs import Specs

        monkeypatch.setattr(Specs, "listings", staticmethod(lambda exchanges: self.listings()))
        with pytest.warns(UserWarning, match="2 rows have no version that early"):
            data = load(specs_at="2025-01-01", **self.case.settings())
        assert self.sizes(data, "BTCUSDT") == [0.5, 0.01, 0.01, 50.0]

    def test_without_it_the_lookups_current_specs_and_no_service_read(self, monkeypatch) -> None:
        from qubx.core.lookups import lookup

        from jet.specs import Specs

        def refuse(exchanges):
            raise AssertionError("the service's listings read without specs_at")

        monkeypatch.setattr(Specs, "listings", staticmethod(refuse))
        data = load(**self.case.settings())
        btc = lookup.find_symbol("BINANCE.UM", "BTCUSDT")
        assert self.sizes(data, "BTCUSDT") == [btc.tick_size, btc.lot_size, btc.min_size, btc.min_notional]
