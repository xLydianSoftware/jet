"""
The range a kept table is recorded to cover ends at the last bar (plus one bar) that any symbol of the read returned,
never past the requested stop. A store that ends early is read again from there once it is filled, and a symbol that
stops trading keeps the range of the others, so the symbols of a load are still read together.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.data.storages.handy import HandyStorage
from test_loading import FundamentalStorage, RecordingStorage

from jet import Bars, Loader, load
from jet.loading import Kept

MINUTE = pd.Timedelta(minutes=1)


class TestCoverage:
    panel = Panel(symbols=("AAVEUSDT", "BTCUSDT"), prices=(100.0, 30_000.0), hours=6)
    start, stop = "2024-03-01 01:00", "2024-03-01 05:00"

    def storage(self, ends: dict[str, str]) -> HandyStorage:
        """
        The panel's 1-minute bars, each symbol's up to (excluded) its time in `ends`.
        """
        return HandyStorage({s: f[f.index < pd.Timestamp(ends[s])] for s, f in self.panel.frames().items()}, exchange="BINANCE.UM:SWAP")  # fmt: skip

    def load(self, folder: Path, storage, stop: str | None = None, **more):
        return load(storage=storage, start=self.start, stop=stop or self.stop, symbols=self.panel.symbols, exchange="BINANCE.UM", folder=str(folder), **more)  # fmt: skip

    @staticmethod
    def covered(folder: Path, symbol: str, kind: str = "ohlc(1min)") -> tuple[pd.Timestamp, pd.Timestamp]:
        return Kept(folder / "BINANCE.UM.SWAP" / kind / f"{symbol}.parquet").range()

    def test_a_store_that_ends_early_is_read_again_once_filled(self, tmp_path) -> None:
        self.load(tmp_path, self.storage({"AAVEUSDT": "2024-03-01 03:00", "BTCUSDT": "2024-03-01 03:00"}))
        assert self.covered(tmp_path, "BTCUSDT") == (pd.Timestamp(self.start), pd.Timestamp("2024-03-01 03:00"))
        full = self.storage({"AAVEUSDT": "2024-03-01 06:00", "BTCUSDT": "2024-03-01 06:00"})
        asked = RecordingStorage(full)
        later = self.load(tmp_path, asked)
        assert {(a, b) for _, a, b in asked.reads} == {("2024-03-01 03:00:00", "2024-03-01 05:00:00")}
        fresh = load(storage=full, start=self.start, stop=self.stop, symbols=self.panel.symbols, exchange="BINANCE.UM", folder=None)  # fmt: skip
        np.testing.assert_array_equal(later.close, fresh.close)
        assert self.covered(tmp_path, "BTCUSDT")[1] == pd.Timestamp(self.stop)

    def test_a_symbol_that_stops_keeps_the_others_range(self, tmp_path) -> None:
        # - AAVEUSDT stops at 02:00, BTCUSDT runs to 03:59: both covered to 04:00, so the next load reads them together
        self.load(tmp_path, self.storage({"AAVEUSDT": "2024-03-01 02:00", "BTCUSDT": "2024-03-01 04:00"}))
        for s in self.panel.symbols:
            assert self.covered(tmp_path, s)[1] == pd.Timestamp("2024-03-01 04:00")
        asked = RecordingStorage(self.storage({"AAVEUSDT": "2024-03-01 02:00", "BTCUSDT": "2024-03-01 06:00"}))
        self.load(tmp_path, asked)
        assert asked.reads == [(("AAVEUSDT", "BTCUSDT"), "2024-03-01 04:00:00", "2024-03-01 05:00:00")]

    def test_over_several_batches_the_first_batch_gets_the_others_range(self, tmp_path) -> None:
        # - one symbol a batch: AAVEUSDT, read first, returns nothing new; its range comes from BTCUSDT's rows
        self.load(tmp_path, self.storage({"AAVEUSDT": "2024-03-01 02:00", "BTCUSDT": "2024-03-01 03:00"}), stop="2024-03-01 02:30")  # fmt: skip
        assert self.covered(tmp_path, "AAVEUSDT")[1] == pd.Timestamp("2024-03-01 02:30")
        self.load(tmp_path, self.storage({"AAVEUSDT": "2024-03-01 02:00", "BTCUSDT": "2024-03-01 04:00"}), batch=1)
        for s in self.panel.symbols:
            assert self.covered(tmp_path, s)[1] == pd.Timestamp("2024-03-01 04:00")

    def test_no_rows_in_the_newest_span_keeps_the_range(self, tmp_path) -> None:
        store = self.storage({"AAVEUSDT": "2024-03-01 03:00", "BTCUSDT": "2024-03-01 03:00"})
        self.load(tmp_path, store, stop="2024-03-01 03:00")
        self.load(tmp_path, store)
        for s in self.panel.symbols:
            assert self.covered(tmp_path, s) == (pd.Timestamp(self.start), pd.Timestamp("2024-03-01 03:00"))

    def test_no_rows_at_all_covers_nothing(self, tmp_path) -> None:
        # - a first read the store has nothing for records an empty range: the next load asks for all of it again
        self.load(tmp_path, self.storage({"AAVEUSDT": "2024-03-01 00:30", "BTCUSDT": "2024-03-01 00:30"}))
        for s in self.panel.symbols:
            assert self.covered(tmp_path, s) == (pd.Timestamp(self.start), pd.Timestamp(self.start))

    def test_funding_payments_covered_to_the_last_payment(self, tmp_path) -> None:
        store = self.storage({"AAVEUSDT": "2024-03-01 06:00", "BTCUSDT": "2024-03-01 06:00"})
        paid = pd.DataFrame({"funding_rate": [0.0001, 0.0002], "funding_interval_hours": [8.0, 8.0]}, index=pd.DatetimeIndex(["2024-03-01 00:00:00.02", "2024-03-01 02:00:00.02"], name="timestamp"))  # fmt: skip
        store._get_or_create_reader("BINANCE.UM", "SWAP").add("BTCUSDT", "funding_payment", paid)
        self.load(tmp_path, store, funding=True)
        # - a record has no length: covered just past the last one, so a payment stamped later is read next time
        last = pd.Timestamp("2024-03-01 02:00:00.02") + pd.Timedelta(1, "ns")
        assert self.covered(tmp_path, "BTCUSDT", "funding_payment") == (pd.Timestamp(self.start), last)
        assert self.covered(tmp_path, "AAVEUSDT", "funding_payment") == (pd.Timestamp(self.start), last)

    def test_a_series_covered_to_its_last_bar(self, tmp_path) -> None:
        days = pd.date_range("2024-02-20", "2024-03-01", freq="1D", name="timestamp")
        daily = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": np.arange(len(days)) + 1.0}, index=days)
        f = self.panel.frames()
        store = HandyStorage({"AAVEUSDT": f["AAVEUSDT"], "BTCUSDT": [f["BTCUSDT"], daily]}, exchange="BINANCE.UM:SWAP")
        self.load(tmp_path, store, stop="2024-03-05", series=(Bars("1d", symbol="BTCUSDT"),), series_history="5d")
        assert self.covered(tmp_path, "BTCUSDT", "ohlc(1d)") == (pd.Timestamp("2024-02-25"), pd.Timestamp("2024-03-02"))  # fmt: skip


class TestCoverageOfOneTable:
    def test_market_caps_covered_to_the_last_record(self, tmp_path) -> None:
        # - the store's records end on 2024-01-10, the load asks to 2024-01-20
        loader = Loader(storage=None, aux=FundamentalStorage(), start="2024-01-01", stop="2024-01-20", folder=str(tmp_path))  # fmt: skip
        loader._coins(pd.Timestamp("2024-01-01"))
        kept = Kept(tmp_path / "COINGECKO.FUNDAMENTAL" / "market_cap+total_volume" / "coins.parquet")
        assert kept.range() == (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10") + pd.Timedelta(1, "ns"))

    @pytest.mark.parametrize("stop, covered", [("2024-03-04", "2024-03-02"), ("2024-03-02", "2024-03-02")])
    def test_a_closed_market_covered_to_its_last_session(self, tmp_path, stop: str, covered: str) -> None:
        # - daily bars to Friday 2024-03-01: a load to Monday is covered to Saturday, a load to Saturday to Saturday
        days = pd.bdate_range("2024-02-19", "2024-03-01", name="timestamp")
        daily = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": np.arange(len(days)) + 1.0}, index=days)
        store = HandyStorage({"BTCUSDT": daily}, exchange="BINANCE.UM:SWAP")
        load(storage=store, start="2024-02-19", stop=stop, timeframe="1d", symbols=("BTCUSDT",), exchange="BINANCE.UM", folder=str(tmp_path))  # fmt: skip
        assert Kept(tmp_path / "BINANCE.UM.SWAP" / "ohlc(1d)" / "BTCUSDT.parquet").range() == (pd.Timestamp("2024-02-19"), pd.Timestamp(covered))  # fmt: skip
