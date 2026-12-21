"""
A run's trades: run.trades() a table, run.trades.pnl (.ret, .side, .bars) the values on each trade's opening bar and
symbol, known at its exit, for labels of a model (jet.fitting.Fit).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from jet.expressions import Expr


class Trades:
    """
    The trades of a run. A trade is a symbol's position from the fill that opens it to the fill that brings it back to
    0, its adds inside it; a fill that crosses 0 closes one trade and opens the next, its quantity and fee split
    between them in proportion.
    """

    def __init__(self, result: Any) -> None:
        self.result = result
        self._table: pd.DataFrame | None = None

    def __call__(self) -> pd.DataFrame:
        """
        One row per trade, in order of opening: symbol, side (1 long, -1 short), opened and closed (times of the fills
        that open and close it; NaT while open at the run's end), pnl (cash in and out of its fills, less their fees,
        plus the funding received while it is open: payments after the opening fill up to the closing one), ret (pnl
        over the dollars paid to open and add: the sum of |qty| x price of those fills), bars (from the opening fill's
        bar to the closing fill's). pnl, ret and bars are NaN for a trade open at the end.
        """
        if self._table is None:
            self._table = self.table()
        return self._table

    def table(self) -> pd.DataFrame:
        fills, funding, grid = self.result.fills, self.result.funding, self.result.data.grid
        rows = []
        for symbol, f in fills.groupby("symbol", sort=False):
            times = f["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
            paid = funding[funding["symbol"] == symbol]
            paid_at, amounts = paid["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64), paid["amount"].to_numpy()
            pos, trade = 0.0, None
            for t, q, p, fee in zip(times, f["qty"].to_numpy(), f["price"].to_numpy(), f["fee"].to_numpy()):
                size = abs(q)
                # - quantities summed over fills carry rounding: a rest under 1e-9 of the fill is none
                while abs(q) > 1e-9 * size:
                    if trade is None:
                        trade = {"symbol": symbol, "side": 1 if q > 0 else -1, "opened": t, "cash": 0.0, "cost": 0.0, "big": 0.0}  # fmt: skip
                    crosses = pos != 0.0 and np.sign(q) != np.sign(pos) and abs(q) > abs(pos) * (1.0 + 1e-9)
                    part = -pos if crosses else q
                    share = part / q
                    trade["cash"] += -part * p - fee * share
                    if pos == 0.0 or np.sign(part) == np.sign(pos):
                        trade["cost"] += abs(part) * p
                    pos += part
                    trade["big"] = max(trade["big"], abs(pos))
                    fee *= 1.0 - share
                    q -= part
                    if abs(pos) <= 1e-9 * trade["big"]:
                        rows.append(Trades.closed(trade, t, paid_at, amounts, grid))
                        pos, trade = 0.0, None
            if trade is not None:
                rows.append({"symbol": symbol, "side": trade["side"], "opened": pd.Timestamp(trade["opened"]), "closed": pd.NaT, "pnl": np.nan, "ret": np.nan, "bars": np.nan})  # fmt: skip
        table = pd.DataFrame(rows, columns=["symbol", "side", "opened", "closed", "pnl", "ret", "bars"])
        table["opened"] = pd.to_datetime(table["opened"])
        table["closed"] = pd.to_datetime(table["closed"])
        return table.sort_values(["opened", "symbol"], kind="stable").reset_index(drop=True)

    @staticmethod
    def closed(trade: dict, t: int, paid_at: np.ndarray, amounts: np.ndarray, grid: np.ndarray) -> dict:
        """
        A trade's row once its closing fill at `t`: funding paid after its opening fill up to `t` added to its pnl.
        """
        during = (paid_at > trade["opened"]) & (paid_at <= t)
        pnl = trade["cash"] + float(amounts[during].sum())
        bar = np.searchsorted(grid, [trade["opened"], t], side="right") - 1
        return {"symbol": trade["symbol"], "side": trade["side"], "opened": pd.Timestamp(trade["opened"]), "closed": pd.Timestamp(t), "pnl": pnl, "ret": pnl / trade["cost"], "bars": int(bar[1] - bar[0])}  # fmt: skip

    @property
    def pnl(self) -> "TradeField":
        return TradeField(self, "pnl")

    @property
    def ret(self) -> "TradeField":
        return TradeField(self, "ret")

    @property
    def side(self) -> "TradeField":
        return TradeField(self, "side")

    @property
    def bars(self) -> "TradeField":
        return TradeField(self, "bars")

    def __repr__(self) -> str:
        return f"trades({len(self())} trades)"


@dataclass(eq=False)
class TradeField(Expr):
    """
    A field of a run's closed trades on each trade's opening bar and symbol (the data's bar holding the opening fill),
    NaN elsewhere; known at the trade's closing bar (`known`), so a model fitted before it closes does not train on it.
    Two trades opening on one bar and symbol: the first is kept.
    """

    trades: Trades  # - the run's trades
    name: str  # - pnl, ret, side or bars

    def cells(self, data: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        (rows, opening bars, closing bars, values) of the closed trades whose symbol is in `data`, first kept per cell.
        """
        table = self.trades()
        table = table[table["closed"].notna()]
        index = {s: k for k, s in enumerate(data.symbols)}
        table = table[table["symbol"].isin(index)]
        grid = np.asarray(data.grid)
        rows = table["symbol"].map(index).to_numpy(dtype=np.int64)
        opened = np.searchsorted(grid, table["opened"].to_numpy(dtype="datetime64[ns]").astype(np.int64), side="right") - 1  # fmt: skip
        closed = np.searchsorted(grid, table["closed"].to_numpy(dtype="datetime64[ns]").astype(np.int64), side="right") - 1  # fmt: skip
        ok = opened >= 0
        rows, opened, closed, values = rows[ok], opened[ok], closed[ok], table[self.name].to_numpy(dtype=np.float64)[ok]
        _, first = np.unique(rows * len(grid) + opened, return_index=True)
        return rows[first], opened[first], closed[first], values[first]

    def evaluate(self, data: Any) -> np.ndarray:
        out = np.full((data.n_symbols, data.bars), np.nan)
        rows, opened, _, values = self.cells(data)
        out[rows, opened] = values
        return out

    def known(self, data: Any) -> np.ndarray:
        """
        (symbols, bars): the bar at which each cell's value is known, its trade's closing bar; inf without a trade.
        """
        out = np.full((data.n_symbols, data.bars), np.inf)
        rows, opened, closed, _ = self.cells(data)
        out[rows, opened] = closed
        return out

    def __repr__(self) -> str:
        return f"{self.trades!r}.{self.name}"
