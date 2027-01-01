# Strategies as chains

A strategy is written as a chain of steps joined by `>>`, read left to right. It is the only way to write one. The
chain gives the slots the engine reads (`jet.slots.Slots`, internal), so the engine and its results are as before.

```python
top20 >> entry_by(market(cross * FixedRisk(0.01))) >> exit_by(stop(...) | after("7d")) >> costs(U.fees(...) + funding())
```

## The chain's shape

1. The shape `top20 >> entry_by(...) >> exit_by(...) >> costs(...)`: `>>` between steps.
2. A tactic holds its own signal and sizing: `market(cross * FixedRisk(0.01))`, `ladder(dip, size=0.004, ...)`,
   `limit(Stagger(...))`. `entry_by(...)` holds one tactic; the limits on its entries are the next step,
   `rules(max_positions=4)`.
3. `|` joins exits inside `exit_by(...)`: whichever triggers first acts. Python's `or` can't be redefined, so `or` and
   `and` between exits raise an error instead of dropping one.
4. Costs are one step, the fees and funding added: `costs(U.fees(...) + funding())`.
5. `at("00:00:01", ...)`: the times of the entry decisions, a step before `entry_by` (Qubx's schedule format since phase 3).

## Sets of instruments and their fields

This is what jet has of the rules agreed for the chain's shape (phase 1).

```python
U = exchanges.perps("BINANCE.UM", quoted="USDT")      # - rows from Qubx's lookup, delisted ones included
U["BTCUSDT"], U[["BTCUSDT", "ETHUSDT"]]                # - by symbol; unknown names in a list: skipped, one warning
U[~U.base.isin(["USDC", "FDUSD"])]                     # - by a condition (Instrument fields or market data)
U[frame]                                               # - dated lists: each holds from its date to the next
B + H                                                  # - the rows of both
universe = U[...].at("@00:00:30")                      # - a set, or a true / false value over one, held at times
universe.close, universe.age, U.base, U.ohlc()         # - fields only off a set; dir(U) lists them
universe >> entry_by(...)                              # - a universe starts a chain
```

1. A field read off a set says which rows `median(across="symbols")` works over: `universe.close.median(...)` over the
   universe's rows at each bar, `U.close.median(...)` over all of U's. A true / false value read off a set holds none
   of the rows the set leaves out: `(V.quote_volume.mean("24h") >= 1e6).at("1h")` with `V = U[~U.base.isin(...)]`
   never holds the bases V drops.
2. Rows of an exchange the lookup has no instruments of (stocks, CFDs) come from the data: the data names its
   `exchange` and `market_type`, and the rows' Instruments are made from its tick, lot and minimum sizes. `load` reads
   them for a pick by symbol (see "Rows Qubx's lookup lacks, read by load" below).
3. `.if_has_position_then(policy)`: "wait_for_change" (the default; a leaving symbol goes once its position is
   closed, whatever closed it, as Qubx's on_alter_position; the reference Qubx runs use it and match;
   tests/test_universe_order.py) and "close" (at the change, the symbol's orders are cancelled and
   its position closed at the market, at the change's own time; checked against Qubx, tests/test_leaving.py).
   "wait_for_close" raises until built. At each universe change, rows delisted within a day of it are left out, as
   Qubx's set_universe does. A change and an open decision of one bar run in time order: a
   change on the hour comes before a decision at the hour's first second, which sees the symbols that just joined,
   at their last close (their warmup history's), and not those that just left. Such a decision reads the bar before's
   market data, and the sets and `.at(...)` values as they stand at its time: `x.sum(across="symbols")` over a
   universe set at 06:00:00 sums over that universe at 06:00:01 (tests/test_universe_order.py).
   Methods across the universe's rows (`x.rank(across="symbols")`, `count`, `median`, ...) work over the universe as
   the run applies it, the rows delisted within a day of a change left out, as a Qubx strategy's ctx.instruments
   (jet.evaluation.Evaluation.hold; tests/test_universe_delisting_rows.py).
   With `market(...)`, any signal to a symbol waiting to leave closes its position and the symbol leaves, as Qubx's
   "wait_for_change" does (tests/test_universe_order.py). The other tactics are not checked for
   it.
4. `.at(schedule)` over market data: at a time inside bar k, the value of the last bar closed by then (bar k at its
   last second, else bar k - 1), held from bar k on; a non-number keeps the value before.
5. Read since 2026-12-10: `quote_volume` (`load(..., quote_volume=True)`), `funding_rate` (the last rate paid, held on every
   bar until the next payment, from the bar the payment falls in) and `capitalization` (per coin, the last record
   stamped before the bar's decision, as Qubx's reader serves records; `load(..., caps=True)`; the row's coin below).
   `funding_payment` (the rate on the bar of each payment, NaN between, Qubx's data type name), so a day's
   payments are `U.funding_payment.sum("1d")` on any bar length and venue cadence. `x.sum("1d")`, `x.mean("90d")` and
   `x.count("24h")`, `x.max / min / std("24h")` along time per row; the same with `across="symbols"` per bar across the
   set's rows (NaN skipped, as pandas; a count of nothing is 0; std with ddof=1). `x.log()`, `x.ceil()`, `x ** y`,
   `x.notna()`, `x.isna()`. `U.time` is the bar's open time in ns; `U.listed_at`, `U.delisted_at`
   read as ns, so `U.time - U.listed_at >= "90d"`. A row's coins (`capitalization`, `total_volume`) are those Qubx's
   lookup lists it for (`find_instruments(base=coin)`): the coin named by its base and the one named by its base
   without the multiplier (`Instrument.asset`: PEPE for 1000PEPEUSDT). With both in the table the row reads the larger
   value, as quantkit's pickers take coins largest first and keep a row at the first coin listing it. PAXGUSDT is
   PAXG, not its underlying XAU (tests/test_fields.py). `open_interest` raises when evaluated: not read yet. The reference cap-ranked universe keeps `top(...)` (its filters are open).


A set's `time` is a field of that set, as `age`, its columns and its Instrument's fields: `S.time - S.listed_at` with
S held from another set's ranks (`(U.quote_volume.mean("3d").rank(...) <= 40).at(...)`) is read off S alone, so it
ranks across S (it raised "reads fields off 2 sets" before: Expr.rows_of counted Column, Ohlc, Age and InstrumentField,
not Time, and walked into S). Check: tests/test_methods.py
`test_time_of_a_set_built_from_another_sets_fields_ranks_across_it`.
## Expression methods

```python
iff(cond, a)                                           # - a where cond holds, NaN (no signal) elsewhere; replaces Where
x == 2, x != 0                                         # - comparisons, as < and > (== builds a comparison)
x.rank(desc=True, across="symbols", method="dense")    # - across the rows of x's set at each bar, as pandas' rank
lo, hi = x.quantile((1/3, 2/3), over="30d", across="symbols", min_period="30d").at("@00:00:00")
x.corr(y, across="symbols"), x.clip(lo, hi), x.ffill(), x.between_time("07:00", "19:45", tz="America/New_York")
U.groupby("base").count(), x.groupby("base").max()     # - across the rows sharing an Instrument field
x.groupby("hour").ewm(alpha=0.8, start=0.0)            # - along time, over the bars of one hour of the day
x.groupby("date").max()                                # - along time, that day's bars up to the bar
U.days_until(events, on="entry", by="symbol") == 0     # - days to the row's next date in a frame
```

1. `quantile`: across="symbols" alone per bar; `over` alone per row over the last `over` of bars (from the first bar,
   with at least `min_count` values); both pooled over every row's values in the window. `min_period`: no value until
   it has passed since the first value, counted in dates when it is whole days (as Buckets' warm-up). A pooled
   quantile under `.at(...)` is computed only at the bars `.at` reads.
2. A pooled quantile held at midnight gives Buckets' thirds: checked bar for bar on made-up data
   (tests/test_methods.py), and the reference model2 run with it gives the same fills. Buckets checks the upper cut
   first when a value is at both: `iff(x >= hi, 1.5, iff(x <= lo, 0.5, 1.0))` repeats it.
3. A NaN condition in `iff` is false.
4. Not built from the canvas, not on phase 2's list: `notna`, `ceil`, `std(window)`, `sum(window)`, `sum(across=)`,
   `ewm` without `groupby`, `between_time`'s shifted clock (`tz="America/New_York+7h"`).

## Times of decisions

```python
schedule("1h -1s")                          # - true on the bar whose decision is at hh:59:59; replaces Every / every=
when((rel_24h <= -0.15) & schedule("1h -1s"), block="24h")
at("8h +1s")                                # - entry decisions in Qubx's schedule format; several specs for odd times
at("@09:30", after="close")                 # - at the last second of the bar the time falls in
at("30 9 * * * 6", after="open")            # - right after the bar's first update, reading the bar's open
```

1. A time falls on the bar whose decision (its last second) is the first at or after it.
2. `at(...)`, after=None: a time before a bar's first update is an open decision (reads the bar before); a time at a
   bar's last second is that bar's decision; a time inside the bar raises, naming after="open" and after="close".
3. after="open": a time before the bar's second update gives a decision after every symbol's first update, before the
   second ones, as Qubx runs a scheduled event at that time. It reads the bar's open as the bar's prices
   (jet.evaluation.OpenView): prices, lag, arithmetic, comparisons, iff, sets, Instrument fields and schedule(...) are
   built; indicators, windows of time and across-symbol methods raise for now. Checked against a Qubx strategy
   reading ohlc[0].close at second 6 (tests/test_after_open.py). Through bars where no symbol has a price, each
   decision waits for the first update after them, which is processed once, right after the decisions: an order sent
   at the first decision after the gap fills at that price, as in Qubx (tests/test_after_open_gap.py; before, a second
   decision in the gap lost that update and the order filled at the price before the gap).
4. A decision just after a bar's open (after=None, before the first update) reads the bar before, except the fields
   from records (`funding_rate`, `funding_payment`, `capitalization`, `total_volume`), which it reads as of its own time
   (jet.evaluation.BeforeOpenView): at 00:00:01 it sees the payment made at 00:00:00, as a Qubx strategy does.
   Checked against Qubx with funding payments every 4 hours (tests/test_funding_open.py).
5. "d" on the row's calendar (sessions): built for daily bars (below). On intraday
   bars "d" is 24 h, and raises on rows with a session calendar.


## Signals and fees

1. In `market(side * sizing)`, a side of 0 is a target of 0 and closes the position, as Qubx's sizers turn an emitted 0
   into target 0; NaN is no signal and does nothing. Checked against Qubx with planned 0 signals (tests/test_market.py).
   A crossing written `iff(up, 1, iff(down, -1))` leaves NaN between crossings; `iff(up, 1, iff(down, -1, 0))` would
   close at every bar without a crossing.
2. Fees are a set method: `U.fees(maker=, taker=)`, raising on a set over more than one exchange, quote or market type;
   no bare `fees(...)`. A top-ranked strategy declares them on its venue's set, `exchanges.perps("BINANCE.UM").fees(...)`.
3. A length in days on intraday rows with a session calendar raises, naming the length and the rows, instead of
   reading "1d" as 24 h. Daily rows: below.


## Entry stops sized by risk, exit stops, decisions on a clock, values taken after the open

1. `stops(...) * FixedRisk(risk, max_leverage=)`: each entry stop is sized from the distance between its level and the
   exit stop's level at its decision, as Qubx's FixedRiskSizer: min(equity x risk / |stop / level - 1|, max_leverage x
   equity) / level, the cap as the sizer's max_allowed_position; no exit stop, no entry. `market(side *
   FixedRisk(..., max_leverage=))` caps the same way (canvas E30; tests/test_market.py, test_leverage_cap_equal_to_qubx).
2. `exit_by(stop(level))` with `stops(...)`, `level` an expression over market data (or by side): a stop order closing
   the position, placed at the entry's fill at the level taken at the entry's decision, unless the quote has already
   reached it; `after` / `when` closing first cancel it. Checked against Qubx (tests/test_stops.py, TestRiskStops: 24
   entries, 21 closed by the stop, 3 by time; without the cap jet's fills differ).
3. `at(..., tz=)`: the entry decisions' times read on a time zone's clock, or one shifted by whole hours
   (`tz="America/New_York+7h"`, canvas E27's clock); a time a daylight-saving jump skips moves to the first time after
   it. Checked against Qubx over the US change of 2024-03-10 (tests/test_at_tz.py).
4. `x.at(schedule, after="open")`: taken after its bar's first update, reading that bar's open (an after-open
   decision's view); a decision before the first update does not see it. Checked against Qubx (tests/test_held_after_open.py;
   without `after="open"` the fills differ).

Not built from those nodes (open questions): `schedule(..., tz=)` and `between_time` on a shifted clock,
`groupby("date")` on a clock, `stop(position.open_price * f)` with `stops(...)`, `U.fees(points=)`, 1-minute bars on a
session calendar (4a's ATR on daily session bars and its "09:30" in the row's calendar).

## A hedge row, holding a quantity, exits over the open price

```python
universe >> at("@23:59:59") >> entry_by(market(iff(short, -1) * FixedLeverage(0.05, hold_qty=True)))
         >> hedge(U["BTCUSDT"], ratio=1.0)
         >> exit_by(when(unlocked) | when(c >= 1.30 * position.open_price))
```

1. `hedge(row, ratio)`: when an entry sets a leg's target, the leg holds -ratio x the target's dollars (at the entry's
   quote) / the row's quote mid on the row, until the leg closes or gets a new target. At each decision the row is
   traded to the sum over the legs in one market order, after the legs' orders, as Qubx's `set_target_position` sends
   it (the gap checked against the minimum size before the order rounds it). The row is left out of the entries and
   exits. Checked against a Qubx strategy sending the same orders (tests/test_hold_and_hedge.py, TestHedge; with ratio
   0.4 in jet the fills differ).
2. `FixedLeverage(leverage, hold_qty=True)`: above. Checked against a Qubx strategy that emits no signal on a side
   already held (TestHoldQty; without `hold_qty` jet's fills differ).
3. `when(x op f * position.open_price)` with market: above. Checked against a Qubx strategy closing at 0.2 % from the
   opening fill each minute (TestOpenPriceExit; at 0.15 %, 0.25 % or 0.3 % in jet the fills differ).

## A hedge whose ratio changes over time

```python
L = ...                                                     # - an expression on the hedge row, e.g. a trend rule's leverage
universe >> at("@23:59:59") >> entry_by(market(iff(short, -1) * FixedLeverage(0.05, hold_qty=True)))
         >> hedge(U["BTCUSDT"], ratio=L, at="1h -1s")       # - the row re-traded each hour to -L x the legs' dollars
```

1. `hedge(row, ratio=x)` with an expression: at each time the row is traded, it goes to -x x the legs' dollars at that
   time (each leg's quantity x its quote mid) / the row's quote mid, in one market order after the legs' orders, as
   Qubx's `set_target_position` sends it. x is read on the row at that decision (its whole history, as a tracker reads
   indicators); where it is NaN the row is left as it is. The legs are every other row with a position. A number keeps
   the fixed hedge above: each leg's dollars at its entry.
2. `at=`: the times the row is traded, in Qubx's schedule format; each must be a bar's last second (another time
   raises, naming it), and those bars get a decision. Without `at`, the row is traded at every decision.
2b. `per="equity"`: the row goes to -x x the equity at that time / its quote mid (a hedge sized on the account, e.g. a
   rolling beta); a number ratio is read as a constant. Default `per="legs"`, the legs' dollars as in 1. Checked against
   a Qubx strategy setting the row to -ratio x ctx.get_total_capital() / its mid (TestVaryingHedge
   test_equity_fills_equal_to_qubx, check_exact).
3. Checked against a Qubx strategy that sets the row at :19:59, :39:59 and :59:59 to -ratio x the legs' dollars, the
   ratio changing every 20 minutes, of both signs, with a NaN among them, while the legs trade at :29:59 and :59:59
   (tests/test_hold_and_hedge.py, TestVaryingHedge; the fills are equal, check_exact).

## Keeping universe members, halflife smoothing, the no-trade band

```python
universe = (r <= 40).at("@00:00:00").keep_while(r <= 50)       # - a member stays until its rank is over 50
wts      = [1 / ic.ewm(halflife="90d").std() for ic in ics]
universe >> entry_by(market(w * FixedLeverage(1.0), band=1.0, to_edge=True))
```

1. `x.at(schedule).keep_while(keep)`: at each time of the schedule, true where `x` is true, or where it was true at the
   time before and `keep` is true now; held between (jet.runvalues.KeepWhile). Checked against a Qubx strategy
   keeping the same members (tests/test_keep_while.py; with keep rank 1, i.e. no staying, the fills differ). Not the
   case 9 reference's rule: its screened universe keeps incumbents within the
   keep rank first, then fills with newcomers to exactly n; this one can hold more than n. Open question.
2. `x.ewm(halflife="90d")`: pandas' ewm(halflife=..., adjust=True) mean, the halflife in the data's bars; `.std()` on
   it is pandas' ewm std (bias=False), as the reference computes the IC volatility
   (`s.ewm(halflife=..., min_periods=halflife // 4).std()`; its min_periods is not in the spelling).
   `ewm(span=)` / `ewm(alpha=)` stay pandas' adjust=False. tests/test_methods.py.
3. `market(target, band=b, to_edge=False)`: quantkit's BufferedPositionsTracker as the case 9 reference runs it. The average size is
   the equity x (1 / annual volatility) / the universe's size / the close, the volatility ATR(10, sma) in % of the
   daily bars at the bar before x sqrt(365); a target within b average sizes of the position is not traded (numpy's
   isclose); outside, the position goes to the target, or with to_edge=True to the band's edge on its side
   (the reference's edge mode). A target under one lot closes; a sign change does not skip the band.
   Daily bars only so far. tests/test_band.py (to the target and to the edge; another width or the other mode in jet
   gives other fills).

## Rows Qubx's lookup lacks, read by load

```python
U = exchanges.stocks("NASDAQ", calendar="XNAS", tick_size=0.01, lot_size=1, min_size=1, min_notional=1)[nq100]
data = load(universe=U, timeframe="1d", storage="yahoo", exchange="YAHOO", start="2004-01-02", stop="2026-10-13")
```

1. The set describes the instruments the lookup lacks: `exchanges.stocks(exchange, calendar=, tick_size=, lot_size=,
   min_size=, min_notional=)`, the sizes the same for each row (all four or none), the calendar their sessions ("Days
   on daily bars of a session calendar" below). load only reads bars.
2. Rows picked by symbol from such a set give load its rows (`Instruments.named_in`); a bare
   `exchanges.stocks("NASDAQ")` names none. Rows picked from a set with no sizes raise, naming them.
3. `exchange=` with a universe on one exchange names the exchange the store keeps the bars under, when it differs
   ("YAHOO" for NASDAQ's rows): the rows keep the universe's exchange, reads and the cache use the store's.
4. `market=` defaults to the universe's sets' market type ("STOCK" for `exchanges.stocks`), else "SWAP".
5. CFDs the lookup lacks (Dukascopy's gold) the same way, as stocks (agreed: "as we did in stocks"):
   `exchanges.cfd("DUKASCOPY", calendar=None, tick_size=0.001, lot_size=0.01, min_size=0.01, min_notional=1)["XAUUSD"]`;
   the rows' market type is "CFD". Check: tests/test_loading.py `test_cfd_rows_take_the_sets_sizes`,
   `test_cfd_rows_take_the_sets_calendar_as_stocks`, `test_cfd_rows_without_sizes_raise_naming_cfd`.
6. `expr(data)` on such rows: the evaluation passes the data's market type to the set (a CFD set raised "the data
   names market_type=None"), and on daily bars of a session calendar, where a run works on the sessions laid end to
   end, each session's value goes back to its own day of the data, NaN (false) on the days between, as `data.close`;
   `expr(data, at=...)` there raises, not built. Check: tests/test_loading.py `test_an_expression_on_cfd_rows_reads_them`,
   `test_an_expression_on_session_rows_reads_the_sessions` (both failed before).
7. Check: case 1's 101 Nasdaq-100 stocks read this way and through the case's own bars builder (DailyBars, the same
   sizes and calendar) on the same Yahoo bars give the same 2,610 fills and equity. Yahoo's bars read later differ from
   the case's saved ones by a constant ratio per symbol (dividends and splits adjusted since: 57 of 101 symbols, e.g.
   0.125 for an 8-for-1 split), so that read gives 1,306 trades, not 1,311. tests/test_loading.py
   (TestRowsTheLookupLacks).

## The coins' total volumes, quantiles over every coin

```python
P = exchanges.perps("BINANCE.UM", quoted="USDT")
big = P.capitalization >= P.capitalization.quantile(0.5, across="coins")
pick = iff(big, P.total_volume.mean("3d")).rank(across="symbols", desc=True) <= 20
```

The fields a universe by market cap and turnover ranks on (a Qubx universe picking the 20 most traded over 3 days
among the coins in the top half by market cap).

1. `U.total_volume`: the store's `total_volume` of the row's coin, read as `capitalization` (the last record stamped
   before the bar's decision). `load(caps=True, aux=...)` reads both metrics in one read of the store's fundamental
   table.
2. `x.quantile(q, across="coins")`, x being `capitalization` or `total_volume` read off a set: per bar, the quantile
   (np.quantile's linear method) over every coin of the table, not only the set's rows. Each coin's value is its last
   record stamped before the bar's decision, counted when stamped at most 5 days before it. The Qubx picker reads the
   records of the last 5 days up to its time and takes pandas' quantile of each coin's last one. A decision just after
   a bar's open reads as of its own time (BeforeOpenView). Other values raise.
3. When a record is read: Qubx's store serves the records stamped before the current time (the time excluded) and
   stamps the coins' records at 00:00, so a record stamped Saturday is Saturday's value, read from then on: a weekly
   refit at Sunday 00:00 reads it (agreed as correct: Saturday's data is out after Sunday 00:00). jet reads, for a
   bar's value, the last record stamped before its decision in the bar's last second, so `.at("SUN @ 00:00")` reads
   Saturday's record too, and a 3-day mean over the bars before it reads Thursday's to Saturday's, as the turnover
   picker's records of the last 3 days. Reading records from the next day instead changed the universe at 208 of 330
   Sunday refits of a weekly cap-and-turnover universe against its Qubx run (2 with this rule).
4. Check: against pandas' `groupby("asset").last().quantile(q)` over each bar's 5-day window up to its decision, with
   coins outside the rows, a record within 5 days on one day and not on the next, and one stamped at 08:00
   (tests/test_fields.py, TestAcrossCoins); capitalization and total volume as of each bar's decision (TestFields).

## Indicator values on the warmup bars

1. A Qubx indicator (`ta.*`) is made at a symbol's first decision on the bars held then. Those history bars now hold the
   indicator's values as it was made with them (the numba plugins' values over the history, or the Qubx indicator's
   own series), on the bars where the symbol had no decision: a value a decision read is never changed. Of two spans'
   histories on one bar, the later span's is kept.
2. Why: a state carried over bars (`trend = iff(c > bands.upper[1], 1, iff(c < bands.lower[1], -1)).ffill()`) started
   at 0 at each join, so the first band crossing after a symbol joined gave a signal, while a Qubx strategy's detector
   holds the state its warmup gives. On a weekly cap-and-turnover universe this made 104 entries (171 fills) a Qubx
   run does not have; with the values on the warmup bars, 9,717 of the Qubx run's 9,994 fills are at the same time
   and symbol (9,316 before), and the runs trade the same symbols.
3. Check: tests/test_replay.py TestHistoryValues (the numba plugins and Qubx's code against Qubx's indicator made on the
   history bars). The parity check is unchanged (the strategies it runs read indicators only at decisions).
4. Open: a symbol that leaves the universe while holding a position (wait_for_change) has no indicator values after
   it leaves, while a Qubx strategy keeps the symbol and its indicators until the position changes; most of the
   remaining differences of that universe's run are on such symbols.

## FixedRisk scaled by the signal

Agreed: Qubx's argument name, `FixedRisk(risk, per_symbol=..., scale_by_signal=True)`.

1. Qubx's FixedRiskSizer sizes `sign(signal) x min(capital x risk / stop distance, max position) / entry / n symbols`,
   times `|signal|` only with `scale_by_signal=True` (default False). jet's FixedRisk did the first alone, so a side of
   -0.01 traded the same short as -1. With `scale_by_signal=True` the size is multiplied by `|signal|` after Qubx's
   other operations, in its order.
2. Only `market(...)`: `stops(...)` has levels and no signal, and raises with it.
3. Check: tests/test_market.py `test_scale_by_signal_equal_to_qubx` (a plan with sides 0.5, 2.0 and -0.01 against
   Qubx's FixedRiskSizer(scale_by_signal=True): fills equal; without the argument the same plan trades as with sides
   of 1 and -1); tests/test_stops.py `test_scale_by_signal_raises`.

## Runs added

`(run_a + run_b).tearsheet()` (agreed, the operator `+`): a Result plus a Result or Results gives Results,
the runs in that order. A run with no name is named by its position, as `simulate(data, a, b)` names them; a name
taken already gives the run its position (or the next one free). tests/test_results.py `test_runs_added`.

## Buys raised to the venue's minimum

`ladder(..., raise_to_min=True)` (agreed: the name is Dmitry's choice of the proposed one). A first bid or an add whose
size, rounded down to the lot as Qubx sends it, is under the venue's minimum is sent at that minimum rounded up to the
lot (Instrument.round_size_up) instead of being refused; an add's remainder under the minimum size is raised too, not
skipped. The minimum is the largest of the minimum size, the minimum notional at the mid price (Qubx's get_min_size,
jet.engine.exchange least_size) and the minimum notional at the bid's own price on the tick grid: the venue checks the
order's limit price, so a bid under the mid sized at the mid's minimum is refused live (Binance -4164), though Qubx's
simulation takes it. The adds keep their sizes from the first bid's notional, not from a raised first bid. Qubx's own
sizing already rounds an order up by one lot when that reaches the minimum (_adjust_size); raise_to_min matters for a
buy short of it by more. Sales are not raised: a reducing order on a derivative only needs a lot. Checked against a
Qubx strategy sizing its buys the same way at a capital of 150, where every first bid is more than a lot under the
minimums (tests/test_ladder.py `TestLadderRaisedToMinimum`; without it no ladder starts). Its ETHUSDT starts at 20, so
a lot is 0.1 % of the 20 minimum and every raised ETHUSDT bid comes out larger at its own price than at the mid (all
10 ETHUSDT fills differ with the mid's minimum).

## Days on daily bars of a session calendar

Daily bars on real dates, rows with a session calendar (the Instrument's `calendar`, e.g. `MarketData(...,
calendar="XNAS")`; sessions from exchange_calendars). A day with no session holds no bar.

1. A length in days counts sessions: `c.lag("2d")` on a Monday is Thursday's close, `after("2d")` from a Thursday
   decision exits on Monday (tests/test_sessions.py).
2. No decision falls on a day without a session. Results are on the data's dates: fills on their session's date,
   equity held over the days with no session.
3. How: the simulator lays the sessions end to end (jet.data.MarketData.on_sessions, jet.simulation.Simulator), bar i
   the i-th session; `start` / `stop` are read as the first session on or after them; arrays given on the data's bars
   (`Array`) are read on the sessions.
4. Not built there, and raising with their names: lengths in other units (h, min, w, mo), schedules and `.at(...)`,
   `at(...)` decisions, dated sets, Top, time fields and groupings by time, other timeframes, funding and market caps;
   rows of several calendars in one data.
5. Check: case 1 (101 Nasdaq-100 stocks, 2004-2026) on real dates, 8,320 days of which 5,730 XNAS sessions: 1,311
   trades, Sharpe 0.71, +166.1 %, max drawdown 11.5 %, CAGR 4.61 %, as with its sessions laid out by hand; every fill on
   a session date.


## Values known only during the run

```python
level = target.at("1h +44min +59s").groupby("hour").ewm(alpha=0.8, start=0.0)   # - 24 books in one series
held = tranches(level, times=[f"@{h:02d}:44:59" for h in range(24)], price=U.close, of_lag="7d", flat_within=0.4)
U >> entry_by(limit(held, price="close")) >> costs(U.fees(maker=0.0002, taker=0.0002) + funding())
```

1. `portfolio.equity` and `portfolio.equity.lag(...)` in a target: the parts that read them are generated as numba code
   (option (a)), with the three rules: a non-number at a scheduled time is no signal and keeps the last value; the
   equity is recorded at every decision of the target; a lag before the first record reads the first record.
2. `tranches(level, times, price, of_lag, flat_within)` (jet.helpers): the books written from those methods.
3. A method along time grouped by a part of the time, over a value held at times (`x.at(...)`), steps only at the bars
   where a value is taken: on 1m bars `groupby("hour").ewm(...)` steps each hour's book once a day. A non-number
   taken there does not step it.
4. Checked on the reference run with 24 hourly books: the books written this way equal the precomputed levels at all 59,736
   decisions that have one, and the run gives the same 18,194 fills.


## Ladder add levels per ladder

Agreed (Dmitry chose A, a level that may be an expression, over one argument multiplying every level): a level in
`ladder(adds=[(level, size), ...])` may be an expression, as `size` and `first_below` may; the sizes stay numbers.

1. A ladder's levels are read at the decision that placed the first bid which filled (the bid moves at each decision
   while the entry holds, as its size does) and kept while the ladder is open: their later values move no add
   (engine/ladder.py `keep_levels`, `Ladders.entry_levels`). A level NaN then places no add on that ladder.
2. Numbers are read through the same arithmetic as before: parity unchanged.
3. Check: tests/test_ladder.py `TestLadderLevelsPerLadder`: levels scaled 1 / 1.5 / 2.5 per decision (3 elsewhere)
   give the fills of a Qubx strategy keeping each ladder's levels from its bid, and fills that differ from fixed
   levels; constant expressions give the fills of the numbers. tests/test_engine.py `test_a_nan_level_places_no_add`.

## Ladder take re-priced from the bar, the symbol and the position's age

Agreed (Dmitry chose A on 2026-12-28, building it in jet with a Qubx check, over a copy of the engine in a study): a
ladder's `take([position.avg_price * x, ...])`, one multiple per number of adds filled, takes multiples that vary by
bar and symbol and may read `position.age`, e.g. a take that falls the longer a ladder is held:

```python
margins = [m - g * d * sigma**2 * S * (position.age / "1d") for m, d in zip(takes, depth)]
take([position.avg_price * (1 + iff(x > 0, x, 0)) for x in margins])
```

1. `position.age` is the ladder's age at the decision in ns, the decision's time less the open of the first fill's
   bar, as its TimeExit blocks read it; `position.age / "1d"` is in days. Other position values in a multiple raise.
2. The parts of a multiple without a position value are evaluated on the data (LadderRules.take_inputs); the rest is
   generated as numba code (jet.runvalues.TakeCode), whose decide sets each open ladder's multiples
   (Ladders.take_factor) before the ladder's own decide.
3. Such a take is cancelled and placed again at each decision, at the average entry times the multiple for the adds
   filled then (engine/ladder.py `place_take`), as a take at a market-data price is; a multiple that is NaN places no
   take. A buy cancels it until the next decision, as before. Multiples that are numbers keep the take resting until
   filled: parity unchanged.
4. Check: tests/test_ladder.py `TestLadderTakeByAge`: a take falling with the adds filled, the close over a number per
   symbol and the hours held, floored at the average entry, gives the fills of a Qubx strategy that cancels and
   places its take the same way at each decision (`RepricedTake`; 4 of its 12 takes fill at the average entry), and
   fills that differ from the fixed takes. Without the change jet raises "only a position value times a number is
   built yet".

## Resting orders

```python
buy = stops(long=hi, short=lo, active=win, per_side=1, per="1d", oco=True) * FixedLeverage(1.0)
U >> entry_by(buy) >> rules(max_entries=1, per="1d") >> exit_by(after("20min") | when(...)) >> costs(U.fees(...))
```

1. `stops(...)` (jet.engine.stops): at each entry decision the entry stops are cancelled and placed again at that
   decision's levels, on a flat symbol where `active` holds and the side has fills left (`per_side` per `per`). A stop
   fills at its level (Qubx's accurate_stop_orders_execution); one the quote has already reached is not placed, as
   Qubx's simulated exchange refuses it. `oco`: a fill cancels the other side's stop. Sized by FixedLeverage at the
   level. Exits: `after` and `when`.
2. `rules(max_entries=n, per="1d")`: at most n entries of the strategy in each period; the entry that uses the
   last one cancels every other entry stop.
3. Checked against Qubx strategies placing their own stop orders (tests/test_stops.py).
4. Ladder has no `active=` (no variants that change executions): its first bid is moved at each
   decision where the entry holds and cancelled at the first where it does not; `first_lives` is gone.
5. Not built from the canvas: FixedRisk sizing of stops (4a, 4b), a `stop(...)` exit at a level for stops,
   `max_leverage=`, at(..., tz=), `.at(..., after=)`.

## Rules on the entries; market's stop and take at a price

```python
strategy = (
    NQ
    >> entry_by(market(signal * FixedLeverage(1.0)))
    >> rules(only_flat=True, max_entries=2, per="1d")
    >> exit_by(stop(setup.stop) | take(setup.target) | when(flat))
    >> costs(...)
)
... >> entry_by(ladder(...)) >> rules(max_positions=4) >> ...
... >> entry_by(pairs(...)) >> rules(max_positions=10, rank_by=ev, unique_legs=True) >> ...
```

Agreed: a step named `rules(...)`, after `entry_by` and before `hedge`, holding `max_entries` and `only_flat`; then
`max_positions`, `rank_by` and `unique_legs` moving into it, and entry_by's old arguments removed: `entry_by(...)` holds
only the tactic.

1. `rules(max_positions=n, rank_by=x)`: the most symbols held at once, highest rank first into the free places (ladder,
   pairs): what `entry_by(..., max_entries=n, rank_by=x)` was.
2. `rules(max_entries=n, per="1d")`: the most entries of the strategy in each period, periods counted from midnight UTC
   (stops, market). Only filled entries count. `max_entries` without `per` raises (positions at once are
   `max_positions`). With market:
   - An entry is a fill that leaves the symbol on a side it did not hold before: from flat, or a reversal. A signal on
     the side held (a resize) or of 0 is not an entry and is never dropped.
   - At a decision a signal that would open a position is dropped once the period's entries are used: those filled in
     the period, and those this decision has already sent, in the symbols' order (the data's order; Qubx's
     ctx.instruments order changes with PYTHONHASHSEED). An entry sent that does not fill (under the minimum size) does
     not count at the next decision.
   - A signal of the other side that would replace an exit at the same decision takes its entry there; with none left,
     the exit closes and the signal is dropped.
3. `rules(only_flat=True)` (market): a signal other than 0 on a symbol holding a position (to the minimum size) is
   dropped, whichever side. It is read after the decision's exits: a position an exit closes at this decision leaves
   the symbol flat, and a signal there opens a new position (two fills, where without the rule the signal replaces
   the exit in one). A signal of 0 still closes, and stops, takes, `after` and `when` act as before.
4. A rule set that the tactic does not read raises an error naming both, when the chain is written, e.g.
   `rules(only_flat=) with ladder(...) is not built: ladder reads max_positions, rank_by` (ladder: max_positions,
   rank_by; pairs: max_positions, rank_by, unique_legs; stops: max_entries, per; market: max_entries, per, only_flat;
   limit: none).
   `entry_by(..., max_entries=4, rank_by=x)` raises a TypeError giving `entry_by(ladder(...)) >> rules(max_positions=4,
   rank_by=...)`, and `entry_by(..., unique_legs=True)` one giving `rules(unique_legs=True)`.
5. `rules(unique_legs=True)` (pairs): no row in two pairs, what `entry_by(..., unique_legs=True)` was; pairs without it
   raises, as before (only True is built).
6. `market` reads `stop(level)` and `take(level)`, a price of the market data (no position value), one for both sides
   or in `by_side(...)`, as Qubx's SignalRiskPositionTracker reads a signal's `stop` and `take`:
   - Read at the decision whose signal sets the target, rounded down to the tick, and placed once the position reaches
     its target, as the other forms. Kept until the position closes; a later signal on the side held that trades
     places them again at that decision's prices, as Qubx's tracker does.
   - FixedRisk sizes from the distance between the entry (the quote) and the stop: min(equity x risk / |stop / entry -
     1|, max_leverage x equity) / entry. The forms over `position.open_price` are unchanged; one form per side.
   - NaN: no order for it. With FixedRisk a NaN stop drops the signal (Qubx's run fails there: its RiskController
     indexes the empty list FixedRiskSizer returns for a signal without a stop). With FixedLeverage Qubx places a limit
     at NaN that never fills, and logs errors when it cancels it; its fills equal jet's.
   - Already passed when placed: a take fills at once at the quote, as taker; a stop fills at its own price, at the time
     it was placed, booked at the next update (qubx.backtester.ome's deferred execution report; jet booked it at the
     next update's time before, now the placement's).
7. Checks: tests/test_rules.py `TestMarketRules`: market with `rules(only_flat=True)`, `rules(max_entries=2 or 3,
   per="1d")` and both, over two UTC days with stops, takes, `after("3h")` and planned exits at the same decisions as
   signals, gives the fills of a Qubx strategy applying the same rules to the signals it emits (`RuledSignals`); each
   run differs from the run without rules, and with max_entries the most entries in a day equals it. With the entry
   check left out of the engine 3 of the 4 runs differ from Qubx. tests/test_market_levels.py: stop and take at prices
   (FixedRisk and FixedLeverage, both sides and by_side), with a take and two stops already passed, signals without
   a stop or a take, a reversal and a repeated side, against Qubx's SignalRiskPositionTracker per side (one tracker
   for both sides gives the same fills there).

## Daily bars on a clock

```python
clock = "America/New_York+6h"                       # - midnight on this clock is 18:00 New York
nq = U["USATECHIDXUSD"].ohlc("1d", tz=clock)        # - days from 18:00 to 18:00 New York
btc = U["BTCUSDT"].ohlc("1d")                       # - days from 00:00 UTC, as before
```

Agreed: `tz` an argument of `ohlc`, read as `at(..., tz=)` reads it (jet.schedules.Times.zone); `load` takes none, so
markets with different days can share one load.

1. With `tz`, each day runs from midnight to midnight on that clock (MarketData.days_on): 23 or 25 hours on the days its
   zone changes its clock (2025-03-09 and 2025-11-02 for New York). The days are cut from the data's bars, which must
   be shorter than a day and none of which may cross the clock's midnight; otherwise an error. Other timeframes with
   `tz` raise: not built.
2. The daily bars keep one bar per date on their grid and each day's real open and close (MarketData.opens, closes). A
   decision reads the last day whose real close is at or before its time (Evaluation.as_of_closed): at 17:59:59 New
   York the day before, from 18:00:00 the day just closed.
3. Daily bars are kept by (timeframe, symbol, clock), so days on two clocks in one chain stay apart: values over each
   are computed on their own days and combined at the decisions, e.g. `iff(nq.close > btc.close, 1.0, -1.0)`. One
   symbol's days on a clock are cut from the data's row of it, never from a series loaded on UTC days;
   `Bars(..., tz=...).ret(...)` is not built (`.close.ret(...)` is).
4. Without `tz` the days are the same as before, from 00:00 UTC.
5. Check: tests/test_day_clock.py: each day's open, high, low and close against pandas on 1-minute bars, over both 2025
   New York clock changes; the decisions one minute before and at 18:00 New York; every decision against pandas; two
   clocks in one chain; no clock giving pandas' UTC days. Reading the days by their grid instead of their real closes
   fails 4 of them.

## IC of a value, research only

Agreed before building: the spellings `x.forward(length, after=)` and `f.ic(targets)`, the targets being expressions
(so a return ahead other than over a time works too, and `ic` takes no horizons), the trigger as `iff(s, f).ic(r)`,
and both ICs (across symbols per bar, and over all observations at once).

1. `x.forward(length, after=None)`: x at t + after + length over x at t + after, minus 1, on the bar grid, the times
   converted to bars as `lag` converts its length. `close.forward("10d")` is from now to day 10;
   `close.forward("1d", after="9d")` from day 9 to day 10 (daily buckets of a 10-day return). NaN where either bar is
   missing and over the last after + length bars of the data. It reads the future: a chain whose expressions read it
   raises `forward(...) looks ahead: it is for research (ic), not a chain` (Simulator.evaluation).
2. `f.ic(r)` takes one target or a list (one column or row each, labelled as on the chart by the length of the
   returns ahead the target reads, "2h", "1d after 9d", also for an expression of several of one length such as a
   net return `close.forward("1d") - fees.forward("1d")`; by its repr when it reads several lengths or none; a label
   two targets share numbered from the second, "2h", "2h (2)": Dmitry chose this over naming targets by a dict or
   an `x.named(...)`, after a net return's repr filled the chart's title and the table's index; checked by
   tests/test_ic.py test_targets_sharing_a_name_numbered and
   test_an_expression_of_returns_ahead_of_one_length_named_by_it), e.g.
   `f.ic([close.forward(h) for h in ("1d", "3d")])`. It is not an expression: `res = f.ic(r)(data)`.
   Observations are the (bar, row) pairs where `f(data)` and `r(data)` both have a value, so the NaN outside a trigger
   (`iff(s, f)`) and outside f's set are not observations.
3. `res.cross_sectional_ic` (bars x targets; agreed spelling, was `per_bar`): at each bar, Spearman across the rows
   (pandas ranks with average ties over the pairs valid in both, then Pearson of the ranks; NaN with fewer than 2
   pairs), a series over time. `res.pooled` (targets x ic, n): Spearman over all observations at once; with one
   symbol it is the Spearman over time of that symbol's pairs, and the cross-sectional IC has no values. A monthly IC
   (Spearman over each month's observations) was built and removed; the chart shows the IC by target instead.
4. `res.summary(chart=True, over="30d")`: per target the cross-sectional IC's mean, std (ddof=1), ir = mean / std,
   t = ir x sqrt(n), nw_t (Newey-West, Bartlett kernel, population variance, lag = the bars of the longest forward
   inside the target minus 1, 0 without one), n; pooled_ic, pooled_n. The chart draws the mean cross-sectional IC of
   each target as bars with its t above (as xfactor's "mean rank-ic by horizon"; a return ahead named by its length,
   "2h", "1d after 9d"), then a plot per target: the cross-sectional IC's rolling mean over `over` as a line (agreed
   spelling, as `over=` in the methods along time; drawn once the window spans `over` from the first IC) over its
   cumulative sum as a shaded area, on its own right axis with 0 at the same height. The bars are drawn only with two
   targets or more; each target's plot is titled by its name, mean IC and t, two plots in a row (one target, or an
   odd last one: the whole row). Colours come from the current matplotlib style (the notebook's dark or light theme).
5. Check: tests/test_ic.py. TestForward against pandas `shift(-n)` of the panel, with and without `after`, and the
   chain raising; TestIC against scipy's spearmanr per bar (with a trigger by `iff`) and over the stacked
   observations, and the summary's statistics written out with numpy.

Points 3-4 are `across="symbols"`. Agreed after (one symbol gave nothing to rank): `f.ic(r, across=None | "symbols",
over=None, aggregate=None)`, `across=None` (per symbol along time, as `across=None` means per row in the other
methods) the default, `across="symbols"` the cross-sectional IC above, warning when no bar has 2 symbols; the rolling
window in `ic(..., over=)`; t and nw_t as below; `aggregate="mean"` the mean only.

6. `f.ic(r)(data).summary()`: per (symbol, target), symbol by symbol, `ic` = Spearman over that symbol's pairs in
   time order, `n`, `t`, `nw_t`. With z = the product of the two ranks (pandas, average ties), each less its mean and
   over its population std, ic is the mean of z; t = mean / (std(z, ddof=1) / sqrt(n)); nw_t the same with the
   Newey-West standard error over lag = the bars of the return ahead minus 1 (IC.along_time).
7. `f.ic(r, over="90d")`: `res.rolling_ic` (bars x (symbol, target)), at each bar Spearman over the pairs of the last
   `over` of bars, from the bar where the window first spans `over` from the symbol's first pair; NaN with fewer than
   2 pairs (IC.rolling_spearman, numba). The chart adds a plot per symbol, a line per target.
8. `f.ic(r, aggregate="mean")`: summary per target, `ic` the mean across the symbols that have one, `symbols` their
   count; no t (the symbols' returns move together, so a t across them would treat them as independent).
9. `ic(across="symbols", over=...)` or `aggregate=` raises (the cross-sectional chart's window is
   `res.summary(over=...)`); along time `summary(over=...)` raises (the window is `ic(..., over=)`).
10. The chart along time: a heatmap of ic per symbol (rows) and target (columns), its own figure with cells of
    about 0.5 x 0.3 inch, each with its value; symbols ordered by the sum of their ic over the targets, largest on
    top (Dmitry's request), a symbol without an ic left out (it stays in the table); target names above and below.
    The rolling plots, with `over`, are a second figure in the same order, with one legend for the figure; past 4
    targets their lines step along one colour scale in the targets' order ("cool" on dark, "viridis" on light,
    ICResult.target_colors). Target names go above the heatmap, and below it too past 25 symbols. A character of a
    symbol's name that no installed font draws (Chinese names, without a CJK font) is written "?"; an installed CJK
    font is used as a fallback. Chart titles are green (`ICResult.title_color`), dates written by matplotlib's
    ConciseDateFormatter.
11. Check: tests/test_ic.py TestICAlongTime: ic against scipy's spearmanr per symbol (with a trigger), t and nw_t
    written out from scipy's ranks, the rolling IC against spearmanr over each window, the mean across symbols; the
    warning and the errors in TestIC.

12. `ic(..., min_count=)` (agreed: a symbol in the set for 2 days gave an IC of 1.000 over 2 pairs): every IC
    from fewer than `min_count` pairs is NaN, with `n` still counted: a symbol's pairs along time (ic, t, nw_t), the
    pairs in a rolling window, a bar's symbols across symbols, the pooled observations. None: 2, the fewest a
    correlation takes; below 2 raises. A row without an ic is left out of `summary()` (Dmitry: no tables with NaN),
    the heatmap and the mean across symbols; `res.time_series_ic` keeps every row with its n. Check: TestICAlongTime `test_min_count_*` against scipy's spearmanr with the same minimum.

13. `pearson` in the summary (agreed: Dmitry, "small addition to ic", name and both modes): across symbols, the mean
    of each bar's Pearson correlation of `f` with `r` across the rows (IC.pearson_rows, the same per-row correlation
    the rank IC runs on ranks); along time, each symbol's Pearson correlation over its pairs, and its mean with
    `aggregate="mean"`. `min_count` holds for it as for the IC. Why: a strategy whose score had rank IC +0.0221 (t
    4.53) lost on paper, Sharpe -1.02; its pearson is -0.0075, the largest 1% of next-day moves (15.7% or more, on
    the coins it shorted) carrying -139.9% of capital against +26.7% for the rest. Check: tests/test_ic.py
    TestPearson, against scipy's pearsonr per bar and per symbol.

Chosen, not yet agreed: the names `res.time_series_ic` ((symbol, target) x ic, n, t, nw_t; what summary() gives along
time) and `res.rolling_ic`; labels by name instead of repr (from the sketch of the table, `symb1 | h1`); the heatmap's
colours (RdYlGn, symmetric around 0).

## Returns ahead by quantile bin of a value, research only

Agreed before building: the spelling `f.bins(r, q=10)(data)` (Dmitry chose it from three); bins are quantile bins per
bar over the symbols; a bin's point on a bar is its mean return (one point per bar, not one per symbol); the return
as given (not less the bar's mean); no `across=` ("we need distr for each bin"). The table's columns were listed with
the question.

1. Per bar, over the symbols where `f` and the target both have a value: the bin edges are the values' percentiles at
   0, 100 / q, ..., 100 (np.percentile, as pandas' qcut takes them with Series.quantile); bins closed on the right,
   the lowest value in bin 0, as `qcut(values, q, labels=False)`. A bar with fewer than 2 such symbols, or whose
   edges repeat (where qcut with its default duplicates="raise" raises), is left out, so bin k is the same quantile
   on every bar; `x.qcut(q, across="symbols")` instead drops the repeated edges and gives fewer bins.
2. A bin's point on a bar: the mean of the target over its symbols there; none where the bin has no symbol (a bar
   with fewer symbols than q).
3. `summary(chart=True)`: per (target, bin) over the bars with a point: n, mean, std (ddof=1), the 1 / 5 / 25 / 50
   (`median`) / 75 / 95 / 99 % quantiles (linear, as pandas), `share > 0`. The chart: a box per bin from these
   numbers (matplotlib's bxp), per target, two plots in a row.
4. `q` has no default and is a whole number of at least 2; no targets (an exhausted generator) raises, as `ic`.
5. Check: tests/test_bins.py against pd.qcut and groupby per bar, then pandas' std / quantile per bin, on values
   with and without tied bars (without the left-out rule the tied case fails).

Chosen, not yet agreed: the column name `share > 0`; bins numbered from 0 (as `qcut`) where the request listed the
symbols top first; the box's whiskers at 5 and 95 %.

## A model fitted along the bars, and a run's trades

Agreed before building, one answer at a time: predictions as an expression for strategies and a report from the same
out-of-sample predictions; labels from expressions and from a run's trades; one model for all symbols; rolling and
expanding windows; the spelling `fit(features, label, model=, every=, over=)` (the design sketch's, case 7); a report
per refit with feature importances; the names `min_train=`, `run.trades()` / `run.trades.pnl`, `p.report(data)`.

1. `p = fit(features, label, model=..., every="7d", over="360d")` (jet.fitting.Fit, exported `fit = Fit.of`).
   `features`: a list of expressions, or a dict of names to them (the names label the importances); a feature
   reading `forward` raises. `label`: an expression, rows where it is NaN do not train (a trigger: `iff(s, label)`).
   `model`: sklearn-style (`fit(X, y)`, then `predict_proba` or `predict`), copied fresh (deepcopy) at each refit.
   `over=` a rolling window, or `min_train=` a window from the data's start (the first refit after it); one of the
   two, else it raises.
2. Refits at the decision of bar T = over - 1 (or min_train - 1), then every `every` bars. A refit trains on the
   (bar, symbol) rows from bar T - over + 1 (or the first bar) up to T that have every feature (each NaN outside its
   set) and a label known by T: a label reading forward values at bar t is known at t + the largest after + length
   of them, one reading a run's trades at the trade's closing bar (never on a row without a trade), another at t.
   Rows in bar order, all symbols in one model.
3. `p` at bars T up to the next refit: a classifier's probability of its larger class (1 / True; a model trained on
   one class gives 1 or 0; more than two classes raise), a regressor's predict; NaN before the first refit and on rows
   missing a feature. A chain can read `p`: the check that raises on `forward` (and on a trade field) does not look
   into a fit's label (Forward.ahead_in). Over run values (portfolio., position.) it raises: not built.
4. `run.trades()` (jet.trades.Trades): a trade is a symbol's position from the fill that opens it to the fill that
   brings it back to 0, its adds inside it; a fill crossing 0 closes one and opens the next, its quantity and fee
   split in proportion. Columns: symbol, side, opened, closed (NaT while open at the end), pnl (the fills' cash less
   their fees, plus funding paid after the opening fill up to the closing one), ret (pnl over the dollars paid to
   open and add), bars (opening fill's bar to the closing one's). `run.trades.pnl` (`.ret`, `.side`, `.bars`,
   jet.trades.TradeField): the value on each closed trade's opening bar and symbol, NaN elsewhere, known at its
   closing bar; two trades opening on one bar and symbol keep the first. A chain reading it raises ("... looks ahead:
   a trade's value is known at its exit").
5. `p.report(data)` (FitReport): `.folds` a row per refit (refit, train_from, train_to, rows, test_from, test_to,
   test_rows, and out-of-sample auc / accuracy / log_loss for a classifier, ic / r2 for a regressor, on the rows
   predicted whose label the data holds), `.importances` refits x features (`feature_importances_`, else `coef_`,
   else NaN), `.summary(chart=True)` the folds and a chart of the mean importances. The refits are made once per data
   and run settings: `p(data)`, `p.ic(r)(data)` and the report share them.
6. Check: tests/test_fit.py. Predictions against the loop written with sklearn by hand (classifier and regressor,
   rolling and expanding); a recording model: each refit's latest row is T - the label's bars ahead, and with a trade
   label the latest trade closed by T; the trades: pnl adds up to the run's gain (fees included), a trade opens on
   each fill from a flat position or crossing 0; a chain reading `p` runs, one reading a trade field raises; the
   scores against sklearn's roc_auc_score, accuracy_score, log_loss, r2_score and scipy's spearmanr, the importances
   against a model fitted by hand; the report reuses the refits. scikit-learn is a dev dependency (tests only).

## Covariance and variance along time; ranks and windows in numba

1. `x.cov(y, over="30d", min_count=None)` (Dmitry's spelling, for `(x * b).mean("30d") - m * b.mean("30d")`): per row,
   pandas' `rolling(window, min_periods=min_count).cov(y)`, ddof=1 over the bars where both have a value; min_count
   None is the window's bars, as pandas and as `x.corr(y, over=)` (jet.methods.RollingCov). `x.var(over=)` and
   `x.var(across="symbols")` (Dmitry: "same for var"): pandas' var, ddof=1, as `std` (min_count default 1).
2. Ranks across symbols (Rank.ranks) and windows along time (Aggregate.rolled: sum, mean, count, max, min, std, var)
   are numba ports of pandas' own algorithms (window_aggregations.pyx: Kahan sums, Welford's variance, runs of one
   value, the monotonic queue for max / min; infinities as NaN except for count); the median along time stays
   pandas'. The cov is pandas' cov_func on those means. Results are pandas' to the bit.
3. Check: tests/test_methods.py `test_rank_with_ties_nan_and_inf_as_pandas` (5 tie rules x desc x pct),
   `test_along_time_with_nan_inf_and_runs_as_pandas` (7 statistics x windows x min_count),
   `test_cov_along_time_as_pandas_rolling`, `test_var_along_time_and_across`, all with exact equality; besides,
   2,920 random rolling cases and 840 random cov / var cases equal. Parity unchanged.

## Rolling z-score along time

Agreed spelling (requested as written): `x.zscore(over=<length>, min_count=None)`, `over` required (no default;
`over=None` raises). The rolling z-score per row, `(x - x.mean(over, min_count=)) / x.std(over, min_count=)`
(pandas' rolling mean and std, ddof=1), e.g. `-ta.macd(c, 6, 18).zscore(over="30d")`. NaN where the window holds fewer than `min_count` values (default 1, so the
first value's std is NaN); a std of 0 gives what the division gives. It is built from `mean` and `std`, so over run
values it raises as they do. Qubx's `ta.zscore(x, period, smoother=)` stays the indicator over a number of bars.
Check: tests/test_methods.py `test_zscore_as_pandas`, against pandas' rolling mean and std with and without
`min_count`.

## A universe changing after the bar's last update

Bug found on a daily universe held at "1d" (Dmitry: `portfolio >> ...` traded 8 symbols in five years): a schedule
falling after the bar's last price update (daily updates end at 23:54:59.9, "1d" fires at 23:59:59) gave
`universe_slot` 4, and the engine applies a change only at slots 0-3 or at the first bar, so the universe never changed
after the first bar, silently. Agreed fix (Dmitry: "apply change at next bar's first update"): with `universe_slot` 4,
the change of bar k runs at bar k + 1 before its first update, at its own time (bar k + 23:59:59), before an open
decision of bar k + 1 and after a decision at bar k's last second; at boot such a universe is the bar before the
first's, the one known then (jet.engine.core.change_universe takes the universe's row apart from the bar). Checked
against Qubx: tests/test_universe_after_last_update.py, daily bars, the universe each day the symbols that rose,
set at 23:59:59, decisions at 00:01 and at 23:59:59, fills equal (before the fix: 55 jet fills, 153 Qubx). The test
compares up to the data's last bar: jet's run ends at its open, the panel's Qubx run at its end. On the 1d data:
`cond.at("1d")` as a chain's universe trades 392 symbols (was 8).

## Instrument specs as at a time

Agreed (Dmitry: "specs at is ok"; no cache: the service keeps every version): `load(..., specs_at=<time>)`. Qubx's
instrument service returns, for each listing, its versions with `valid_from` / `valid_to` and their tick, lot, minimum
size and minimum notional (/snapshot; 771 of 10,928 listings had more than one version on 2026-12-19); it takes no
time parameter. Qubx's lookup builds an instrument from the current version only, once per process, so a backtest
run today reads today's specs on every bar, and a reference run made earlier read that day's: re-running it drifts
(1.2.0 Funding hour: ZILUSDT's tick 1e-6 until 2026-12-16 08:30 UTC, 1e-7 since; 39,662 of 40,200 fill quantities
apart). With `specs_at`, `load` reads the listings once and gives every row the version valid then, in the size
arrays the run reads and in `data.instruments()`; before a listing's first version its earliest, with a warning.
One time for the whole run, as a Qubx run reads one spec per instrument. Specs before the service's first record are
not known (BINANCE.UM: every listing from 2026-07-09). Check: tests/test_loading.py TestSpecsAt; on the real data,
1.2.0 Funding hour with `specs_at="2026-12-10 18:52"` (its reference's run time): 40,200 / 40,200 fills, 0 differences.

## A universe reading market caps without caps=True

Asked (Dmitry: a clearer error than "capitalization reads the market caps", which came at the IC's evaluation, deep in
the stack): `load(universe=...)` refuses, before reading anything, a universe (not a Top, which reads the caps anyway)
whose expressions read `capitalization` or `total_volume` while `caps=False`, naming each field with the set it is read
off and the argument to give: `load(..., caps=True, aux=<the storage holding COINGECKO.FUNDAMENTAL's market_cap and
total_volume>)` (the source from `caps_source`). A value evaluated later on data loaded without them says the field is
not in the data and how to load it (MarketData.COINS). Check: tests/test_loading.py TestCapsNeeded (refused before any
read of a storage that fails on every read; accepted with caps=True), tests/test_fields.py.

## Tearsheet options

Agreed spelling (requested as written): `res.tearsheet(show_leverage=False, account_commissions=True, **options)` on a
Result and on Results, passed to Qubx's `tearsheet` under its own names: `show_leverage` as `plot_leverage` (the
leverage plot), `account_commissions` as `account_transactions` (the cumulative commissions taken off the P&L,
qubx/core/metrics.py); the defaults are Qubx's. Other options go through as they are. Checked on a two-symbol run
with fees: gain -8,348.27 with commissions, -5,165.33 without, apart by its 3,182.95 of fees; `show_leverage=True`
adds the leverage axes (2 to 3).

A run's tearsheet adds a table by symbol (requested: rows Gain %, Volume %, Bps/volume, N trades, a column per
symbol; symbols with a gain of 0 left out): from the Qubx session the tearsheet reads, Gain % = the symbol's `_PnL`
less its `_Commissions` (with `account_commissions`) as a percentage of the starting capital (agreed after a share of
a negative total gain showed a losing symbol positive; the symbols' sum is the tearsheet's Gain, checked: -99,994.37
both on a 1d run; `_PnL` holds funding); Volume % from Qubx's traded_notional; Bps/volume = the symbol's `_PnL` before
commissions x 1e4 over its notional (Qubx's bps_volume); N trades its executions. Columns largest gain first.
`tearsheet()` still returns Qubx's table; the table by symbol is shown after the cell's output (IPython's
post_run_cell, once), printed outside IPython. Chosen, not
yet agreed: the name `Result.by_symbol(session, account_commissions=True)`; a run of several (Results) has none.
Check: tests/test_results.py `test_by_symbol_against_the_fills_and_the_tearsheet` (volume and count from jet's fills,
the sums against the tearsheet's Gain, Execs and Bps volume, a symbol never traded left out).

## Built, then agreed

1. Variants: `chain.replace(size=...)` gives a variant with steps, the tactic or their arguments changed (instead of
   building each variant from shared parts); the name follows Python's `dataclasses.replace`.
2. The names inside the steps: `ladder`, `market`, `limit`, `take`, `stop`, `after`, `when`, `by_side`, `fees`,
   `funding`; and `perps`, `top`.
3. Choices of this implementation, where it differs from the design sketch:
   - Expressions keep their names: `ta.ema(close, 900)` (periods in bars, as Qubx takes them), `Bars`, `Buckets`,
     `TakerImbalance`, `MarketCap`, `position.avg_price`. The sketch's `ema(close, "15h")`, `cap(...)`, `bars(...)`,
     `thirds(...)` and `avg_price` would be a separate renaming.
   - `ladder(adds=[(level, size), ...])` takes the adds as pairs, and `take([...])` its prices by number of adds as a
     list (the sketch's `by_adds(...)` is not built).
   - `when(..., block="24h")`, the time new positions stay blocked, was `block_entry`.
   - `perps` takes the venue as Qubx's lookup names it: `perps("BINANCE.UM")`.
   - `top` keeps its arguments: `blacklist=` (the sketch wrote `without=`).
   - `limit(Stagger(...))`, the staggered books, is a tactic the sketch did not have.
4. `FixedLeverage(leverage, price="close", capital="before_exits")` (case 6): the size at the bar's close (the quote's mid) instead of the
   ask / bid, on the equity read before the decision's orders instead of after its closes. The defaults,
   `price="quote"` and `capital="after_exits"`, are Qubx's FixedLeverageSizer. Checked against a Qubx strategy sizing
   itself so (tests/test_sizing_at_close.py; with either default in jet the fills differ).
5. For case 9's members, as pandas names them:
   - `min_count=` on `sum / mean / max / min / std / median(over=...)` and on `ewm(halflife=...)`: a window or a
     smoothing with fewer values is NaN (pandas' min_periods). `median(over=...)` along time is new; `median(across=)`
     is as before.
   - `x.qcut(q, across="symbols")`: per bar, pandas' qcut(row, q, labels=False, duplicates="drop").
   - `x.fillna(value)`: a NaN replaced by a number or an expression, as pandas' fillna (a shorter
     `iff(x.isna(), 0.0, x)`; the name is pandas').
   - Lake fields: `imbalance_bps_200_avg` and `imbalance_ratio_bps_200_avg` (table `l2_imbalance_bps`), read by
     their names in the store (see "Fields by name, from the data").
   - `x.winsorize(q, across="symbols")`: per bar, values clipped at their q and 1 - q quantiles across the set's rows.
   - `x.diff(length)`: as pandas' diff, the length a time as for `lag`; pandas' pct_change is
     `x.ret(length)`.
   - `expr(data, at="@00:01")`: the value as the decision at that time just after each bar's open reads it (the bar
     before's values, records and sets as of then), a row per decision's bar from the data's second bar to the bar
     after its last. Without `at`, as before: the whole bar's values.

## Chosen, not yet agreed

1. A bar's value (open, high, low, close, volumes) is NaN on a bar where the symbol has no data, as in a pandas panel;
   `x.ffill()` carries the last one. The funding rate and the market cap hold their last record. Until 2026-12-11 jet
   carried every field's last value over such bars. Without the carry
   no reference run moves (the parity runs and cases 1, 2, 3, 6), and case 9's weights equal its reference's
   (tests/test_no_bar.py).
2. `P.select(n, by, join=, stay=, stay_to=, distinct=, distinct_from=0, over="60d", residual=True, after="30d",
   returns=, read_at="@00:01")` (a selector separate from `top`, with filters given by the user): a dated set chosen
   day by day from P's rows, as case 9's reference chooses its universe. Each decision ranks the rows by `by`,
   largest first, among those passing `join` (or `stay` for a row held the day before); with `distinct`, a row among
   the first 3n whose correlation of returns over `over` (less each row's beta to the equal-weight mean, when
   `residual`) with a larger row kept is over `distinct` is left out, from `after` into the data; `distinct_from=N`
   (Dmitry's name, 2026-12-19) never leaves out the first N rows of that order, which still count as larger rows a
   smaller one is compared with (the factors code's `dedupe_exempt`; tests/test_select.py); held rows keep their seat
   while ranked within `stay_to`, the rest go by rank.
   Values are read as the decision at `read_at` reads them (the bar before's). `rule.on(data)` gives the members
   chosen on `data` as a dated set, to trade on other data (case 9 chooses across every perp and loads the fields of
   the ones ever chosen). Case 9: equal to its reference's choice on all 2,934 days (tests/test_select.py).
3. A set inside an expression as a condition, `iff(S, x)`, is not a set the expression's values are read off or
   ranked across: `iff(S, x).rank(across="symbols")` ranks across x's set (tests/test_methods.py
   TestSetAsCondition).

## Operators

| operator | meaning | example |
|---|---|---|
| `>>` | then: the next step | `universe >> entry_by(...)`, `perps("BINANCE.UM") >> top(10, by=MarketCap(stamps=7))` |
| `&` `\|` `~` | and, or, not of conditions | `dip & (universe.age >= "24h")` |
| `\|` between exits | whichever triggers first | `take(...) \| after("5d")` |
| `*` | scales a size or a side; a side times a sizing is market's target | `cross * FixedRisk(0.01)` |
| `+` between costs | both charged | `U.fees(...) + funding()` |

## Steps

A chain goes in this order, each step once. Steps in brackets are optional.

| step | what it gives the engine |
|---|---|
| `[universe]` | a set or a true / false value over one, starting the chain: the symbols traded at each time |
| `[perps(venue, quote="USDT")]` | the perpetuals a `top` ranks: its venue and quote |
| `[top(n, by=MarketCap(...), every=...)]` | the symbols traded at each time (no universe or top: every symbol of the data) |
| `[at("HH:MM:SS", ...)]` | the times of day of the entry decisions (none: every bar's decision) |
| `entry_by(tactic)` | the tactic, with its own signal and sizing |
| `[rules(max_positions=, rank_by=, max_entries=, per=, only_flat=, unique_legs=)]` | the limits on the entries: the most symbols held at once and the order in which symbols take free places (ladder, pairs); the most entries per period (stops, market); signals only on flat symbols (market); no row in two pairs (pairs) |
| `[hedge(row, ratio=1.0, at=None, per="legs")]` | one row held the other way against every leg the entries open, `ratio` times the leg's dollars (market only so far); a ratio expression is read at each time of `at` and applied to the legs' dollars then, or to the equity with `per="equity"` |
| `[exit_by(a \| b \| ...)]` | the exits that close open positions |
| `[costs(U.fees(...) + funding())]` | the fees and funding charged |

1. A step that can't come where it is written raises an error naming the order, when the chain is written.
2. Position values (`position.avg_price`, ...) are read inside `exit_by` only. In a tactic's signal or size they raise
   an error when written.

The tactics, inside `entry_by(...)`:

- `ladder(entry, size, first_below, adds=[(level, size), ...], compound=False, raise_to_min=False)`: on a bar where `entry` is true, a
  first bid of `size` times the starting capital (times the equity at the decision with `compound=True)`,
  `first_below` under the close (a number or an expression), moved at each decision where `entry` holds and cancelled
  at the first where it does not (no `active=`: only spellings that keep the reference
  executions), then adds at each level from the first
  fill's price, each its multiple of the first buy. With rules' `rank_by`, first bids are placed only for the free
  places, on the symbols of the highest rank first, and a resting first bid holds its place.
- `market(side * FixedRisk(...))`, `market(side * InverseVolatility(...))` or `market(side * FixedLeverage(...))`: the
  side (+1 long, -1 short, 0 for no new target) times the sizing is the target. Trades the gap between the target and
  the position at the market. FixedLeverage is Qubx's FixedLeverageSizer: side x leverage x equity / price. With
  `FixedLeverage(leverage, hold_qty=True)` a position keeps its quantity to its exit: a signal on the side already held
  sets no target, except at a decision where an exit's `when` holds (the signal's target replaces the exit there).
- `limit(Stagger(books, leverage, ...))`: one limit order per decision towards the books' target.

The exits, joined with `|` inside `exit_by(...)`:

- `take(price)`, or `take([price, ...])` by number of adds for a ladder: a resting order filled as maker. A ladder's
  take over `position.avg_price` times numbers rests until filled; times multiples that vary by bar and symbol or read
  `position.age` it is placed again at each decision ("Ladder take re-priced from the bar, the symbol and the
  position's age"). A take at a price of the market data (e.g. `close + 0.5 * atr`) is placed again at each decision,
  at that decision's price.
- `stop(price)`: a stop order, filled at its price.
- `after("5d", part=1.0)`: sells at the close once the position is that old. With market, an entry of the symbol at
  that decision replaces the close (one order to its target) and the position's age restarts at it
  (tests/test_market.py TestMarketExits).
- `when(condition, block=None)`: sells at the close where the condition holds; checked only at some times with
  `& schedule(...)`, e.g. `when(cond & schedule("1h -1s"))` at each hour's last bar. New positions stay blocked for `block` after it held, the decision where it held included. With no `block`,
  a new position may open at that decision. With market, the condition may compare an expression with the open price:
  `when(close >= 1.3 * position.open_price)` (also `>`, `<=`, `<`, the factor a number), the open price being the
  price of the fill that opened the position, or of the entry that replaced an exit.
- `by_side(long=..., short=...)`: exits for each side. Market reads one stop and one take per side here.

The costs, added with `+` inside `costs(...)`: `U.fees(maker=..., taker=...)` (a set method; a set over more than one exchange, quote or market type raises), `funding()`: each payment charged on the position at the quote standing at its time, also between a bar's updates on bars longer than the payments' spacing, as Qubx charges it at the position's last update price (tests/test_funding_between_updates.py).

The entry decisions' times, `at(...)`:

- A time just after a bar's open (before its first update, 5 s by default): the decision runs after the bar's funding
  records up to that time and before its first update, where Qubx's schedule fires. It reads the bar before, the last
  one finished, and trades at its quote. E.g. `at("00:00:01", "08:00:01", "16:00:01")` on 1h bars enters after each
  funding settlement.
- A time at a bar's last second: that bar's own decision.
- Exits keep deciding at every bar's last second. Other times raise an error.

## Examples (made up)

A moving-average crossing on the top 20, sized by a fixed risk with a stop per side:

```python
from jet import FixedRisk, MarketCap, by_side, costs, entry_by, exchanges, exit_by, funding, iff, market, perps
from jet import position, stop, ta, top

U = exchanges.perps("BINANCE.UM")
top20 = perps("BINANCE.UM") >> top(20, by=MarketCap(stamps=7), every="1d at 00:00:30")
close = top20.close
fast, slow = ta.ema(close, 360), ta.ema(close, 2880)
above, was_above = fast > slow, fast.lag("1m") > slow.lag("1m")
cross = iff(above & ~was_above, 1, iff(~above & was_above, -1))   # - NaN elsewhere: no signal (0 would close)

crossing = (
    top20
    >> entry_by(market(cross * FixedRisk(0.01, per_symbol=True)))
    >> exit_by(by_side(long=stop(position.open_price - 0.03 * close), short=stop(position.open_price + 0.03 * close)))
    >> costs(U.fees(maker=0.0002, taker=0.0005) + funding())
)
```

A ladder buying an oversold RSI, with takes by number of adds and a time exit:

```python
from jet import after, exchanges, ladder, take

universe = exchanges.perps("BINANCE.UM")[["BTCUSDT", "ETHUSDT", "SOLUSDT"]]
oversold = ta.rsi(universe.close, 14) < 25
rsi_ladder = (
    universe
    >> entry_by(ladder(oversold, size=0.005, first_below=0.002, adds=[(-0.03, 1.0), (-0.06, 2.0)]))
    >> rules(max_positions=3)
    >> exit_by(take([position.avg_price * x for x in (1.008, 1.01, 1.012)]) | after("3d"))
    >> costs(U.fees(maker=0.0002, taker=0.0005))
)
```

Staggered books on one symbol's data, one limit order per decision:

```python
from jet import Stagger, limit

books = entry_by(limit(Stagger(books=3, leverage=signal, flat_within=0.05, of_lag="3h", max_leverage=2.0))) >> costs(
    U.fees(maker=0.0002, taker=0.0002)
)
```

## Variants and reading a chain

1. `chain.replace(size=0.004)` replaces an argument of the one step or tactic that has it, e.g. `replace(max_positions=5)`,
   `replace(target=cross * InverseVolatility(0.15))`. `chain.replace(top=top(...))` or `replace(ladder=ladder(...))` replaces
   a step or the tactic by its name. An argument two of them have raises an error asking for the name.
2. The steps not changed are the same objects, so a variant and its chain share their values: run together, an
   indicator they both read is computed once.
3. `chain.top`, `chain.ladder`, `chain.size`: a step or the tactic by its name, or an argument of the one that has it.
4. `chain.entries`: where a ladder's entry condition may open a position, a symbol in the universe outside the `block`
   time of a `when`. For sizes that read past entries, e.g. `Buckets(..., among=chain.entries, ...)`.

```python
rsi = ta.rsi(universe.close, 14)
deeper = rsi_ladder.replace(size=rsi_ladder.size * Buckets(rsi, among=rsi_ladder.entries, over="60d", at=(0.5,), values=(1.5, 1.0)))
runs = simulate(data, base=rsi_ladder, deeper=deeper, start="2023-01-02", capital=100_000, warmup="1d")
runs.tearsheet()  # - and runs.monthly_returns_table(), runs.pnl_by_symbols(), runs.to_qubx(), runs["base"].fills
```

## Planned: several market types together (first version agreed, not built)

The 2026-12-09 sets replace this section's `venue(...)` and `.of(...)`: legs are rows of `B + H` with Instrument fields
(`U.market_type`, `U.base`), grouped with `groupby("base")` (phase 2).

Built for case 8 (2026-12-12):

- Data over several exchanges: `load(universe=B + H, ...)` reads each exchange's bars, funding and fields into one
  MarketData. Its rows are named "EXCHANGE:SYMBOL" when they span several exchanges, as Qubx's portfolio log names
  them; data over one exchange keeps plain symbols. Each row's Instrument comes from its own
  exchange (`MarketData.exchanges`), a set holds only its own exchange's rows, and `U["HYPERLIQUID.F:BTCUSDC"]` or
  `U["BTCUSDC"]` picks a row (tests/test_venues.py).
- `U.bid_price`, `U.ask_price` (canvas E35): the store's `quote` table, `load(..., fields=("bid_price", "ask_price"))`. A
  1-minute row stamped t is the quote at t; an hourly row stamped T is the hour's last 1-minute quote.
- Fees per set: `costs(B.fees(...) + H.fees(...) + funding())`, each row charged its set's rates; one `fees(...)` still
  charges every row (Costs.rates).
- Accounts per exchange: `SimulationSettings(capital={"BINANCE.UM": 50_000, "HYPERLIQUID.F": 50_000},
  transfers=dict(every="1h", imbalance=0.3, min_amount=15))`: each row's fees and funding go to
  its exchange's account, the equity is their sum, and on the hour the richer account moves min(richest - mean,
  mean - poorest) to the poorer when they are `imbalance` or more apart (as the reference's Qubx backtest does), before the
  bar's funding. `run.transfers` lists them.
- Fields at a finer timeframe: `load(..., fields=("bid_price", "ask_price"), fields_timeframe="1m")` puts
  them on their own grid (MarketData.fine). Values over them stay on the minute rows; `x.at("1h")` brings them to the
  bars, as of each hour (through the row stamped one minute before). Read on the bars directly, they raise.
- `U.funding_interval_hours`: the hours the last funding payment was paid for (the store's column), held as
  `funding_rate`.
- `pairs(side=, enter=, leave=, size=FixedLeverage(...), execution="future_spread")` with
  `entry_by(...) >> rules(max_positions=, rank_by=, unique_legs=True)` and `at(..., after="open")` (canvas E36): jet.execution.Pairs, jet.engine.pairs. Not maker-taker: both legs fill at the
  decision as the reference's Qubx backtest fills them.
- A storage per data type: `load(..., storages={"funding_payment": "<storage URI>"})`, read instead
  of `storage` for that type, its tables kept apart in the cache; a key's timeframe as jet or Qubx writes it.
- `to_qubx` over several exchanges: columns "<exchange>:<symbol>_...", each row's instrument, commissions and
  executions from its own exchange (tests/test_venues.py TestQubxSessionOverExchanges).
- The portfolio log of `to_qubx()`, `tearsheet()` and a Result's figures: a row every 5 minutes (Qubx simulate's log)
  on bars up to 5 minutes, one row per bar on longer bars, ending with the state after the last bar; `freq=` sets
  another. Check, case 1 (101 stocks, daily, 2005-2026): the 5-minute log has 2,290,464 rows x 1,010 columns (18.5 GB,
  about 41 GB at peak; tearsheet 25.5 s to build it plus 67.9 s in Qubx's metrics); one row per day has 7,954 rows,
  tearsheet 4.2 s, 1.06 GB at peak. Same gain (167,854.31, the run's final equity), CAGR 4.6251 % vs 4.6257 %, Sharpe
  0.7180 vs 0.7178; max drawdown 11.37 % vs 13.10 %, as rows a day apart miss the marks inside a day.
- A set over the store's listing (`perps(...)`) answers `.exchange`, `.market_type`, `.base`, `.quote`, `.symbol` with
  each row's Instrument field, as other sets do. Text fields compare and join row by row:
  `B[B.symbol == B.base + B.quote]` keeps the rows whose symbol is base plus quote (on Hyperliquid it drops the
  dex-prefixed markets such as XYZ-STXUSDC). A string literal in an expression is still read as a length of time
  (`Expr.wrap`), so compare a field with another field, not with "BTC".

## Notebook setup: `%jet`

`import jet` then `%jet` in a notebook: Qubx's notebook setup first (its imports and
the plots' theme, dark as `%qubxd`, or light with `%jet light`; Qubx's logo is not shown), then every name in `jet.__all__` put in the notebook,
so jet's `simulate` and `ta` replace Qubx's, then `jet.logo()`. The magic is registered when jet is imported under
IPython (`jet.notebook.JetMagics`); a script that does not load IPython does not load it for jet
(tests/test_notebook.py).

## Fields by name, from the data

jet keeps no list of field names. A name read off a set (`U.<name>`) is, in this order: `time` or `age` of the run; a
field of the row's Qubx Instrument (Instrument's dataclass fields, read at run time: times as ns, enums by name); else
a column of the data, resolved when the expression is evaluated: a column of a store table `load(fields=...)` read,
a bar column (open, high, low, close, volume, quote_volume, ...), or the funding / caps fields `funding=True` and
`caps=True` read. A name the data lacks raises then, saying how to read it.

`load(fields=(...))` takes names as the store names its columns (`open_interest`, `bid_price`, `ask_price`): for each,
the loader lists the store's tables for one row (Qubx's `get_data_types`), reads each over the period's last day at
the fields' timeframe, and reads the field from the one table holding a column of that name; a name no table holds,
or several do, raises naming the tables and their columns; `"table.column"` names the table of a column several
hold (`fields=("quote.bid_price", "quote.ask_price")`; the fields are still `bid_price`, `ask_price`). The preprocessed spread files and their names are gone:
`pairs(execution="future_spread")` reads the rows' one-minute `bid_price` and `ask_price`. `Loader` is a plain class
(tests/test_loading.py TestTableFields, tests/test_sets.py).

A store table's row is stamped at its bar's open and covers the whole bar (the 1d `funding_rate` of 2024-03-01 is
the day's last value, the one of 23:00). A decision inside a bar reads the bar before's row, the last one finished; a
decision just after the open (BeforeOpenView) reads it too. `expr(data)` (and `x.ic(...)(data)`) reads every bar
whole, its close being the bar's close, and shows the row on its own bar (Dmitry, 2026-12-19, so that a field and the
close of one bar are of the same day; before, expr(data) showed the bar before's row and an IC paired it with the
next return, one day later than the factors code's screen). Runs are unchanged: parity the same
(tests/test_feature_tables.py).

One strategy holding each asset on several legs, of any market type Qubx's lookup has (SPOT, MARGIN, SWAP, FUTURE,
...), e.g. long spot and short perp. The names are proposals.

```python
spot, perp = venue("BINANCE", "SPOT"), venue("BINANCE.UM", "SWAP")   # - perps("BINANCE.UM") is venue(..., "SWAP")
basis = close.of(perp) / close.of(spot) - 1                          # - an expression reads one leg with .of(...)

carry = (
    (spot & perp) >> top(20, by=MarketCap(stamps=7))                 # - ranks assets, trades each on both legs
    >> entry_by(market(iff(basis > 0.002, 1, 0) * legs({spot: +1, perp: -1}) * FixedRisk(0.01)))
    >> exit_by(when(basis < 0.0005) | after("14d"))
    >> costs(U.fees(maker=0.0001, taker=0.0001, on=spot) + U.fees(maker=0.0002, taker=0.0005, on=perp) + funding())
)
```

What it needs:

1. A row of the data is a Qubx Instrument from Qubx's lookup, one per leg of each asset. What the engine does on a row
   comes from the Instrument's fields: `market_type`, `contract_size`, `inverse`, `expiry`, `margin_tradable`,
   `calendar`, and the tick, lot and minimum sizes. `venue(exchange, market_type)` only says which Instruments to look
   up. Today a row is a symbol on one exchange and market type, and the loader keeps only the Instrument's tick, lot and
   minimum sizes.
2. Fees per leg in the engine. Today one maker / taker pair covers every row. Funding is already per row, from its
   records, and rows without funding records pay none.
3. `legs(...)`: the target split into a signed weight per leg. Market trades each leg as its own row.
4. The Qubx session (`jet.metrics.QubxSession`) per row's exchange and market type.
5. The check against Qubx: its `simulate` takes instruments by exchange and commissions per exchange.
6. Dated futures need a roll at the Instrument's `expiry`. Options need more than bars, and are not in the first
   version.

To check against a Qubx run when built: a spot sale below zero (the account keeps a spot holding as the asset's
balance; the Instrument has `margin_tradable`).

## Extending

What an extension is depends on what it reads:

1. Market data only (features, model predictions, regime labels, cut-offs refitted over time): a new expression.
2. The strategy's own positions (an order type, an exit, a sizer reading equity): a tactic or a risk block with its numba
   module. A tactic is a `jet.execution.Tactic` subclass, held by `entry_by`: it sets `called` (its name in a chain)
   and gives its expressions, its rules for the engine and its empty state.
3. Trained on the strategy's own trades: two runs, the first simulated, a model fitted on its trades, the second
   simulated with the model as a condition. Not built yet.

## Internal

`jet.slots.Slots` is the form the engine reads: universe, execution (the tactic), risk, rules and costs. A chain
makes it (`chain.slots`). It is not exported, and the engine's tests build it by hand only to check that a chain gives
it.
