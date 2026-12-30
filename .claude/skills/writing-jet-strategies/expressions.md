# jet expressions: every method and its spellings

A value is an expression over (time, symbol): a field read off a set (`U.close`), a number, an `Array`, or a method of
another value. Lengths of time are strings in Qubx's notation: `"30min"`, `"1h"`, `"7d"`, `"2w"`; on daily bars of a
session calendar ("XNAS") a day counts sessions. NaN is "no value": methods skip it as pandas does.

## Sets and fields

| Written | What |
|---|---|
| `exchanges.perps(exchange, quoted="USDT")`, `exchanges.stocks(exchange)`, `exchanges.cfd(exchange)` | instruments from Qubx's lookup, delisted ones included; `quoted=None`: any quote. Stocks the lookup lacks: `exchanges.stocks("NASDAQ", calendar="XNAS", tick_size=0.01, lot_size=1, min_size=1, min_notional=1)[symbols]`, loaded with `load(..., exchange=<the store's name>)`; CFDs the lookup lacks the same way, `exchanges.cfd("DUKASCOPY", calendar=None, tick_size=0.001, lot_size=0.01, min_size=0.01, min_notional=1)["XAUUSD"]` |
| `U["BTCUSDT"]`, `U[["BTCUSDT", "ETHUSDT"]]`, `U["HYPERLIQUID.F:BTCUSDC"]` | rows by name |
| `U[condition]` | rows where a condition holds at each bar (over Instrument fields alone: once per row) |
| `U[frame]` | dated lists: a frame of date and symbol, a series of lists by date, or a true / false frame of dates by symbols |
| `U + V` | both sets; over several exchanges the rows are "EXCHANGE:SYMBOL" |
| `U.select(n, by, join=, stay=, stay_to=, distinct=, distinct_from=0, over="60d", residual=True, after="30d", returns=, read_at="@00:01")` | the n rows chosen each day by `by`, largest first, with join / stay filters; `distinct` drops near-duplicates by return correlation, never the first `distinct_from` of the order (`distinct_from=10`: the 10 largest stay); `rule.on(data)` gives the dated set |
| `perps(venue) >> top(n, by=MarketCap(stamps=7), every="1d at 00:00:30")` | the n largest by market cap, rebuilt every n days / weeks (`"2w on SUN at 00:00"`) / months / quarters / years |
| `U.close`, `U.open`, `U.high`, `U.low`, `U.volume`, `U.quote_volume` | bars; `quote_volume` needs `load(quote_volume=True)` |
| `U.funding_rate`, `U.funding_payment`, `U.funding_interval_hours` | last rate paid (held) / rate on each payment's bar (NaN between) / hours it was paid for; `load(funding=True)` |
| `U.capitalization`, `U.total_volume` | per coin (the larger of the coins named by the row's base and by its base without the multiplier, as Qubx's lookup lists them), market cap / total volume traded, the last record stamped before the bar's decision (a record stamped Saturday 00:00 is read from then); `load(caps=True, aux=...)` |
| `U.open_interest`, `U.bid_price`, ... | a column of another store table, by its name in the store: `load(fields=("open_interest", "quote.bid_price", "quote.ask_price"))` (load finds the table; "table.column" where several tables hold the column); on a 1-minute grid with `fields_timeframe="1m"` then brought to the bars with `.at("1h")` |
| `U.base`, `U.quote`, `U.symbol`, `U.exchange`, `U.market_type`, `U.listed_at`, `U.delisted_at`, `U.tick_size`, `U.lot_size`, `U.min_size`, `U.min_notional` | the row's Qubx Instrument (times in ns: `U.time - U.listed_at >= "30d"`) |
| `U.time`, `U.age` | the bar's open time (ns); the history the row's series holds at a decision |
| `U.ohlc()`, `U.ohlc("1d").close`, `Bars("1d", "BTCUSDT").close` | whole bars for indicators over bars; bars of a longer timeframe (read from the last bar closed); one symbol's series |
| `U.ohlc("1d", tz="America/New_York+6h").close` | days from midnight to midnight on a clock (tz as `at(..., tz=)` reads it): here from 18:00 New York, 23 or 25 hours when New York changes its clock; cut from the data's bars (shorter than a day, none crossing the clock's midnight); read from the last day closed. Other timeframes with tz raise |
| `U.days_until(frame, on="date", by="symbol")` | days to the row's next date in a frame |
| `InUniverse()` | true where the symbol is in the strategy's universe |
| `Array(values, "name")` | values computed elsewhere, already on the data's bars (rows x bars, or bars for all rows) |

Any name read off a set is a field: jet keeps no list of names; a name the data lacks raises when evaluated, saying how to read it. A true / false value read off a set is false outside the
set's rows; numbers are computed on every row (in `expr(data)` NaN outside the set's rows).

## Operators

`+ - * / **`, `< <= > >= == !=`, `& | ~` (brackets around every comparison: `(a > b) & (c < d)`),
`iff(cond, a, b=nan)` (a where cond holds, b elsewhere; a NaN condition is false), `abs(x)` / `x.abs()`.
`and`, `or`, `not` raise: an expression has no truth value until a run evaluates it.

## Per value

`x.log()` (NaN for values not above 0), `x.ceil()`, `x.notna()`, `x.isna()`, `x.isin([...])`,
`x.fillna(value)` (a number or an expression), `x.clip(lower, upper)` (numbers or expressions).

## Along time, per row

| Written | What |
|---|---|
| `x.lag("1h")` | the value that long earlier (NaN before the data; on a true / false value it gives numbers) |
| `x.ret("7d")` | x / x.lag(length) - 1 (pandas' pct_change) |
| `x.diff("1d")` | x - x.lag(length) |
| `x.sum("1d")`, `x.mean("90d")`, `x.median("90d")`, `x.max("24h")`, `x.min("24h")`, `x.std("30d")`, `x.count("24h")` | over the last `over` of bars; `min_count=` values needed; std with ddof=1 |
| `x.zscore(over="30d")` | rolling z-score, `(x - x.mean("30d")) / x.std("30d")`; `min_count=` as theirs |
| `x.var("30d")`, `x.var(across="symbols")` | variance, ddof=1, as pandas; `min_count=` as std |
| `x.cov(y, over="30d")` | pandas' rolling cov (ddof=1) over the bars where both have a value; `min_count=` bars needed (default: the window's bars, as `corr(y, over=)`) |
| `x.quantile(q, over="30d")` | np.quantile's linear method over the window |
| `x.ewm(span=)`, `x.ewm(alpha=)`, `x.ewm(halflife="90d")` | exponentially weighted mean: span / alpha as pandas' adjust=False, halflife as adjust=True; `start=`, `min_count=` |
| `x.ewm(halflife="90d").std()` | pandas' ewm std (bias=False) |
| `x.ffill()` | a NaN replaced by the last value before it |
| `x.true_within("6h")` | true where x was true at this bar or up to that long before |
| `x.between_time("09:30", "16:00", tz="America/New_York")` | the value on the bars opening in that window, NaN on the others (tz None: UTC) |
| `x.corr(y, over="30d")` | Pearson's correlation per row over the window |

## Across the rows of the value's set, per bar

| Written | What |
|---|---|
| `x.rank(across="symbols", desc=False, method="average", pct=False)` | pandas' rank: 1 the smallest (desc=True: the largest); `method="dense"`, `"first"`, ...; pct=True for 0..1 |
| `x.sum / mean / median / max / min / std / count(across="symbols")` | over the rows that have a value |
| `x.quantile(q, across="symbols")` | np.quantile's linear method |
| `U.capitalization.quantile(q, across="coins")` | over every coin of the caps table, not only the rows: each coin's last record stamped before the bar's decision, counted when at most 5 days before it (also `U.total_volume`) |
| `x.corr(y, across="symbols")` | Pearson's correlation across the rows |
| `x.qcut(q, across="symbols")` | pandas' qcut(row, q, labels=False, duplicates="drop") |
| `x.winsorize(q, across="symbols")` | values clipped at their q and 1 - q quantiles |

The rows are those of the set the value is read off: `universe.close.rank(...)` ranks within the universe,
`U.close.rank(...)` within all of U. A set used as a condition (`iff(S, x)`) does not change the rows.

## Pooled over time and rows

`x.quantile((1/3, 2/3), over="30d", across="symbols", min_count=, min_period="30d")`: every row's values in the
window together; a tuple of levels gives a tuple of quantiles computed together; under `.at(...)` computed only at
the bars `.at` reads. `Buckets(x, among=, over=, at=(1/3, 2/3), values=(0.5, 1.0, 1.5))`: a value replaced by its
bucket among its own past values, recomputed each day.

## By group

| Written | What |
|---|---|
| `x.groupby("base").max()` (all, any, count, sum, mean, min, max, median) | across the rows sharing an Instrument field, given to each of them (e.g. a coin's two venues) |
| `U.groupby("base").count()` | rows per group |
| `x.groupby("hour").ewm(alpha=0.8, start=0.0)` | along time over the bars of one hour of the day |
| `x.groupby("date").max()` (max, min, sum, count) | along time, that day's bars up to the bar |

## Held at times

| Written | What |
|---|---|
| `x.at("@00:00:01")`, `x.at("1h +44min +59s")`, `x.at("1d +1min")` | taken at the schedule's times and held between; at a time inside bar k: bar k's value at its last second, else bar k - 1's; a non-number keeps the one before; `start=` before the first |
| `x.at(schedule, after="open")` | taken after its bar's first update, reading the bar's open |
| `x.at(schedule).keep_while(keep)` | true from a time where x is true, kept at the next times while `keep` holds |
| `schedule("1h -1s")` | true on the bar whose decision is the first at or after each time |

Schedules are Qubx's: `"@HH:MM:SS"` daily, `"1h +2min"` every hour at :02, cron `"30 9 * * * 6"`.

## Values known only during the run

`portfolio.equity`, `portfolio.equity.lag("7d")`, `.at(...)` over them, in a `limit(...)` target (generated as numba
code). `position.open_price`, `position.avg_price`, `position.qty`, `position.age`, `position.side` in exits.
`tranches(level, times, price, of_lag, flat_within)`: books each holding its leverage from its own time.

## Checking a value

`x(data)`: a table of bars by symbol (NaN outside the rows of the set it is read off), every bar read whole: a row of a
store table (`load(fields=...)`) is on its own bar, where a run's decision inside the bar reads the bar before's (the
row is known at its bar's close). `x(data, at="@00:00:01")`: what the decision at that time just after each bar's open
reads, a row per decision's bar.

## IC of a value (research only)

A chain whose expressions read `forward` raises; `ic` and `bins` are not expressions, they are called on data.

| Spelling | Value |
|---|---|
| `x.forward("10d")` | x 10 days later over x now, minus 1 (NaN over the last 10 days of the data) |
| `x.forward("1d", after="9d")` | from day 9 to day 10: the daily buckets of a 10-day return |
| `f.ic(r)(data)`, `f.ic([r1, r2])(data)` | IC of f against each target per symbol along time (across=None, the default); targets labelled by the length of the returns ahead they read ("1d", "1d after 1d"; a net return c.forward("1d") - fees.forward("1d") is "1d"; repr when several lengths or none), a shared label numbered "1d (2)" |
| `iff(s, f).ic(r)(data)` | only where the trigger s holds (NaN are not observations) |
| `res.summary()` along time | per (symbol, target): ic (Spearman over the symbol's bars), pearson (correlation of the values), n, t, nw_t (Newey-West, lag = forward bars - 1); chart: heatmap of ic by symbol and target |
| `f.ic(r, over="90d")` | adds `res.rolling_ic` (bars x (symbol, target)): Spearman over the last 90d at each bar; chart: a plot per symbol, a line per target |
| `f.ic(r, aggregate="mean")` | summary per target: mean ic across symbols, number of symbols (no t) |
| `f.ic(r, min_count=30)` | an IC from fewer than 30 pairs is NaN (a symbol's bars, a rolling window's bars, a bar's symbols); default 2; n still counted |
| `f.ic(r, across="symbols")` | at each bar across the set's symbols: `res.cross_sectional_ic` (bars x targets); `summary(over="30d")` per target mean, pearson (mean per-bar correlation of the values: rank IC up with pearson near or below 0 means the largest moves go against the ranking), std, ir, t, nw_t, n, pooled_ic, pooled_n; chart: mean IC by target as bars (2+ targets), per target the rolling mean as a line over the cumulative IC as an area; warns when no bar has 2 symbols |
| `res.pooled` | Spearman over all (bar, row) pairs at once, with n |
| `f.bins(r, q=10)(data)` | per bar, symbols in q bins by f (pandas qcut, 0 the lowest; a bar whose edges repeat is left out), each bin's mean of r on the bar; `summary()` per (target, bin): n, mean, std, 1 / 5 / 25 / median / 75 / 95 / 99 %, share > 0; chart: a box per bin |

## A model fitted along the bars

`p = fit(features, label, model=RandomForestClassifier(...), every="7d", over="360d")` (or `min_train="90d"`: a
window from the data's start). `features`: a list of expressions or a dict of names to them (no `forward` in them).
`label`: an expression, NaN rows do not train (a trigger: `iff(s, label)`); `close.forward("1d") > 0` (a row known 1d
after its bar), or a run's trades, `first.trades.pnl > 0` (known at the trade's exit; rows without a trade never
train). One model for all symbols, copied fresh at each refit; a refit at bar T trains on rows known by T and predicts
until the next. `p` is an expression a chain can read: a classifier's probability of the larger class (1 / True), a
regressor's prediction; NaN before the first refit. `p.report(data).summary()`: per refit train_from, train_to, rows,
test_from, test_to, test_rows and auc / accuracy / log_loss (classifier) or ic / r2 (regressor); chart of the mean
importances (`feature_importances_` or `coef_`); `.importances` refits x features. Check predictions with
`p.ic(r)(data)`. With daily decisions on hourly bars, train on the bars the decisions read:
`label = r.rank(across="symbols", pct=True).between_time("23:00", "23:00")` for `at("@00:00:01")` (otherwise every
hour trains, 24 times the rows). A full example: `demo/1.0 Examples.ipynb`, section `fit`.
