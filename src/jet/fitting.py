"""
Models trained on expressions: fit(features, label, model=, every=, over= | min_train=) refits a model every `every`
on rows whose label is known by then, and its predictions are an expression a chain can read; p.report(data) gives
each refit's out-of-sample scores and the models' feature importances.
"""

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from jet.expressions import Expr, Forward
from jet.lengths import Length


@dataclass
class Fitted:
    """
    What the refits of a fit gave on one data: the predictions and a record per refit.
    """

    out: np.ndarray  # - (symbols, bars) predictions
    folds: list[dict]  # - per refit: its bars, rows trained and tested, out-of-sample scores
    importances: list[np.ndarray]  # - per refit: the model's importance of each feature (NaN when it has none)
    classifier: bool  # - True when the model gave probabilities


@dataclass(eq=False)
class Fit(Expr):
    """
    Predictions of a model refitted along the bars, one model for all the rows:

      1. Refits at the decision of bar T: with `over` (rolling), from bar over - 1 (the first bar whose last `over` is
         in the data); with `min_train` (expanding), from bar min_train - 1; then every `every` bars.
      2. A refit trains a fresh copy of `model` on the (bar, symbol) rows from bar T - over + 1 (rolling) or the data's
         first bar (expanding) up to T that have every feature (each NaN outside the set it is read off) and a label
         known by T: a label reading forward values at bar t is known at t + the largest after + length; one reading a
         run's trades (run.trades.pnl) at its trade's closing bar, and not at all on a row without a trade; another
         label at t.
      3. Bars T up to the next refit get that model's prediction on their rows with every feature: a classifier's
         probability of its larger class (1 / True, from predict_proba), a regressor's predict. NaN before the first
         refit and on rows missing a feature.
    """

    features: tuple[Expr, ...]  # - the model's inputs, in its columns' order
    names: tuple[str, ...]  # - a name per feature (the dict's keys, or the repr)
    label: Expr  # - what the model learns; NaN rows do not train (a trigger: iff(s, label))
    model: Any  # - sklearn-style: fit(X, y), then predict_proba or predict; copied fresh at each refit
    every: Length  # - time between refits
    over: Length | None = None  # - rolling: the window of rows a refit trains on
    min_train: Length | None = None  # - expanding (over=None): the data a first refit waits for
    _fitted: Any = field(default=None, repr=False)  # - (key, Fitted) of the last data fitted on

    @staticmethod
    def of(features: list[Expr] | dict[str, Expr], label: Expr, model: Any, every: str, over: str | None = None, min_train: str | None = None) -> "Fit":  # fmt: skip
        """
        fit(features, label, model=, every=, over= | min_train=): `features` a list of expressions or a dict of names
        to them; `over` a rolling window, or `min_train` an expanding one from the data's start.
        """
        if (over is None) == (min_train is None):
            raise ValueError('fit(...) takes over= (a rolling window, e.g. over="360d") or min_train= (a window from the data\'s start, the first refit after it, e.g. min_train="90d")')  # fmt: skip
        names, values = (list(features), list(features.values())) if isinstance(features, dict) else ([repr(f) for f in features], list(features))  # fmt: skip
        for name, value in zip(names, values):
            if not isinstance(value, Expr):
                raise TypeError(f"fit(...): feature {name} is {type(value).__name__}, not an expression")
            if any(isinstance(n, Forward) for n in value.nodes()):
                raise ValueError(f"fit(...): feature {name} reads forward(...), a value ahead; a feature is what is known at its bar")  # fmt: skip
        return Fit(tuple(values), tuple(names), label, model, Length.of(every), Length.of(over), Length.of(min_train))

    def known(self, data: Any) -> np.ndarray:
        """
        (bars, symbols): the bar at which each row's label is known (inf: never, e.g. a row without a trade).
        """
        from jet.trades import TradeField

        ahead = max((n.bars(data.bar_ns)[1] for n in self.label.nodes() if isinstance(n, Forward)), default=0)
        known = np.broadcast_to(np.arange(data.bars, dtype=np.float64)[:, None] + ahead, (data.bars, data.n_symbols))
        for node in self.label.nodes():
            if isinstance(node, TradeField):
                known = np.maximum(known, node.known(data).T)
        return known

    def evaluate(self, data: Any) -> np.ndarray:
        return self.fitted(data).out

    def fitted(self, data: Any) -> Fitted:
        """
        The refits on `data`, made once per data and run settings: p(data), p.ic(...)(data) and p.report(data) share
        them.
        """
        from jet.evaluation import Evaluation
        from jet.runvalues import TargetCode

        key = (data.data, data.whole_bars, data.first, data.warmup) if type(data) is Evaluation else None
        if key is not None and self._fitted is not None and all(a is b or a == b for a, b in zip(self._fitted[0], key)):  # fmt: skip
            return self._fitted[1]
        if any(TargetCode._reads_run(x) for x in (*self.features, self.label)):
            raise TypeError(f"{self!r} over a value known only during the run (portfolio., position.) is not built")
        result = self.refits(data)
        if key is not None:
            self._fitted = (key, result)
        return result

    def refits(self, data: Any) -> Fitted:
        shape = (data.n_symbols, data.bars)
        # - (bars, symbols, features), rows in bar order as a run meets them
        X = np.stack([f.on_its_rows(data, np.broadcast_to(np.asarray(data.value(f), dtype=np.float64), shape)).T for f in self.features], axis=-1)  # fmt: skip
        raw = np.broadcast_to(np.asarray(data.value(self.label)), shape).T
        boolean = raw.dtype == np.bool_
        y = raw.astype(np.float64)
        known = self.known(data)
        every = self.every.bars(data.bar_ns)
        window = None if self.over is None else self.over.bars(data.bar_ns)
        start = (window if window is not None else self.min_train.bars(data.bar_ns)) - 1
        out = np.full(y.shape, np.nan)
        grid = pd.to_datetime(data.grid)
        # - the rows with every feature and a label, once, in bar order: a refit takes the slice of its window from
        # - them instead of every (bar, symbol) cell of the data, most of them outside the set
        has = np.isfinite(X).all(axis=-1)
        bars, symbols = np.nonzero(has & np.isfinite(y))
        Xv, yv, kv = X[bars, symbols], y[bars, symbols], known[bars, symbols]
        folds, importances, classifier = [], [], False
        for T in range(start, data.bars, every):
            lo = 0 if window is None else T - window + 1
            a, b = np.searchsorted(bars, lo), np.searchsorted(bars, T, side="right")
            ok = kv[a:b] <= T
            if not ok.any():
                continue
            yt = yv[a:b][ok]
            model = copy.deepcopy(self.model).fit(Xv[a:b][ok], yt.astype(bool) if boolean else yt)
            end = min(T + every, data.bars)
            rows = has[T:end]
            block = np.full(rows.shape, np.nan)
            if rows.any():
                block[rows], classifier = Fit.predicted(model, X[T:end][rows])
            out[T:end] = block
            trained = bars[a:b][ok]
            fold = {"refit": grid[T], "train_from": grid[trained[0]], "train_to": grid[trained[-1]], "rows": int(ok.sum()), "test_from": grid[T], "test_to": grid[end - 1]}  # fmt: skip
            # - scored on the rows predicted whose label the data holds (known before its end)
            scored = np.isfinite(block) & np.isfinite(y[T:end]) & (known[T:end] < data.bars)
            fold.update(Fit.scores(block[scored], y[T:end][scored], classifier, model))
            folds.append(fold)
            importances.append(Fit.importances_of(model, len(self.features)))
        return Fitted(out.T, folds, importances, classifier)

    @staticmethod
    def predicted(model: Any, X: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        A classifier's probability of its larger class (1 / True), or a regressor's prediction; and whether it is a
        classifier (it has predict_proba).
        """
        try:
            proba = model.predict_proba(X)
        except AttributeError:
            return np.asarray(model.predict(X), dtype=np.float64), False
        classes = list(model.classes_)
        if len(classes) > 2:
            raise NotImplementedError(f"fit(...) with a label of {len(classes)} classes is not built: two classes (a true / false label) or a regressor")  # fmt: skip
        if len(classes) == 1:
            # - trained on one class: the larger class is that one when it is 1 / True
            return np.full(len(X), float(bool(classes[0]))), True
        return np.asarray(proba, dtype=np.float64)[:, 1], True

    @staticmethod
    def scores(p: np.ndarray, y: np.ndarray, classifier: bool, model: Any) -> dict[str, float]:
        """
        Out-of-sample scores of predictions `p` against labels `y`. A classifier (y true where it is the larger class):
        auc (Mann-Whitney, average ranks for ties), accuracy (p > 0.5 as the larger class, as predict's argmax), log loss
        (p clipped to [eps, 1 - eps], as sklearn). A regressor: ic (Spearman) and r2 (1 - squared errors over the
        squares about y's mean). NaN without rows, or for auc without both classes.
        """
        from jet.ic import IC

        n = len(p)
        if not classifier:
            sst = float(((y - y.mean()) ** 2).sum()) if n else 0.0
            return {"test_rows": n, "ic": IC.spearman(p, y), "r2": 1.0 - float(((y - p) ** 2).sum()) / sst if sst > 0 else np.nan}  # fmt: skip
        top = max(model.classes_)
        hit = y == float(top)
        pos, neg = int(hit.sum()), int((~hit).sum())
        ranks = pd.Series(p).rank().to_numpy()
        auc = (ranks[hit].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else np.nan
        eps = np.finfo(np.float64).eps
        q = np.clip(p, eps, 1 - eps)
        return {
            "test_rows": n,
            "auc": float(auc),
            "accuracy": float(((p > 0.5) == hit).mean()) if n else np.nan,
            "log_loss": float(-(hit * np.log(q) + (~hit) * np.log(1 - q)).mean()) if n else np.nan,
        }

    @staticmethod
    def importances_of(model: Any, k: int) -> np.ndarray:
        """
        The model's importance of each of its `k` features: feature_importances_ (trees), else coef_ (linear models,
        signed); NaN when it has neither.
        """
        try:
            return np.asarray(model.feature_importances_, dtype=np.float64)
        except AttributeError:
            pass
        try:
            coef = np.ravel(np.asarray(model.coef_, dtype=np.float64))
        except AttributeError:
            return np.full(k, np.nan)
        return coef if len(coef) == k else np.full(k, np.nan)

    def report(self, data: Any) -> "FitReport":
        """
        Each refit's rows and out-of-sample scores, and the models' feature importances, on `data` as p(data) computes
        them (the same refits).
        """
        from jet.indicators import Qubx, QubxOutput, TakerImbalance
        from jet.simulation import SimulationSettings, Simulator
        from jet.slots import Slots

        ev = Simulator(data, SimulationSettings()).evaluation(Slots())
        ev.need(tuple({id(n): n for n in self.nodes() if isinstance(n, (Qubx, QubxOutput, TakerImbalance))}.values()))
        ev.whole_bars = True
        fitted = self.fitted(ev)
        folds = pd.DataFrame(fitted.folds)
        index = pd.Index(folds["refit"] if len(folds) else [], name="refit")
        importances = pd.DataFrame(fitted.importances, index=index, columns=list(self.names))
        return FitReport(folds.set_index("refit") if len(folds) else folds, importances, fitted.classifier)

    def children(self) -> tuple[Expr, ...]:
        return (*self.features, self.label)

    def __repr__(self) -> str:
        window = f"over={self.over!r}" if self.over is not None else f"min_train={self.min_train!r}"
        return f"fit({list(self.names)}, {self.label!r}, model={self.model!r}, every={self.every!r}, {window})"


@dataclass
class FitReport:
    """
    The refits of a fit on one data: `folds` one row per refit, `importances` refits x features.
    """

    folds: pd.DataFrame  # - per refit (index: its bar): train_from / _to, rows, test_from / _to, test_rows, scores
    importances: pd.DataFrame  # - refits x features: the model's feature_importances_ or coef_
    classifier: bool  # - scores are auc / accuracy / log_loss (True) or ic / r2

    def summary(self, chart: bool = True) -> pd.DataFrame:
        """
        The table of refits; with chart, the mean importance of each feature across the refits as bars.
        """
        if chart:
            self.chart()
        return self.folds

    def chart(self) -> None:
        import matplotlib.pyplot as plt

        mean = self.importances.mean()
        if mean.isna().all():
            return
        fig, ax = plt.subplots(figsize=(8, 0.35 * len(mean) + 1.0), layout="constrained")
        ax.barh(range(len(mean)), mean.to_numpy(), height=0.6)
        ax.set_yticks(range(len(mean)), list(mean.index), fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_title(f"mean importance over {len(self.importances)} refits", fontsize=9, loc="left")
        # - shown, not returned: a notebook would draw a returned figure a second time
        plt.show()

    def __repr__(self) -> str:
        return self.folds.to_string()
