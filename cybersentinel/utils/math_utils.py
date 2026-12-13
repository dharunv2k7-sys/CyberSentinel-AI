"""Pure-NumPy scalers, Isolation Forest, and evaluation metrics for CyberSentinel AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class NumpyStandardScaler:
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NumpyStandardScaler":
        arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("NumpyStandardScaler must be fitted first.")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_


@dataclass
class NumpyRobustScaler:
    center_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NumpyRobustScaler":
        arr = np.asarray(X, dtype=np.float64)
        self.center_ = np.median(arr, axis=0)
        iqr = np.percentile(arr, 75, axis=0) - np.percentile(arr, 25, axis=0)
        std_fb = np.std(arr, axis=0)
        self.scale_ = np.where(iqr > 1e-6, iqr, np.where(std_fb > 1e-6, std_fb, 1.0))
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("NumpyRobustScaler must be fitted first.")
        return (np.asarray(X, dtype=np.float64) - self.center_) / self.scale_


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + 0.5772156649) - (2.0 * (n - 1.0) / n)


@dataclass
class _IsoNode:
    is_leaf: bool
    size: int = 0
    feature: int = -1
    split: float = 0.0
    left: "_IsoNode | None" = None
    right: "_IsoNode | None" = None


def _build_tree(X: np.ndarray, h: int, max_h: int, rng: np.random.Generator) -> _IsoNode:
    n, d = X.shape
    if h >= max_h or n <= 1:
        return _IsoNode(is_leaf=True, size=n)
    for feat in rng.permutation(d):
        col = X[:, feat]
        lo, hi = float(np.min(col)), float(np.max(col))
        if hi > lo + 1e-9:
            sp = float(rng.uniform(lo, hi))
            mask = col < sp
            return _IsoNode(
                is_leaf=False,
                feature=int(feat),
                split=sp,
                left=_build_tree(X[mask], h + 1, max_h, rng),
                right=_build_tree(X[~mask], h + 1, max_h, rng),
            )
    return _IsoNode(is_leaf=True, size=n)


def _path_lengths(node: _IsoNode, X: np.ndarray, depth: int = 0) -> np.ndarray:
    n = X.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if node.is_leaf:
        return np.full(n, float(depth) + _c_factor(node.size), dtype=np.float64)
    mask = X[:, node.feature] < node.split
    out = np.empty(n, dtype=np.float64)
    if np.any(mask):
        out[mask] = _path_lengths(node.left, X[mask], depth + 1)  # type: ignore[arg-type]
    if np.any(~mask):
        out[~mask] = _path_lengths(node.right, X[~mask], depth + 1)  # type: ignore[arg-type]
    return out


@dataclass
class PureIsolationForest:
    n_estimators: int = 120
    max_samples: int = 256
    random_seed: int = 42
    trees: List[_IsoNode] = field(default_factory=list)
    sample_size_: int = 256

    def fit(self, X: np.ndarray) -> "PureIsolationForest":
        rng = np.random.default_rng(self.random_seed)
        arr = np.asarray(X, dtype=np.float64)
        n = arr.shape[0]
        self.sample_size_ = min(self.max_samples, n)
        max_h = int(np.ceil(np.log2(max(2, self.sample_size_))))
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=self.sample_size_, replace=False)
            self.trees.append(_build_tree(arr[idx], 0, max_h, rng))
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        if not self.trees:
            raise RuntimeError("PureIsolationForest must be fitted first.")
        arr = np.asarray(X, dtype=np.float64)
        depths = np.mean([_path_lengths(t, arr) for t in self.trees], axis=0)
        return np.power(2.0, -depths / max(1e-6, _c_factor(self.sample_size_)))


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos, n_neg = int(np.sum(yt == 1)), int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(-ys, kind="mergesort")
    y_sorted = yt[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    return float(np.trapezoid(np.concatenate(([0.0], tps / n_pos)), np.concatenate(([0.0], fps / n_neg))))


def average_precision_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-ys, kind="mergesort")
    y_sorted = yt[order]
    tps = np.cumsum(y_sorted == 1)
    prec = tps / np.arange(1, len(y_sorted) + 1)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(int)
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "roc_auc": round(roc_auc_score_np(yt, y_prob), 4),
        "pr_auc": round(average_precision_score_np(yt, y_prob), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
