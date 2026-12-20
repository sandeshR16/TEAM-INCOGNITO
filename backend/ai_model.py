"""
Server-side AI helpers for the organ-on-chip backend.

Provides:
  - `IsolationForest`  — anomaly detection (pure Python, no sklearn needed at runtime)
  - `RandomForestClassifier` — fault identification
  - `ModelCache`       — trains once per process and reuses the result

These are lightweight Python re-implementations that mirror the
JavaScript ML models in Virtual Organ-on-Chip.html.  They intentionally
keep the same hyper-parameters (100 trees, psi = 256 for the forest;
60 trees, depth 9 for the classifier) so the two environments agree.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from simulation import Simulation, SimParams, TISSUES

# ---------------------------------------------------------------------------
# Constants shared with the JS model
# ---------------------------------------------------------------------------
FEAT_NAMES = [
    "ratio",   "rsd",   "T",   "dT",
    "pH",      "dpH",   "DO",  "dDO",
    "P",       "eff",
]

CLASSES = [
    "normal", "lactate", "overgrowth",
    "o2drop", "o2high",  "occlusion",
    "heater", "bubbles",
]


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def _c_fn(n: int) -> float:
    """Expected path length in a random BST with n elements."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n


def _quant(arr: List[float], q: float) -> float:
    s = sorted(arr)
    idx = max(0, min(len(s) - 1, int(q * (len(s) - 1))))
    return s[idx]


def _regress(arr: List[float], n: int) -> float:
    """Slope of a least-squares fit to the last `n` points."""
    if len(arr) < n:
        return 0.0
    sx = sy = sxy = sxx = 0.0
    for i in range(n):
        y = arr[len(arr) - n + i]
        sx += i
        sy += y
        sxy += i * y
        sxx += i * i
    denom = n * sxx - sx * sx
    return (n * sxy - sx * sy) / denom if denom else 0.0


# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------
class _IsoNode:
    __slots__ = ("size", "feat", "split", "left", "right")

    def __init__(
        self,
        size: int,
        feat: Optional[int] = None,
        split: Optional[float] = None,
        left: Optional["_IsoNode"] = None,
        right: Optional["_IsoNode"] = None,
    ):
        self.size = size
        self.feat = feat
        self.split = split
        self.left = left
        self.right = right


def _build_tree(rows: List[List[float]], max_depth: int, depth: int, rng: random.Random) -> _IsoNode:
    if depth >= max_depth or len(rows) <= 1:
        return _IsoNode(size=len(rows))
    d = len(rows[0])
    for _ in range(d * 2):
        f = rng.randrange(d)
        mn = min(x[f] for x in rows)
        mx = max(x[f] for x in rows)
        if mx - mn < 1e-9:
            continue
        sp = mn + rng.random() * (mx - mn)
        left = [x for x in rows if x[f] < sp]
        right = [x for x in rows if x[f] >= sp]
        return _IsoNode(
            size=len(rows), feat=f, split=sp,
            left=_build_tree(left, max_depth, depth + 1, rng),
            right=_build_tree(right, max_depth, depth + 1, rng),
        )
    return _IsoNode(size=len(rows))


def _path_length(x: List[float], node: _IsoNode, depth: int) -> float:
    if node.feat is None:
        return depth + _c_fn(node.size)
    child = node.left if x[node.feat] < node.split else node.right
    return _path_length(x, child, depth + 1)


class IsolationForest:
    def __init__(self, n_trees: int = 100, psi: int = 256, seed: int = 42):
        self._n_trees = n_trees
        self._psi = psi
        self._rng = random.Random(seed)
        self._trees: List[_IsoNode] = []
        self._psi_eff = psi

    def fit(self, data: List[List[float]]) -> "IsolationForest":
        n = len(data)
        self._psi_eff = min(self._psi, n)
        hl = math.ceil(math.log2(self._psi_eff))
        self._trees = []
        for _ in range(self._n_trees):
            sample = [data[self._rng.randrange(n)] for _ in range(self._psi_eff)]
            self._trees.append(_build_tree(sample, hl, 0, self._rng))
        return self

    def score(self, x: List[float]) -> float:
        """Anomaly score in [0, 1]; values close to 1 are anomalies."""
        avg = sum(_path_length(x, t, 0) for t in self._trees) / len(self._trees)
        return math.pow(2.0, -avg / _c_fn(self._psi_eff))


# ---------------------------------------------------------------------------
# Random Forest classifier
# ---------------------------------------------------------------------------
@dataclass
class _RFNode:
    probs: Optional[List[float]] = None   # leaf
    feat: Optional[int] = None
    thresh: Optional[float] = None
    left: Optional["_RFNode"] = None
    right: Optional["_RFNode"] = None


def _gini(counts: List[int], total: int) -> float:
    if total == 0:
        return 0.0
    return 1.0 - sum((c / total) ** 2 for c in counts)


def _build_rf_tree(
    X: List[List[float]],
    y: List[int],
    rows: List[int],
    n_classes: int,
    max_depth: int,
    depth: int,
    mtry: int,
    rng: random.Random,
) -> _RFNode:
    counts = [0] * n_classes
    for i in rows:
        counts[y[i]] += 1
    probs = [c / len(rows) for c in counts]

    if depth >= max_depth or len(rows) < 6 or max(counts) == len(rows):
        return _RFNode(probs=probs)

    best_gain = 0.0
    best_feat: Optional[int] = None
    best_thresh: Optional[float] = None
    base_g = _gini(counts, len(rows)) * len(rows)

    for _ in range(mtry):
        f = rng.randrange(len(X[0]))
        for _ in range(8):
            th = X[rows[rng.randrange(len(rows))]][f]
            cl = [0] * n_classes
            cr = [0] * n_classes
            nl = 0
            for i in rows:
                if X[i][f] < th:
                    cl[y[i]] += 1
                    nl += 1
                else:
                    cr[y[i]] += 1
            nr = len(rows) - nl
            if nl < 2 or nr < 2:
                continue
            g = _gini(cl, nl) * nl + _gini(cr, nr) * nr
            if base_g - g > best_gain:
                best_gain = base_g - g
                best_feat = f
                best_thresh = th

    if best_feat is None:
        return _RFNode(probs=probs)

    left_rows = [i for i in rows if X[i][best_feat] < best_thresh]
    right_rows = [i for i in rows if X[i][best_feat] >= best_thresh]
    return _RFNode(
        feat=best_feat, thresh=best_thresh,
        left=_build_rf_tree(X, y, left_rows, n_classes, max_depth, depth + 1, mtry, rng),
        right=_build_rf_tree(X, y, right_rows, n_classes, max_depth, depth + 1, mtry, rng),
    )


class RandomForestClassifier:
    def __init__(self, n_trees: int = 60, max_depth: int = 9, mtry: int = 5, seed: int = 42):
        self._n_trees = n_trees
        self._max_depth = max_depth
        self._mtry = mtry
        self._rng = random.Random(seed)
        self._trees: List[_RFNode] = []
        self._n_classes = 0

    def fit(self, X: List[List[float]], y: List[int]) -> "RandomForestClassifier":
        self._n_classes = max(y) + 1
        n = len(X)
        for _ in range(self._n_trees):
            bootstrap = [self._rng.randrange(n) for _ in range(n)]
            self._trees.append(
                _build_rf_tree(X, y, bootstrap, self._n_classes, self._max_depth, 0, self._mtry, self._rng)
            )
        return self

    def predict_proba(self, x: List[float]) -> List[float]:
        probs = [0.0] * self._n_classes
        for tree in self._trees:
            node = tree
            while node.probs is None:
                node = node.left if x[node.feat] < node.thresh else node.right
            for i, p in enumerate(node.probs):
                probs[i] += p
        return [p / len(self._trees) for p in probs]

    def predict(self, x: List[float]) -> int:
        p = self.predict_proba(x)
        return p.index(max(p))


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def extract_features(
    h_q: List[float],
    h_T: List[float],
    h_pH: List[float],
    h_DO: List[float],
    h_P: List[float],
    cmd: float,
    base: float,
) -> Optional[List[float]]:
    """Return a 10-element feature vector or None if not enough history."""
    if len(h_q) < 20:
        return None
    n = len(h_q)
    ratios = [q / max(1.0, cmd) for q in h_q[-12:]]
    r3 = sum(ratios[-3:]) / min(3, len(ratios))
    m8 = sum(ratios[-8:]) / 8
    rsd = math.sqrt(sum((r - m8) ** 2 for r in ratios[-8:]) / 8)
    return [
        r3,
        rsd,
        h_T[-1],
        _regress(h_T, 15) * 15,
        h_pH[-1],
        _regress(h_pH, 15) * 15,
        h_DO[-1],
        _regress(h_DO, 15) * 15,
        h_P[-1],
        cmd / max(1.0, base),
    ]


# ---------------------------------------------------------------------------
# Training data generation
# ---------------------------------------------------------------------------
def _fault_params(cls: str, rng: random.Random, ti) -> dict:
    if cls == "lactate":
        return {"acid": 3.5 + rng.random() * 2}
    if cls == "overgrowth":
        return {"load": 1.9 + rng.random() * 0.6}
    if cls == "o2drop":
        return {"o2": 2.7 + rng.random() * 0.6}
    if cls == "o2high":
        return {"o2": 7.6 + rng.random() * 1.2}
    if cls == "occlusion":
        return {"occl": 50 + rng.random() * 30}
    if cls == "heater":
        sign = 1 if rng.random() < 0.5 else -1
        return {"heat": sign * (2.5 + rng.random() * 2.5)}
    if cls == "bubbles":
        return {"bubble": True}
    return {}


def _episode(cls: str, seed: int, ai: bool, ti) -> List[List[float]]:
    """Run one headless episode and return feature vectors sampled 25–120 s after fault."""
    rng = random.Random(seed)
    base = 46 + rng.random() * 12
    load = 0.9 + rng.random() * 0.2
    p = SimParams(base=round(base), load=load, o2=ti.o2_supply)
    sim = Simulation(tissue=ti.id, params=p, ai=ai, seed=seed + 1)
    sim.warm(60)
    # apply fault
    fp = _fault_params(cls, rng, ti)
    for k, v in fp.items():
        setattr(sim.params, k, v)
    out = []
    for s in range(1, 121):
        sim.advance(1.0)
        S = sim.state
        if s >= 25 and s % 2 == 0:
            feat = extract_features(
                S.h_q, S.h_T, S.h_pH, S.h_DO, S.h_P, S.cmd, p.base,
            )
            if feat:
                out.append(feat)
    return out


# ---------------------------------------------------------------------------
# Trained model bundle
# ---------------------------------------------------------------------------
@dataclass
class TrainedModels:
    iso: IsolationForest
    rf: RandomForestClassifier
    threshold: float
    feat_mean: List[float]
    feat_sd: List[float]
    feat_lo: List[float]
    feat_hi: List[float]
    rf_accuracy: float
    n_train: int

    def feat_z(self, features: List[float]) -> List[float]:
        return [(v - self.feat_mean[i]) / max(1e-6, self.feat_sd[i])
                for i, v in enumerate(features)]


def train(tissue: str = "liver") -> TrainedModels:
    """
    Generate synthetic training data and fit both models.
    Takes a few seconds on first call; use `ModelCache` to avoid repeating it.
    """
    ti = TISSUES.get(tissue, TISSUES["liver"])
    normal_X: List[List[float]] = []
    X: List[List[float]] = []
    y: List[int] = []

    for i in range(24):
        for feat in _episode("normal", 100 + i, i % 4 != 0, ti):
            normal_X.append(feat)
            X.append(feat)
            y.append(0)

    for c_idx, cls in enumerate(CLASSES[1:], start=1):
        for i in range(8):
            for feat in _episode(cls, 1000 * c_idx + i, i % 2 == 0, ti):
                X.append(feat)
                y.append(c_idx)

    rng_seed = random.Random(42)
    iso = IsolationForest(n_trees=100, psi=256, seed=42).fit(normal_X)
    train_scores = [iso.score(x) for x in normal_X]
    threshold = _quant(train_scores, 0.99) + 0.005

    rf = RandomForestClassifier(n_trees=60, max_depth=9, mtry=5, seed=42).fit(X, y)

    # normal-class statistics
    d = len(FEAT_NAMES)
    feat_mean, feat_sd, feat_lo, feat_hi = [], [], [], []
    for j in range(d):
        col = [x[j] for x in normal_X]
        m = sum(col) / len(col)
        sd = math.sqrt(sum((v - m) ** 2 for v in col) / len(col))
        feat_mean.append(m)
        feat_sd.append(max(1e-6, sd))
        feat_lo.append(_quant(col, 0.01))
        feat_hi.append(_quant(col, 0.99))

    # held-out evaluation
    rf_ok = rf_n = 0
    for c_idx, cls in enumerate(CLASSES):
        for i in range(3):
            for feat in _episode(cls, 90000 + c_idx * 10 + i, i != 1, ti):
                p = rf.predict_proba(feat)
                pred = p.index(max(p))
                rf_n += 1
                if pred == c_idx:
                    rf_ok += 1

    return TrainedModels(
        iso=iso,
        rf=rf,
        threshold=threshold,
        feat_mean=feat_mean,
        feat_sd=feat_sd,
        feat_lo=feat_lo,
        feat_hi=feat_hi,
        rf_accuracy=rf_ok / max(1, rf_n),
        n_train=len(X),
    )


# ---------------------------------------------------------------------------
# Process-level cache (train once per tissue type per process)
# ---------------------------------------------------------------------------
class ModelCache:
    _cache: Dict[str, TrainedModels] = {}

    @classmethod
    def get(cls, tissue: str = "liver") -> TrainedModels:
        if tissue not in cls._cache:
            cls._cache[tissue] = train(tissue)
        return cls._cache[tissue]
