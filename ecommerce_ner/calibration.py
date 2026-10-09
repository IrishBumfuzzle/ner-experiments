"""Entity-confidence calibration on gold data.

The NER confidence is a beam-search heuristic (``uncertainty.predict_with_confidence``:
beam marginal of each greedy span), not a probability. Both confidence
gating (KG bypass) and uncertainty sampling depend on it, so it is mapped to
P(span is exactly right) with a calibrator fitted on gold dev:

    pairs      each predicted entity -> (raw score, label, correct?) where
               correct = exact (start_char, end_char, label) match with the
               token-aligned gold span
    isotonic   monotone step function (sklearn IsotonicRegression), default
    platt      logistic regression on logit(raw score)
    per_label  optional separate calibrator per entity label (falls back to
               the global one for labels with < ``min_label_pairs`` pairs)
    features   a span-level classifier on ``span_features`` (beam marginal,
               beam margin / entropy, span length, token shapes, position,
               doc coverage, #entities, label one-hot, fitted per-label base
               rate): gradient-boosted trees (default) or logistic
               regression, optionally with isotonic on top. The beam
               marginal saturates at 1.0 for most spans of low-label models,
               so a 1-D map of it cannot separate them; the extra features can.

``CALIBRATOR_CHOICES`` names the three gate configurations used by the
closed loop (isotonic | per-label | features; ``calibrator_from_name``).
``tune_threshold`` picks the smallest tau whose held-out precision of
entities with calibrated score >= tau reaches a target (the KG auto-ingest
gate); ``precision_coverage`` gives the whole precision-coverage curve.
Calibrators serialise to JSON (``calibration.json`` next to a model; the
tree ensemble is stored as plain arrays, no pickle).
"""

import dataclasses
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ecommerce_ner.config import EntityTaxonomy

logger = logging.getLogger(__name__)

CALIBRATION_FILENAME = "calibration.json"


def gold_spans_for(nlp, text: str, entities: Sequence) -> set:
    """Gold (start_char, end_char, label) spans snapped to the model's tokens.

    Same contract -> expand alignment + filter_spans as the trainer, so a model
    is scored against exactly what it could have been trained on.
    """
    from spacy.util import filter_spans

    doc = nlp.make_doc(text)
    spans = []
    for ent in entities:
        if isinstance(ent, dict):
            s, e, lab = ent.get("start", ent.get("start_char")), ent.get("end", ent.get("end_char")), ent["label"]
        else:
            s, e, lab = ent[0], ent[1], ent[2]
        span = doc.char_span(int(s), int(e), label=str(lab), alignment_mode="contract")
        if span is None:
            span = doc.char_span(int(s), int(e), label=str(lab), alignment_mode="expand")
        if span is not None:
            spans.append(span)
    return {(sp.start_char, sp.end_char, sp.label_) for sp in filter_spans(spans)}


def raw_gold_spans(entities: Sequence) -> set:
    """Gold (start_char, end_char, label) spans exactly as annotated (no token snapping)."""
    out = set()
    for ent in entities:
        if isinstance(ent, dict):
            s, e, lab = ent.get("start", ent.get("start_char")), ent.get("end", ent.get("end_char")), ent["label"]
        else:
            s, e, lab = ent[0], ent[1], ent[2]
        out.add((int(s), int(e), str(lab)))
    return out


SPAN_LABELS: Tuple[str, ...] = tuple(EntityTaxonomy().all_labels)
_CONTEXT_CUES = frozenset({"for", "with", "compatible", "fits", "fit"})

SPAN_FEATURE_NAMES: Tuple[str, ...] = (
    "beam_marginal", "beam_logit", "in_beam", "doc_margin", "doc_entropy",
    "span_tokens", "span_chars_log", "frac_digit", "frac_title", "frac_upper", "frac_alpha",
    "has_inner_punct", "edge_is_stop", "prev_is_cue",
    "rel_start", "rel_end", "is_first",
    "doc_coverage", "n_entities", "doc_tokens_log", "same_label_in_doc",
    *(f"label_{lab}" for lab in SPAN_LABELS),
)


def span_features(doc, ents: Sequence[Dict[str, Any]], margin: float, entropy: float) -> np.ndarray:
    """Per-span features known at prediction time, shape (len(ents), len(SPAN_FEATURE_NAMES)).

    ``doc`` / ``ents`` / ``margin`` / ``entropy`` are one row of
    ``uncertainty.predict_with_confidence``: the beam marginal and the doc's
    beam margin / entropy, the span's length and token shapes (digits,
    Title-case, ALL-CAPS), its relative position, the doc's coverage and number
    of predicted entities, repeated labels, and the label one-hot. The fitted
    per-label base rate is appended by the calibrator itself.
    """
    words = [t for t in doc if not (t.is_punct or t.is_space)]
    n_tok = max(len(doc), 1)
    coverage = sum(1 for t in words if t.ent_type_) / len(words) if words else 0.0
    label_counts: Dict[str, int] = {}
    for e in ents:
        label_counts[e["label"]] = label_counts.get(e["label"], 0) + 1
    rows = []
    for e in ents:
        s_tok, e_tok = int(e["start_token"]), int(e["end_token"])
        toks = doc[s_tok:e_tok]
        n = max(len(toks), 1)
        score = float(e["score"])
        clipped = min(max(score, 1e-4), 1 - 1e-4)
        prev = doc[s_tok - 1].lower_ if s_tok > 0 else ""
        rows.append([
            score, math.log(clipped / (1 - clipped)), float(score > 0.0), float(margin), min(float(entropy), 3.0),
            min(len(toks), 8), math.log1p(e["end_char"] - e["start_char"]),
            sum(any(c.isdigit() for c in t.text) for t in toks) / n,
            sum(t.is_title for t in toks) / n,
            sum(t.is_upper and len(t.text) > 1 for t in toks) / n,
            sum(t.is_alpha for t in toks) / n,
            float(any(t.is_punct for t in toks)),
            float(len(toks) > 0 and (toks[0].is_stop or toks[-1].is_stop)),
            float(prev in _CONTEXT_CUES),
            s_tok / n_tok, e_tok / n_tok, float(s_tok == 0),
            coverage, min(len(ents), 12) / 12.0, math.log1p(len(doc)),
            float(label_counts[e["label"]] > 1),
            *(float(e["label"] == lab) for lab in SPAN_LABELS),
        ])
    return np.asarray(rows, float).reshape(len(ents), len(SPAN_FEATURE_NAMES))


def collect_pairs(model, gold_items: Sequence[Dict[str, Any]], beam_width: int = 4) -> Dict[str, np.ndarray]:
    """(raw score, label, correct, span features) for every entity the model predicts on gold items.

    Also returns ``doc_ids`` (index of the item each span came from) and, per
    item, ``doc_missing`` (a mandatory label was not predicted) and
    ``doc_n_spans`` so record-level gate rates can be derived.
    """
    from ecommerce_ner.uncertainty import MANDATORY_LABELS, predict_with_confidence

    texts = [g["text"] for g in gold_items]
    scores, labels, correct, feats, doc_ids, doc_missing, doc_n = [], [], [], [], [], [], []
    for i, (g, (doc, ents, margin, entropy)) in enumerate(
            zip(gold_items, predict_with_confidence(model, texts, beam_width=beam_width))):
        gold = gold_spans_for(model.nlp, g["text"], g.get("entities", []))
        found = {e["label"] for e in ents}
        doc_missing.append(any(lab not in found for lab in MANDATORY_LABELS))
        doc_n.append(len(ents))
        if ents:
            feats.append(span_features(doc, ents, margin, entropy))
        for e in ents:
            scores.append(e["score"])
            labels.append(e["label"])
            correct.append((e["start_char"], e["end_char"], e["label"]) in gold)
            doc_ids.append(i)
    return {"scores": np.asarray(scores, float), "labels": np.asarray(labels), "correct": np.asarray(correct, bool),
            "features": np.vstack(feats) if feats else np.zeros((0, len(SPAN_FEATURE_NAMES))),
            "doc_ids": np.asarray(doc_ids, int), "doc_missing": np.asarray(doc_missing, bool),
            "doc_n_spans": np.asarray(doc_n, int)}


def expected_calibration_error(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins."""
    probs, correct = np.asarray(probs, float), np.asarray(correct, float)
    if probs.size == 0:
        return 0.0
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - correct[m].mean())
    return float(ece)


def reliability_table(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> List[Dict[str, float]]:
    probs, correct = np.asarray(probs, float), np.asarray(correct, float)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append({"bin": f"{b / n_bins:.1f}-{(b + 1) / n_bins:.1f}", "n": int(m.sum()),
                         "mean_conf": round(float(probs[m].mean()), 4), "accuracy": round(float(correct[m].mean()), 4)})
    return rows


#: Default z of the gate's precision criterion (Wilson lower bound, one-sided
#: ~84%). The point estimate (z = 0) picks the first tau that clears the target
#: on ~250 dev documents and undershoots on unseen data (gate study: 5/7 models
#: below 0.9 test precision); z = 1 trades some coverage for holding the target.
DEFAULT_GATE_Z = 1.0


def wilson_lower_bound(k: np.ndarray, n: np.ndarray, z: float) -> np.ndarray:
    """Vectorised Wilson score lower bound of a binomial proportion k / n."""
    k, n = np.asarray(k, float), np.maximum(np.asarray(n, float), 1.0)
    if z <= 0:
        return k / n
    p = k / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / denom


def threshold_for_precision(probs: np.ndarray, correct: np.ndarray, target_precision: float = 0.9,
                            min_support: int = 20, z: float = 0.0) -> Dict[str, float]:
    """Smallest tau (over the probabilities rounded to 4 d.p.) whose set {probs >= tau}
    has >= ``min_support`` members and precision >= the target; tau = 1.01 if none.

    ``z > 0`` makes the criterion conservative: the Wilson lower bound of the
    set's precision (at ``z`` standard errors) must reach the target instead
    of the point estimate. ``precision`` in the result is always the point
    estimate; ``precision_lb`` the bound used.
    """
    probs, correct = np.asarray(probs, float), np.asarray(correct, bool)
    if probs.size:
        order = np.argsort(probs, kind="stable")
        s, c = probs[order], correct[order].astype(float)
        suffix = np.concatenate([np.cumsum(c[::-1])[::-1], [0.0]])
        taus = np.unique(np.round(probs, 4))
        lo = np.searchsorted(s, taus, side="left")
        count = probs.size - lo
        prec = suffix[lo] / np.maximum(count, 1)
        lb = wilson_lower_bound(suffix[lo], count, z)
        ok = np.where((count >= min_support) & (lb >= target_precision))[0]
        if ok.size:
            j = ok[0]
            return {"tau": float(taus[j]), "precision": round(float(prec[j]), 4),
                    "precision_lb": round(float(lb[j]), 4), "z": z,
                    "pass_rate": round(float(count[j] / probs.size), 4), "target_precision": target_precision}
    return {"tau": 1.01, "precision": float("nan"), "precision_lb": float("nan"), "z": z, "pass_rate": 0.0,
            "target_precision": target_precision}


def precision_coverage(probs: np.ndarray, correct: np.ndarray, targets: Sequence[float] = (0.8, 0.85, 0.9, 0.95),
                       coverages: Sequence[float] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
                       min_support: int = 20) -> Dict[str, Any]:
    """Precision-coverage curve of a confidence ranking.

    ``max_coverage``: per target precision, the largest share of spans whose
    top-ranked set (by ``probs``) still reaches it (an oracle threshold on this
    set; 0 if unreachable). ``curve``: precision of the top ``c`` share for
    each coverage ``c``. Ties are broken by position (stable sort).
    """
    probs, correct = np.asarray(probs, float), np.asarray(correct, bool)
    n = probs.size
    if n == 0:
        return {"n": 0, "max_coverage": {str(t): 0.0 for t in targets}, "curve": []}
    order = np.argsort(-probs, kind="stable")
    k = np.arange(1, n + 1)
    prec = np.cumsum(correct[order]) / k
    max_cov = {}
    for t in targets:
        ok = np.where((prec >= t) & (k >= min_support))[0]
        max_cov[str(t)] = round(float((ok.max() + 1) / n), 4) if ok.size else 0.0
    curve = [{"coverage": c, "precision": round(float(prec[max(int(round(c * n)), 1) - 1]), 4)} for c in coverages]
    return {"n": int(n), "max_coverage": max_cov, "curve": curve}


@dataclass
class _Curve:
    """A fitted 1-D map raw score -> probability (isotonic knots or Platt coefficients)."""
    method: str
    x: List[float] = field(default_factory=list)
    y: List[float] = field(default_factory=list)
    a: float = 1.0
    b: float = 0.0

    def __call__(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, float)
        if self.method == "isotonic":
            return np.interp(s, self.x, self.y) if self.x else np.full_like(s, 0.5)
        z = np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))
        return 1.0 / (1.0 + np.exp(-(self.a * z + self.b)))

    @classmethod
    def fit(cls, method: str, scores: np.ndarray, correct: np.ndarray) -> "_Curve":
        if method == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, correct.astype(float))
            return cls("isotonic", x=[float(v) for v in iso.X_thresholds_], y=[float(v) for v in iso.y_thresholds_])
        if method == "platt":
            from sklearn.linear_model import LogisticRegression
            z = np.log(np.clip(scores, 1e-4, 1 - 1e-4) / (1 - np.clip(scores, 1e-4, 1 - 1e-4)))
            if len(set(correct.tolist())) < 2:
                return cls("platt", a=0.0, b=float(np.log((correct.mean() + 1e-3) / (1 - correct.mean() + 1e-3))))
            lr = LogisticRegression(C=1e4).fit(z[:, None], correct.astype(int))
            return cls("platt", a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0]))
        raise ValueError(f"Unknown calibration method {method!r} (isotonic | platt)")


def _curve_dict(c: _Curve) -> Dict[str, Any]:
    return {"method": c.method, "x": c.x, "y": c.y, "a": c.a, "b": c.b}


@dataclass
class _FeatureModel:
    """Span-feature classifier P(span correct | features), stored as plain lists (JSON).

    ``gbm``: sklearn ``GradientBoostingClassifier`` (log loss) exported as its
    trees (children / feature / threshold / leaf value) and evaluated in numpy,
    so a saved calibrator needs no pickle. ``logreg``: standardised logistic
    regression. Both see ``SPAN_FEATURE_NAMES`` plus the fitted per-label base
    rate (smoothed accuracy of the label on the fit pairs). ``iso``: optional
    isotonic map fitted on out-of-fold predictions (grouped by document).
    """
    kind: str
    label_rates: Dict[str, float]
    prior: float
    mean: List[float] = field(default_factory=list)
    scale: List[float] = field(default_factory=list)
    coef: List[float] = field(default_factory=list)
    intercept: float = 0.0
    init_raw: float = 0.0
    learning_rate: float = 0.0
    trees: List[Dict[str, List[float]]] = field(default_factory=list)
    iso: Optional[_Curve] = None
    names: List[str] = field(default_factory=lambda: [*SPAN_FEATURE_NAMES, "label_base_rate"])

    @staticmethod
    def design(features: np.ndarray, labels: Sequence[str], label_rates: Dict[str, float], prior: float) -> np.ndarray:
        rates = np.asarray([label_rates.get(str(lab), prior) for lab in labels], float)
        return np.column_stack([np.asarray(features, float).reshape(len(rates), -1), rates])

    def raw(self, X: np.ndarray) -> np.ndarray:
        """Log-odds of the base classifier on a design matrix."""
        if self.kind == "logreg":
            return ((X - np.asarray(self.mean)) / np.asarray(self.scale)) @ np.asarray(self.coef) + self.intercept
        X32 = X.astype(np.float32)  # sklearn trees split on float32 inputs
        out = np.full(len(X), self.init_raw)
        rows = np.arange(len(X))
        for t in self.trees:
            left, right = np.asarray(t["left"], int), np.asarray(t["right"], int)
            feat, thr, val = np.asarray(t["feature"], int), np.asarray(t["threshold"]), np.asarray(t["value"])
            node = np.zeros(len(X), int)
            while True:
                inner = left[node] != -1
                if not inner.any():
                    break
                go_left = X32[rows, np.maximum(feat[node], 0)] <= thr[node]
                node = np.where(inner, np.where(go_left, left[node], right[node]), node)
            out += self.learning_rate * val[node]
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.raw(X)))
        return self.iso(p) if self.iso is not None else p

    @classmethod
    def fit(cls, kind: str, features: np.ndarray, labels: Sequence[str], correct: np.ndarray,
            groups: Optional[np.ndarray] = None, isotonic_on_top: bool = False, n_estimators: int = 150,
            random_state: int = 0) -> "_FeatureModel":
        y = np.asarray(correct, bool)
        labels = np.asarray(labels).astype(str)
        prior = float(y.mean())
        label_rates = {str(lab): float((y[labels == lab].sum() + 10 * prior) / ((labels == lab).sum() + 10))
                       for lab in np.unique(labels)}
        X = cls.design(features, labels, label_rates, prior)
        if len(set(y.tolist())) < 2:  # degenerate: constant probability
            return cls("logreg", label_rates, prior, mean=[0.0] * X.shape[1], scale=[1.0] * X.shape[1],
                       coef=[0.0] * X.shape[1], intercept=float(np.log((prior + 1e-3) / (1 - prior + 1e-3))))
        fm = cls._fit_base(kind, X, y, n_estimators, random_state, label_rates, prior)
        if isotonic_on_top:
            from sklearn.isotonic import IsotonicRegression
            from sklearn.model_selection import GroupKFold, KFold
            g = np.asarray(groups) if groups is not None else np.arange(len(y))
            n_splits = min(5, len(np.unique(g)))
            if n_splits < 2:  # too few documents for out-of-fold predictions: plain model
                logger.warning(f"isotonic_on_top skipped: {len(np.unique(g))} group(s) in the fit data (need >= 2)")
                return fm
            splitter = GroupKFold(n_splits) if groups is not None else KFold(n_splits, shuffle=True,
                                                                             random_state=random_state)
            oof = np.zeros(len(y))
            for tr, te in splitter.split(X, y, g):
                if len(set(y[tr].tolist())) < 2:
                    oof[te] = y[tr].mean()
                    continue
                sub = cls._fit_base(kind, X[tr], y[tr], n_estimators, random_state, label_rates, prior)
                oof[te] = 1.0 / (1.0 + np.exp(-sub.raw(X[te])))
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof, y.astype(float))
            fm.iso = _Curve("isotonic", x=[float(v) for v in iso.X_thresholds_], y=[float(v) for v in iso.y_thresholds_])
        return fm

    @classmethod
    def _fit_base(cls, kind, X, y, n_estimators, random_state, label_rates, prior) -> "_FeatureModel":
        if kind == "logreg":
            from sklearn.linear_model import LogisticRegression
            mean, scale = X.mean(0), X.std(0) + 1e-6
            lr = LogisticRegression(C=1.0, max_iter=3000).fit((X - mean) / scale, y.astype(int))
            return cls("logreg", label_rates, prior, mean=mean.tolist(), scale=scale.tolist(),
                       coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
        if kind == "gbm":
            from sklearn.ensemble import GradientBoostingClassifier
            gb = GradientBoostingClassifier(n_estimators=n_estimators, max_depth=3, learning_rate=0.05,
                                            min_samples_leaf=30, subsample=0.8,
                                            random_state=random_state).fit(X, y.astype(int))
            trees = []
            for est in gb.estimators_[:, 0]:
                t = est.tree_
                trees.append({"left": t.children_left.tolist(), "right": t.children_right.tolist(),
                              "feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
                              "value": t.value[:, 0, 0].tolist()})
            fm = cls("gbm", label_rates, prior, learning_rate=float(gb.learning_rate), trees=trees)
            # The intercept (log-odds of the prior) via public APIs only.
            fm.init_raw = float(np.mean(gb.decision_function(X) - fm.raw(X)))
            return fm
        raise ValueError(f"Unknown feature model {kind!r} (gbm | logreg)")

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["iso"] = _curve_dict(self.iso) if self.iso is not None else None
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "_FeatureModel":
        d = dict(d)
        iso = d.pop("iso", None)
        return cls(**d, iso=_Curve(**iso) if iso else None)


# Named calibrator choices used by the closed loop / Level-3 runner / triage.
CALIBRATOR_CHOICES: Tuple[str, ...] = ("isotonic", "per-label", "features")
DEFAULT_CALIBRATOR = "features"


def calibrator_from_name(name: str, **kwargs) -> "ConfidenceCalibrator":
    """``isotonic`` (global isotonic on the beam marginal), ``per-label``
    (one isotonic curve per label) or ``features`` (span-feature GBM)."""
    if name == "isotonic":
        return ConfidenceCalibrator("isotonic", **kwargs)
    if name == "per-label":
        return ConfidenceCalibrator("isotonic", per_label=True, **kwargs)
    if name == "features":
        return ConfidenceCalibrator("features", **kwargs)
    raise ValueError(f"Unknown calibrator {name!r}; expected one of {CALIBRATOR_CHOICES}")


class ConfidenceCalibrator:
    """Maps raw beam confidences to P(entity correct). See module docstring.

    ``method="features"`` fits a span-feature classifier (``feature_model``:
    ``gbm`` or ``logreg``) on ``span_features`` rows; it needs ``features``
    in ``fit`` / ``transform`` (``calibrate_entities`` builds them from a
    ``predict_with_confidence`` row). A global isotonic curve on the raw score
    is fitted too and used when ``transform`` is called without features.
    """

    def __init__(self, method: str = "isotonic", per_label: bool = False, min_label_pairs: int = 50,
                 feature_model: str = "gbm", isotonic_on_top: bool = False, n_estimators: int = 150,
                 random_state: int = 0):
        self.method = method
        self.per_label = per_label
        self.min_label_pairs = min_label_pairs
        self.feature_model_kind = feature_model
        self.isotonic_on_top = isotonic_on_top
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.global_curve: Optional[_Curve] = None
        self.label_curves: Dict[str, _Curve] = {}
        self.feature_model: Optional[_FeatureModel] = None
        self.report: Dict[str, Any] = {}
        self._warned_no_features = False

    @property
    def needs_features(self) -> bool:
        return self.method == "features"

    @property
    def name(self) -> str:
        """The ``CALIBRATOR_CHOICES`` name of this configuration."""
        if self.method == "features":
            return "features"
        return "per-label" if self.per_label else self.method

    def fit(self, scores: np.ndarray, correct: np.ndarray, labels: Optional[np.ndarray] = None,
            features: Optional[np.ndarray] = None, groups: Optional[np.ndarray] = None) -> "ConfidenceCalibrator":
        scores, correct = np.asarray(scores, float), np.asarray(correct, bool)
        if scores.size == 0:
            raise ValueError("No (score, correct) pairs to calibrate on.")
        self.global_curve = _Curve.fit("isotonic" if self.method == "features" else self.method, scores, correct)
        self.label_curves = {}
        self.feature_model = None
        if self.method == "features":
            if features is None or labels is None:
                raise ValueError("method='features' needs `features` (span_features rows) and `labels`.")
            self.feature_model = _FeatureModel.fit(self.feature_model_kind, features, labels, correct, groups=groups,
                                                   isotonic_on_top=self.isotonic_on_top,
                                                   n_estimators=self.n_estimators, random_state=self.random_state)
            return self
        if self.per_label and labels is not None:
            labels = np.asarray(labels)
            for lab in np.unique(labels):
                m = labels == lab
                if m.sum() >= self.min_label_pairs:
                    self.label_curves[str(lab)] = _Curve.fit(self.method, scores[m], correct[m])
        return self

    def transform(self, scores: Sequence[float], labels: Optional[Sequence[str]] = None,
                  features: Optional[np.ndarray] = None) -> np.ndarray:
        if self.global_curve is None:
            raise RuntimeError("Calibrator is not fitted.")
        scores = np.asarray(scores, float)
        if self.feature_model is not None:
            if features is not None and labels is not None:
                if scores.size == 0:
                    return np.zeros(0)
                return self.feature_model.predict(_FeatureModel.design(
                    features, labels, self.feature_model.label_rates, self.feature_model.prior))
            if not self._warned_no_features:
                logger.warning("features calibrator called without span features; using its raw-score isotonic "
                               "fallback (pass features= or use calibrate_entities).")
                self._warned_no_features = True
        out = self.global_curve(scores)
        if labels is not None and self.label_curves:
            labels = np.asarray(labels)
            for lab, curve in self.label_curves.items():
                m = labels == lab
                if m.any():
                    out[m] = curve(scores[m])
        return out

    def calibrate_entities(self, doc, ents: Sequence[Dict[str, Any]], margin: float, entropy: float) -> np.ndarray:
        """Calibrated probabilities for one ``predict_with_confidence`` row."""
        if not ents:
            return np.zeros(0)
        feats = span_features(doc, ents, margin, entropy) if self.needs_features else None
        return self.transform([e["score"] for e in ents], [e["label"] for e in ents], features=feats)

    def tune_threshold(self, scores, correct, labels=None, target_precision: float = 0.9,
                       min_support: int = 20, features: Optional[np.ndarray] = None,
                       z: float = 0.0) -> Dict[str, float]:
        """Smallest tau such that precision of {calibrated >= tau} reaches the target.

        Use held-out pairs (not the ones the calibrator was fitted on). Returns
        tau, the achieved precision and the fraction of entities that pass
        (the auto-ingest rate); tau = 1.01 (nothing passes) if unreachable.
        ``z > 0``: require the Wilson lower bound of precision to reach the
        target (see ``threshold_for_precision``).
        """
        probs = self.transform(scores, labels, features=features)
        return threshold_for_precision(probs, correct, target_precision, min_support, z=z)

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "per_label": self.per_label, "min_label_pairs": self.min_label_pairs,
                "feature_model_kind": self.feature_model_kind, "isotonic_on_top": self.isotonic_on_top,
                "n_estimators": self.n_estimators, "random_state": self.random_state,
                "global": _curve_dict(self.global_curve) if self.global_curve else None,
                "labels": {k: _curve_dict(v) for k, v in self.label_curves.items()},
                "feature_model": self.feature_model.to_dict() if self.feature_model is not None else None,
                "report": self.report}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConfidenceCalibrator":
        cal = cls(d["method"], d.get("per_label", False), d.get("min_label_pairs", 50),
                  feature_model=d.get("feature_model_kind", "gbm"), isotonic_on_top=d.get("isotonic_on_top", False),
                  n_estimators=d.get("n_estimators", 150), random_state=d.get("random_state", 0))
        cal.global_curve = _Curve(**d["global"]) if d.get("global") else None
        cal.label_curves = {k: _Curve(**v) for k, v in d.get("labels", {}).items()}
        cal.feature_model = _FeatureModel.from_dict(d["feature_model"]) if d.get("feature_model") else None
        cal.report = d.get("report", {})
        return cal

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        if path.is_dir():
            path = path / CALIBRATION_FILENAME
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ConfidenceCalibrator":
        path = Path(path)
        if path.is_dir():
            path = path / CALIBRATION_FILENAME
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def load_model_calibrator(model_dir: Union[str, Path]) -> Optional[ConfidenceCalibrator]:
    """The calibrator saved next to a model, or None."""
    path = Path(model_dir) / CALIBRATION_FILENAME
    return ConfidenceCalibrator.load(path) if path.exists() else None


def record_auto_rate(probs: np.ndarray, pairs: Dict[str, np.ndarray], tau: float,
                     judge_missing_mandatory: bool = True) -> float:
    """Share of documents the triage gate would route "auto": at least one span,
    every span >= tau and (optionally) no mandatory label missing."""
    n_docs = len(pairs["doc_n_spans"])
    if n_docs == 0:
        return 0.0
    low = np.zeros(n_docs, bool)
    np.logical_or.at(low, pairs["doc_ids"], np.asarray(probs, float) < tau)
    auto = (pairs["doc_n_spans"] > 0) & ~low
    if judge_missing_mandatory:
        auto &= ~pairs["doc_missing"]
    return round(float(auto.mean()), 4)


def evaluate_calibrator(cal: ConfidenceCalibrator, ev: Dict[str, np.ndarray], target_precision: float = 0.9,
                        min_support: int = 20, z: float = DEFAULT_GATE_Z) -> Dict[str, Any]:
    """ECE / Brier / tau / precision-coverage of a fitted calibrator on held-out pairs."""
    feats = ev.get("features") if cal.needs_features else None
    probs = cal.transform(ev["scores"], ev["labels"], features=feats)
    correct = ev["correct"]
    th = threshold_for_precision(probs, correct, target_precision, min_support, z=z)
    return {
        "n_eval_pairs": int(ev["scores"].size),
        "eval_accuracy": round(float(correct.mean()), 4) if correct.size else None,
        "ece_raw": round(expected_calibration_error(ev["scores"], correct), 4),
        "ece_calibrated": round(expected_calibration_error(probs, correct), 4),
        "brier_raw": round(float(np.mean((ev["scores"] - correct) ** 2)), 4) if correct.size else None,
        "brier_calibrated": round(float(np.mean((probs - correct) ** 2)), 4) if correct.size else None,
        "reliability_calibrated": reliability_table(probs, correct),
        "threshold": th,
        "record_auto_rate": record_auto_rate(probs, ev, th["tau"]) if "doc_n_spans" in ev else None,
        "precision_coverage": precision_coverage(probs, correct, min_support=min_support),
    }


def calibrate_model(
    model,
    fit_items: Sequence[Dict[str, Any]],
    eval_items: Optional[Sequence[Dict[str, Any]]] = None,
    method: str = "isotonic",
    per_label: bool = False,
    target_precision: float = 0.9,
    beam_width: int = 4,
    random_state: int = 42,
    calibrator: Optional[str] = None,
    pairs: Optional[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = None,
    z: float = DEFAULT_GATE_Z,
) -> ConfidenceCalibrator:
    """Fit on ``fit_items`` (gold dev) and report ECE / tau on ``eval_items``.

    Without ``eval_items`` the fit items are split 50/50 by document so tau is
    tuned on pairs the calibrator has not seen. ``calibrator`` (a
    ``CALIBRATOR_CHOICES`` name: isotonic | per-label | features) overrides
    ``method`` / ``per_label``. ``pairs`` = precomputed ``(fit, eval)``
    ``collect_pairs`` outputs (skips prediction; the items are then ignored).
    ``z``: tau needs the Wilson lower bound (z standard errors) of the held-out
    precision to reach the target; 0 = point estimate.
    """
    if pairs is None:
        if eval_items is None:
            rng = np.random.default_rng(random_state)
            idx = rng.permutation(len(fit_items))
            half = len(idx) // 2
            eval_items = [fit_items[i] for i in idx[half:]]
            fit_items = [fit_items[i] for i in idx[:half]]
        fit = collect_pairs(model, fit_items, beam_width)
        ev = collect_pairs(model, eval_items, beam_width)
    else:
        fit, ev = pairs
    cal = (calibrator_from_name(calibrator, random_state=random_state) if calibrator
           else ConfidenceCalibrator(method, per_label, random_state=random_state))
    if fit["scores"].size == 0:
        # The model predicts nothing on the fit half: constant 0.5, gate closed.
        logger.warning("calibrate_model: no predicted spans to fit on; the gate stays closed (tau = 1.01).")
        cal.global_curve = _Curve("isotonic")
        cal.report = {"calibrator": cal.name, "n_fit_pairs": 0, "n_eval_pairs": int(ev["scores"].size),
                      "ece_raw": None, "ece_calibrated": None, "brier_calibrated": None, "record_auto_rate": 0.0,
                      "threshold": {"tau": 1.01, "precision": float("nan"), "precision_lb": float("nan"), "z": z,
                                    "pass_rate": 0.0, "target_precision": target_precision}, "degenerate": True}
        return cal
    cal.fit(fit["scores"], fit["correct"], fit["labels"], features=fit.get("features"), groups=fit.get("doc_ids"))
    cal.report = {"calibrator": cal.name, "n_fit_pairs": int(fit["scores"].size),
                  **evaluate_calibrator(cal, ev, target_precision, z=z)}
    logger.info(f"calibration ({cal.name}): ECE {cal.report['ece_raw']} -> {cal.report['ece_calibrated']}, "
                f"tau={cal.report['threshold']['tau']} (span pass rate {cal.report['threshold']['pass_rate']})")
    return cal


# ---------------------------------------------------------------------------
# Gate study: compare calibrators on one model
# ---------------------------------------------------------------------------

#: name -> constructor kwargs of the configurations ``compare_calibrators`` runs
#: (the three ``CALIBRATOR_CHOICES`` plus two feature-model variants).
STUDY_CALIBRATORS: Dict[str, Dict[str, Any]] = {
    "isotonic": {"method": "isotonic"},
    "per-label": {"method": "isotonic", "per_label": True},
    "features": {"method": "features"},
    "features-gbm+iso": {"method": "features", "isotonic_on_top": True},
    "features-logreg": {"method": "features", "feature_model": "logreg"},
}


def _subset(pairs: Dict[str, np.ndarray], docs: np.ndarray) -> Dict[str, np.ndarray]:
    """``collect_pairs`` output restricted to the documents ``docs`` (re-indexed)."""
    docs = np.asarray(sorted(docs), int)
    remap = -np.ones(len(pairs["doc_n_spans"]), int)
    remap[docs] = np.arange(len(docs))
    m = remap[pairs["doc_ids"]] >= 0
    return {"scores": pairs["scores"][m], "labels": pairs["labels"][m], "correct": pairs["correct"][m],
            "features": pairs["features"][m], "doc_ids": remap[pairs["doc_ids"][m]],
            "doc_missing": pairs["doc_missing"][docs], "doc_n_spans": pairs["doc_n_spans"][docs]}


def _auc(probs: np.ndarray, correct: np.ndarray) -> Optional[float]:
    if len(set(np.asarray(correct, bool).tolist())) < 2:
        return None
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(correct, probs)), 4)


def compare_calibrators(
    dev_pairs: Dict[str, np.ndarray],
    test_pairs: Dict[str, np.ndarray],
    calibrators: Optional[Dict[str, Dict[str, Any]]] = None,
    target_precision: float = 0.9,
    n_splits: int = 5,
    random_state: int = 0,
    min_support: int = 20,
    z: float = DEFAULT_GATE_Z,
) -> Dict[str, Any]:
    """Isotonic vs per-label vs span-feature calibration of one model's confidences.

    Mirrors the closed loop's recipe: for each of ``n_splits`` random 50/50
    document splits of gold dev, fit on one half, tune tau on the other, then
    measure on gold test (never used to fit or tune): ECE, Brier, ranking AUC,
    the precision and span / record pass rates at the dev-tuned tau (does the
    gate hold its target on unseen data?), and the oracle precision-coverage
    curve. Returns per-calibrator means / SDs over splits plus the raw-score
    baseline. ``z``: precision criterion of the dev tau (see
    ``threshold_for_precision``; 0 = point estimate).
    """
    calibrators = calibrators or STUDY_CALIBRATORS
    n_dev = len(dev_pairs["doc_n_spans"])
    rng = np.random.default_rng(random_state)
    per: Dict[str, List[Dict[str, Any]]] = {name: [] for name in calibrators}
    yt = test_pairs["correct"]
    for split in range(n_splits):
        idx = rng.permutation(n_dev)
        fit, tune = _subset(dev_pairs, idx[: n_dev // 2]), _subset(dev_pairs, idx[n_dev // 2:])
        for name, kw in calibrators.items():
            cal = ConfidenceCalibrator(**kw, random_state=random_state + split)
            cal.fit(fit["scores"], fit["correct"], fit["labels"], features=fit["features"], groups=fit["doc_ids"])
            th = cal.tune_threshold(tune["scores"], tune["correct"], tune["labels"], target_precision, min_support,
                                    features=tune["features"], z=z)
            probs = cal.transform(test_pairs["scores"], test_pairs["labels"],
                                  features=test_pairs["features"] if cal.needs_features else None)
            passed = probs >= th["tau"]
            pc = precision_coverage(probs, yt, min_support=min_support)
            per[name].append({
                "ece": expected_calibration_error(probs, yt), "brier": float(np.mean((probs - yt) ** 2)),
                "auc": _auc(probs, yt), "tau": th["tau"], "reachable_on_dev": th["tau"] <= 1.0,
                "test_precision_at_tau": float(yt[passed].mean()) if passed.any() else None,
                "test_span_pass_rate": float(passed.mean()),
                "test_record_auto_rate": record_auto_rate(probs, test_pairs, th["tau"]),
                "oracle_max_coverage": pc["max_coverage"], "curve": pc["curve"],
            })

    def agg(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0}

    out: Dict[str, Any] = {
        "n_dev_pairs": int(dev_pairs["scores"].size), "n_test_pairs": int(yt.size),
        "dev_accuracy": round(float(dev_pairs["correct"].mean()), 4), "test_accuracy": round(float(yt.mean()), 4),
        "raw_saturation": round(float(np.mean(test_pairs["scores"] >= 0.99)), 4),
        "target_precision": target_precision, "n_splits": n_splits, "z": z,
        "raw": {"ece": round(expected_calibration_error(test_pairs["scores"], yt), 4),
                "brier": round(float(np.mean((test_pairs["scores"] - yt) ** 2)), 4),
                "auc": _auc(test_pairs["scores"], yt),
                "oracle_max_coverage": precision_coverage(test_pairs["scores"], yt, min_support=min_support)["max_coverage"]},
        "calibrators": {},
    }
    for name, rows in per.items():
        targets = rows[0]["oracle_max_coverage"].keys()
        out["calibrators"][name] = {
            **{k: agg([r[k] for r in rows]) for k in ("ece", "brier", "auc", "tau", "test_precision_at_tau",
                                                      "test_span_pass_rate", "test_record_auto_rate")},
            "reachable_on_dev": int(sum(r["reachable_on_dev"] for r in rows)),
            "oracle_max_coverage": {t: agg([r["oracle_max_coverage"][t] for r in rows]) for t in targets},
            "curve": [{"coverage": c["coverage"],
                       "precision": round(float(np.mean([r["curve"][i]["precision"] for r in rows])), 4)}
                      for i, c in enumerate(rows[0]["curve"])],
        }
    return out
