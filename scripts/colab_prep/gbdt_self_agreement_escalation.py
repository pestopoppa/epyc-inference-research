"""Deterministic self-agreement features and lightweight logistic stump boosting."""
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path

import numpy as np


def extract_24_self_agreement_features(samples: Sequence[dict]) -> dict[str, float]:
    n = len(samples)
    answers = [str(s.get("answer", "")) for s in samples]
    counts = sorted(Counter(answers).values(), reverse=True)
    shares = [c / n for c in counts] if n else []
    def values(key):
        return np.array([float(s.get(key) or 0) for s in samples], dtype=float)
    def stat(a, op):
        return float(op(a)) if len(a) else 0.0
    tokens, latency = values("tokens"), values("latency_ms")
    logp, minlog = values("mean_logprob"), values("min_logprob")
    lengths = np.array([len(a) for a in answers], dtype=float)
    def cv(a):
        mean = stat(a, np.mean)
        return stat(a, np.std) / abs(mean) if mean else 0.0
    tool = [json.dumps(s.get("tool_calls") or [], sort_keys=True) for s in samples]
    used = [t for t in tool if t != "[]"]
    result = {
        "n_samples": n, "majority_vote_share": shares[0] if shares else 0,
        "second_vote_share": shares[1] if len(shares) > 1 else 0,
        "vote_margin": (shares[0] - (shares[1] if len(shares) > 1 else 0)) if shares else 0,
        "vote_entropy": -sum(p * np.log(p) for p in shares),
        "unique_answer_ratio": len(counts) / n if n else 0,
        "all_agree": float(n > 0 and len(counts) == 1),
        "exact_match_pair_rate": sum(c * (c - 1) for c in counts) / (n * (n - 1)) if n > 1 else 0,
        "abstain_rate": sum(bool(s.get("abstained")) for s in samples) / n if n else 0,
        "error_rate": sum(bool(s.get("has_error")) for s in samples) / n if n else 0,
        "mean_tokens": stat(tokens, np.mean), "std_tokens": stat(tokens, np.std),
        "min_tokens": stat(tokens, np.min), "max_tokens": stat(tokens, np.max), "token_cv": cv(tokens),
        "mean_latency_ms": stat(latency, np.mean), "std_latency_ms": stat(latency, np.std),
        "max_latency_ms": stat(latency, np.max), "mean_logprob_avg": stat(logp, np.mean),
        "mean_logprob_std": stat(logp, np.std), "min_logprob_worst": stat(minlog, np.min),
        "tool_call_rate": len(used) / n if n else 0,
        "tool_agreement_rate": max(Counter(used).values()) / len(used) if used else 0,
        "length_char_cv": cv(lengths),
    }
    return {k: float(v) for k, v in result.items()}


class SelfAgreementGBDT:
    """Logistic gradient boosting; probabilities require held-out calibration assessment."""
    def __init__(self, n_estimators=50, learning_rate=0.1):
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.stumps = []
        self.feature_names = None
        self.base = 0.0

    def _array(self, X, fitting=False):
        if isinstance(X, np.ndarray):
            a = np.asarray(X, dtype=float)
        else:
            rows = list(X)
            if rows and isinstance(rows[0], dict):
                if fitting:
                    self.feature_names = sorted(rows[0])
                if self.feature_names is None:
                    raise ValueError("model was fitted without named features")
                a = np.array([[r[k] for k in self.feature_names] for r in rows], dtype=float)
            else:
                a = np.asarray(rows, dtype=float)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValueError("X must be a finite two-dimensional matrix")
        return a

    def fit(self, X, y):
        self.feature_names = None
        x = self._array(X, fitting=True)
        y = np.asarray(y, dtype=float)
        if len(x) == 0 or y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain one binary label per sample")
        self.n_features = x.shape[1]
        rate = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        self.base = float(np.log(rate / (1 - rate)))
        scores = np.full(len(y), self.base)
        self.stumps = []
        for _ in range(self.n_estimators):
            prob = 1 / (1 + np.exp(-np.clip(scores, -40, 40)))
            residual = y - prob
            best = None
            for j in range(x.shape[1]):
                unique = np.unique(x[:, j])
                for threshold in (unique[:-1] + unique[1:]) / 2:
                    left = x[:, j] <= threshold
                    lv, rv = residual[left].mean(), residual[~left].mean()
                    loss = float(np.sum((residual - np.where(left, lv, rv)) ** 2))
                    if best is None or loss < best[0]:
                        best = (loss, j, float(threshold), float(lv), float(rv))
            if best is None:
                break
            _, j, threshold, lv, rv = best
            self.stumps.append([j, threshold, lv, rv])
            scores += self.learning_rate * np.where(x[:, j] <= threshold, lv, rv)
        return self

    def predict_proba(self, X):
        x = self._array(X)
        if x.shape[1] != self.n_features:
            raise ValueError("feature count mismatch")
        scores = np.full(len(x), self.base)
        for j, threshold, lv, rv in self.stumps:
            scores += self.learning_rate * np.where(x[:, j] <= threshold, lv, rv)
        p = 1 / (1 + np.exp(-np.clip(scores, -40, 40)))
        return np.column_stack((1 - p, p))

    def save(self, path):
        Path(path).write_text(json.dumps(self.__dict__, sort_keys=True))

    @classmethod
    def load(cls, path):
        model = cls()
        model.__dict__.update(json.loads(Path(path).read_text()))
        return model
