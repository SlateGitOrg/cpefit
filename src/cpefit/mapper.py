"""Candidate generation, features and a logistic scorer that abstains below a threshold."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .catalog import Dictionary, Product
from .normalise import AliasTable, ParsedRow, osa_distance, parse_row
from .versions import canonical_version

FEATURES = (
    "vendor_match",
    "trigram_cosine",
    "exact_model",
    "near_model",
    "sibling_conflict",
    "part_agreement",
    "version_in_dictionary",
)
EXACT = FEATURES.index("exact_model")
NEAR = FEATURES.index("near_model")
TOP_K = 10
DECIMALS = 10


@dataclass(frozen=True)
class Candidate:
    product: Product
    cosine: float
    features: tuple[float, ...]


@dataclass(frozen=True)
class Prediction:
    """The best-scoring candidate for a row before the abstain threshold is applied."""

    parsed: ParsedRow
    best: Candidate | None
    score: float
    ranked: tuple[tuple[Product, float], ...]  # candidates by score, best first
    reason: str | None  # why no mapping is possible regardless of threshold


@dataclass(frozen=True)
class Mapping:
    status: str  # "mapped" or "abstain"
    score: float
    firmware_cpe: str | None
    hardware_cpe: str | None
    hw_revision: str | None
    reason: str | None
    review: tuple[tuple[str, float], ...]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class Mapper:
    def __init__(
        self,
        dictionary: Dictionary,
        aliases: AliasTable,
        weights: np.ndarray,
        bias: float,
        threshold: float,
    ):
        self.dictionary = dictionary
        self.aliases = aliases
        self.weights = np.asarray(weights, dtype=float)
        self.bias = float(bias)
        self.threshold = float(threshold)

    # -- candidates and features -------------------------------------------------------------
    def candidates(self, parsed: ParsedRow) -> list[Candidate]:
        if parsed.vendor is None:
            return []
        vendor = parsed.vendor.key
        text = "".join(parsed.tokens)
        siblings = {p.key for p in self.dictionary.by_vendor.get(vendor, [])}
        out = []
        for product, cos in self.dictionary.top_candidates(vendor, text, TOP_K):
            key = parsed.model_key
            exact = key == product.key
            near = (
                bool(key) and len(key) == len(product.key) and osa_distance(key, product.key) == 1
            )
            conflict = bool(key) and not exact and key in siblings
            has_version = parsed.version is not None
            known = has_version and product.known_version(parsed.version) is not None
            feats = (
                parsed.vendor.match,
                cos,
                float(exact),
                float(near),
                float(conflict),
                float(has_version == (product.fw_product is not None)),
                float(known),
            )
            out.append(Candidate(product, cos, feats))
        return out

    def predict(self, text: str) -> Prediction:
        parsed = parse_row(text, self.aliases)
        cands = self.candidates(parsed)
        if not cands:
            reason = "no_vendor" if parsed.vendor is None else "no_candidates"
            return Prediction(parsed, None, 0.0, (), reason)
        probs = sigmoid(np.array([c.features for c in cands]) @ self.weights + self.bias)
        order = sorted(
            range(len(cands)),
            key=lambda i: (-float(probs[i]), -cands[i].cosine, cands[i].product.product),
        )
        ranked = tuple((cands[i].product, float(probs[i])) for i in order)
        best = cands[order[0]]
        reason = None
        if best.features[EXACT] == 0.0 and best.features[NEAR] == 0.0:
            reason = "no_model_match"  # the text names no model the dictionary lists
        elif best.product.fw_product is not None and parsed.version is None:
            reason = "no_version"
        return Prediction(parsed, best, float(probs[order[0]]), ranked, reason)

    def decide(self, pred: Prediction) -> Mapping:
        review = tuple((p.hardware_cpe, s) for p, s in pred.ranked[:3])
        if pred.best is None or pred.reason is not None:
            return Mapping("abstain", pred.score, None, None, None, pred.reason, review)
        if pred.score < self.threshold:
            return Mapping("abstain", pred.score, None, None, None, "below_threshold", review)
        product, version = pred.best.product, pred.parsed.version
        fw = None
        if product.fw_product is not None and version is not None:
            fw = product.firmware_cpe(product.known_version(version) or canonical_version(version))
        return Mapping(
            "mapped", pred.score, fw, product.hardware_cpe, pred.parsed.hw_revision, None, review
        )

    def map_text(self, text: str) -> Mapping:
        return self.decide(self.predict(text))

    def best_by_cosine(self, text: str) -> tuple[Product, str | None] | None:
        """No-abstention baseline: the candidate with the highest trigram cosine."""
        parsed = parse_row(text, self.aliases)
        if parsed.vendor is None:
            return None
        ranked = self.dictionary.top_candidates(parsed.vendor.key, "".join(parsed.tokens), TOP_K)
        if not ranked:
            return None
        product = ranked[0][0]
        version = None
        if product.fw_product is not None and parsed.version is not None:
            version = product.known_version(parsed.version) or canonical_version(parsed.version)
        return product, version

    # -- persistence --------------------------------------------------------------------------
    def to_json(self, entries: list[dict], extra: dict | None = None) -> dict:
        data = {
            "format": 1,
            "feature_names": list(FEATURES),
            "weights": [round(float(w), DECIMALS) for w in self.weights],
            "bias": round(self.bias, DECIMALS),
            "threshold": self.threshold,
            "top_k": TOP_K,
            "vendor_aliases": self.aliases.aliases,
            "dictionary": entries,
        }
        if extra:
            data.update(extra)
        return data

    @classmethod
    def from_json(cls, data: dict) -> Mapper:
        if data.get("format") != 1 or data.get("feature_names") != list(FEATURES):
            raise ValueError("model file has an unknown format or feature set")
        return cls(
            Dictionary.from_entries(data["dictionary"]),
            AliasTable(data["vendor_aliases"]),
            np.array(data["weights"]),
            data["bias"],
            data["threshold"],
        )

    @classmethod
    def load(cls, path: Path) -> Mapper:
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))


def fit_logistic(
    x: np.ndarray, y: np.ndarray, l2: float = 1e-3, lr: float = 0.5, iters: int = 3000
) -> tuple[np.ndarray, float]:
    """Full-batch gradient descent on the L2-regularised logistic loss (bias not penalised)."""
    w = np.zeros(x.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(iters):
        err = sigmoid(x @ w + b) - y
        w -= lr * (x.T @ err / n + l2 * w)
        b -= lr * float(err.mean())
    return np.round(w, DECIMALS), round(b, DECIMALS)
