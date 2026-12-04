"""The CPE dictionary: hardware models, their firmware products and a trigram TF-IDF index."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .cpe import bind, make, parse
from .normalise import model_key
from .versions import compare_versions


@dataclass(frozen=True)
class Product:
    """One hardware model and the firmware product that runs on it (if any)."""

    vendor: str
    product: str
    key: str
    hardware_cpe: str
    fw_product: str | None
    versions: tuple[str, ...]

    def firmware_cpe(self, version: str) -> str:
        if self.fw_product is None:
            raise ValueError(f"{self.product} has no firmware product")
        return bind(make("o", self.vendor, self.fw_product, version))

    def known_version(self, version: str) -> str | None:
        """The dictionary's spelling of a version, if the dictionary lists it."""
        for v in self.versions:
            try:
                if compare_versions(v, version) == 0:
                    return v
            except ValueError:
                continue
        return None


def trigrams(text: str) -> Counter[str]:
    padded = f" {text} "
    return Counter(padded[i : i + 3] for i in range(max(len(padded) - 2, 0)))


@dataclass
class Dictionary:
    products: list[Product]
    by_vendor: dict[str, list[Product]] = field(default_factory=dict)
    idf: dict[str, float] = field(default_factory=dict)
    default_idf: float = 1.0
    _vectors: dict[tuple[str, str], tuple[dict[str, float], float]] = field(default_factory=dict)

    @classmethod
    def from_entries(cls, entries: list[dict]) -> Dictionary:
        hardware: dict[tuple[str, str], str] = {}
        firmware: dict[tuple[str, str], list[str]] = {}
        runs_on: dict[tuple[str, str], list[str]] = {}
        for entry in entries:
            wfn = parse(entry["cpe"])
            vendor, product = str(wfn["vendor"]), str(wfn["product"])
            if wfn["part"] == "h":
                hardware[(vendor, product)] = entry["cpe"]
            elif wfn["part"] == "o":
                firmware.setdefault((vendor, product), []).append(str(wfn["version"]))
                runs_on[(vendor, product)] = list(entry.get("runs_on", []))
        fw_for: dict[tuple[str, str], tuple[str, list[str]]] = {}
        for (vendor, fw_product), models in sorted(runs_on.items()):
            for model in models:
                fw_for[(vendor, model)] = (fw_product, firmware[(vendor, fw_product)])
        products = []
        for (vendor, product), cpe in sorted(hardware.items()):
            fw_product, versions = fw_for.get((vendor, product), (None, []))
            products.append(
                Product(vendor, product, model_key(product), cpe, fw_product, tuple(versions))
            )
        out = cls(products)
        for p in products:
            out.by_vendor.setdefault(p.vendor, []).append(p)
        docs = {(p.vendor, p.product): trigrams(p.key) for p in products}
        df: Counter[str] = Counter()
        for doc in docs.values():
            df.update(doc.keys())
        n = len(docs)
        out.idf = {g: math.log((1 + n) / (1 + c)) + 1.0 for g, c in df.items()}
        out.default_idf = math.log(1 + n) + 1.0
        for k, doc in docs.items():
            vec = {g: tf * out.idf[g] for g, tf in doc.items()}
            out._vectors[k] = (vec, math.sqrt(sum(x * x for x in vec.values())))
        return out

    def cosine(self, text: str, product: Product) -> float:
        """Character-trigram TF-IDF cosine between free text and a model's name."""
        q = {g: tf * self.idf.get(g, self.default_idf) for g, tf in trigrams(text).items()}
        qn = math.sqrt(sum(x * x for x in q.values()))
        vec, vn = self._vectors[(product.vendor, product.product)]
        if qn == 0 or vn == 0:
            return 0.0
        return sum(x * vec.get(g, 0.0) for g, x in q.items()) / (qn * vn)

    def top_candidates(self, vendor: str, text: str, k: int = 10) -> list[tuple[Product, float]]:
        scored = [(p, self.cosine(text, p)) for p in self.by_vendor.get(vendor, [])]
        scored.sort(key=lambda t: (-t[1], t[0].product))
        return scored[:k]
