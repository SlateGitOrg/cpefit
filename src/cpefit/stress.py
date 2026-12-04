"""Ambiguous look-alike rows injected into the calibration split.

The generated inventory only holds two kinds of unlisted product: models far from every listed
one and models one character longer, and the mapper rejects both by rule before any score is
compared with the threshold. A real inventory also holds a model that is one typo away from a
listed one but is not it (a controller the dictionary has not catalogued). Such a row looks
exactly like a typo of a real product, the mapper scores it highly, and only the abstain
threshold can keep it out. These rows are built from the validation split's own products with a
fixed seed, so the threshold is fitted against that case and no test row is involved.
"""

from __future__ import annotations

from .catalog import Dictionary, Product
from .generate import EXTRAS, Rng, _bump, _version_text

STRESS_SEED = 4242
GHOSTS_PER_MODEL = 3


def _variant(rng: Rng, product: Product, taken: set[str]) -> str | None:
    """The product's model with one digit changed to a model no listed product uses."""
    prefix, _, rest = product.product.partition("-")
    positions = [i for i, c in enumerate(rest) if c.isdigit()]
    for _ in range(12):
        i = rng.choice(positions)
        digit = str((int(rest[i]) + 1 + rng.below(8)) % 10)
        digits = rest[:i] + digit + rest[i + 1 :]
        if (prefix + digits) not in taken:
            return f"{prefix.upper()}-{digits.upper()}"
    return None


def ambiguous_ghosts(
    dictionary: Dictionary, aliases: dict[str, list[str]], products: list[Product]
) -> list[dict]:
    """Rows for models that look like a typo of each given product but are not in the dictionary.

    Each row is a dict with `asset_id`, `text` and `label`, the shape `fit.Row` is built from.
    """
    rng = Rng(STRESS_SEED)
    taken = {p.key for p in dictionary.products} | {p.product for p in dictionary.products}
    out: list[dict] = []
    for product in sorted(products, key=lambda p: (p.vendor, p.product)):
        for _ in range(GHOSTS_PER_MODEL):
            model = _variant(rng, product, taken)
            if model is None:
                continue
            parts = [rng.choice(aliases[product.vendor]), model]
            parts += [rng.choice(EXTRAS) for _ in range(rng.below(3))]
            if product.fw_product is not None:  # a version the dictionary does not list
                known = list(product.versions)
                parts.append(_version_text(rng, _bump(rng.choice(known), set(known))))
            text = " ".join(parts)
            if rng.chance(200):
                text = text.lower()
            out.append(
                {
                    "asset_id": f"S{len(out) + 1:04d}",
                    "text": text,
                    "label": {
                        "in_dictionary": "false",
                        "vendor": product.vendor,
                        "model": model,
                        "hardware_cpe": "",
                        "firmware_cpe": "",
                        "version": "",
                        "split": "validation",
                        "line": f"{product.vendor}/stress",
                        "sibling_near_collision": "false",
                        "typo": "ambiguous_ghost",
                    },
                }
            )
    return out
