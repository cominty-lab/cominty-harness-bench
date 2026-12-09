"""Recompute cost from a dated price list, independent of the API's own `cost.total`.
This module only recomputes a second number from a fixed, dated price table so historical 
runs stay comparable even if prices change.
"""
from __future__ import annotations

import tomllib
from pathlib import Path


class PricingError(ValueError):
    pass


def load_pricing_table(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"pricing file not found: {path}")
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def fixed_cost(cost: dict, model_name: str, table: dict) -> float:
    """USD = (input - cached - cache_write) * input_rate + cached * cached_rate
    + cache_write * cache_write_rate + output * output_rate, rates in the table
    expressed per 1M tokens. """
    rates = table.get(model_name)
    if rates is None:
        raise PricingError(f"no pricing entry for {model_name!r} in table dated {table.get('date', '?')}")

    input_tokens = cost.get("input_tokens", 0) or 0
    cached_tokens = cost.get("cached_tokens", 0) or 0
    cache_write_tokens = cost.get("cache_write_tokens", 0) or 0
    output_tokens = cost.get("output_tokens", 0) or 0
    billable_input = max(input_tokens - cached_tokens - cache_write_tokens, 0)
    cache_write_rate = rates.get("cache_write", 0)

    usd = (
        billable_input / 1_000_000 * rates["input"]
        + cached_tokens / 1_000_000 * rates["cached"]
        + cache_write_tokens / 1_000_000 * cache_write_rate
        + output_tokens / 1_000_000 * rates["output"]
    )
    return round(usd, 6)
