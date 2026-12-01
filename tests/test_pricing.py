import pytest

from bench.config import VALID_EFFORTS, load_settings, model_name
from bench.pricing import PricingError, fixed_cost, load_pricing_table

TABLE = {
    "date": "2099-01-01",
    "Fake Model (High)": {"input": 1.0, "cached": 0.1, "output": 4.0},  # USD / 1M tokens
}


def test_fixed_cost_basic():
    cost = {"input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 1_000_000}
    assert fixed_cost(cost, "Fake Model (High)", TABLE) == pytest.approx(5.0)


def test_fixed_cost_with_cache_discount():
    cost = {"input_tokens": 1_000_000, "cached_tokens": 1_000_000, "output_tokens": 0}
    # all input tokens were cached: billable input is 0, cached rate applies to the rest
    assert fixed_cost(cost, "Fake Model (High)", TABLE) == pytest.approx(0.1)


def test_fixed_cost_missing_fields_default_to_zero():
    assert fixed_cost({}, "Fake Model (High)", TABLE) == 0.0


def test_fixed_cost_unknown_model_raises():
    with pytest.raises(PricingError):
        fixed_cost({"input_tokens": 1}, "Nonexistent Model", TABLE)


def test_load_pricing_table_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pricing_table(tmp_path / "does-not-exist.toml")


def test_load_real_pricing_file_parses():
    table = load_pricing_table("pricing/2026-11.toml")
    assert "GPT-6 Luna (High)" in table
    assert "GPT-6 Luna (XHigh)" in table  # must match bench.config.EFFORT_LABELS' catalog spelling


@pytest.mark.parametrize("effort", VALID_EFFORTS)
def test_real_pricing_file_has_every_catalog_model_name(effort):
    """Regression guard: model_name()'s casing (from EFFORT_LABELS) must match the
    pricing table's keys exactly -- a prior mismatch ("Xhigh" vs "XHigh") would have
    made fixed_cost() raise PricingError for every xhigh attempt."""
    table = load_pricing_table("pricing/2026-11.toml")
    settings = load_settings(reasoning_effort=effort)
    assert model_name(settings) in table


def test_fixed_cost_against_confirmed_luna_high_rate():
    # Confirmed 2026-11-24: $0.10 in / $0.50 out per 1M tokens.
    table = load_pricing_table("pricing/2026-11.toml")
    cost = {"input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 1_000_000}
    assert fixed_cost(cost, "GPT-6 Luna (High)", table) == pytest.approx(0.60)
