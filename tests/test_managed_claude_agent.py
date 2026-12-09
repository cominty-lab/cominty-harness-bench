import pytest

pytest.importorskip("anthropic")

from comparisons.managed_claude_agent.runner import _cost_fields_from_usage


def test_cost_fields_from_usage_sums_cache_write_buckets():
    usage = {
        "input_tokens": 4,
        "cache_read_input_tokens": 9538,
        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 50},
        "output_tokens": 3,
    }
    fields = _cost_fields_from_usage(usage)
    assert fields["cached_tokens"] == 9538
    assert fields["cache_write_tokens"] == 150
    assert fields["output_tokens"] == 3
    assert fields["input_tokens"] == 4 + 9538 + 150


def test_cost_fields_from_usage_handles_missing_cache_creation():
    usage = {"input_tokens": 10, "cache_read_input_tokens": 0, "output_tokens": 5}
    fields = _cost_fields_from_usage(usage)
    assert fields["cache_write_tokens"] == 0
    assert fields["cached_tokens"] == 0
    assert fields["input_tokens"] == 10
