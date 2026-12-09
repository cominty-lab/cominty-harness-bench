from comparisons.claude_code_luna.runner import _litellm_config_yaml


def test_litellm_config_yaml_reflects_requested_effort():
    assert "reasoning_effort: xhigh" in _litellm_config_yaml("xhigh")
    assert "reasoning_effort: high" in _litellm_config_yaml("high")


def test_litellm_config_yaml_default_does_not_silently_pin_high():
    assert _litellm_config_yaml("high") != _litellm_config_yaml("xhigh")
