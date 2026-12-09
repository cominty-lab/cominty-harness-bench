import pytest

pytest.importorskip("langgraph_sdk") 

from comparisons.managed_deepagent_luna.runner import _server_env


def test_server_env_carries_requested_effort():
    env = _server_env("xhigh")
    assert env["MDA_LUNA_EFFORT"] == "xhigh"


def test_server_env_preserves_existing_environment(monkeypatch):
    monkeypatch.setenv("SOME_OTHER_VAR", "kept")
    env = _server_env("high")
    assert env["SOME_OTHER_VAR"] == "kept"
    assert env["MDA_LUNA_EFFORT"] == "high"
