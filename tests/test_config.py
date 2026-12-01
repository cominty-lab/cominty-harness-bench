import pytest

from bench.config import SettingsError, load_settings, model_name, resolved_agent_name


@pytest.fixture(autouse=True)
def isolate_from_real_env(monkeypatch):
    """This repo's own .env may set COMINTY_BASE_URL/MODEL/REASONING_EFFORT for real
    runs; config tests must not silently depend on whatever that happens to be."""
    for var in ("COMINTY_BASE_URL", "COMINTY_MODEL", "COMINTY_REASONING_EFFORT", "COMINTY_AGENT_NAME"):
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    s = load_settings()
    assert s.base_url == "https://ds.cominty.com"
    assert s.model == "GPT-6 Luna"
    assert s.reasoning_effort == "high"
    assert s.concurrency == 3
    assert s.subset == "smoke"
    assert s.idle_timeout_s == 90
    assert s.drain_timeout_s == 60


def test_idle_and_drain_timeout_overridable():
    s = load_settings(idle_timeout_s=30, drain_timeout_s=10)
    assert s.idle_timeout_s == 30
    assert s.drain_timeout_s == 10


def test_idle_timeout_cannot_exceed_timeout_s():
    with pytest.raises(SettingsError):
        load_settings(idle_timeout_s=120, timeout_s=100)


@pytest.mark.parametrize("field", ["idle_timeout_s", "drain_timeout_s"])
def test_idle_and_drain_timeout_must_be_positive(field):
    with pytest.raises(SettingsError):
        load_settings(**{field: 0})


def test_cli_overrides_env(monkeypatch):
    monkeypatch.setenv("COMINTY_MODEL", "Env Model")
    monkeypatch.setenv("COMINTY_REASONING_EFFORT", "xhigh")
    s = load_settings(model="CLI Model")
    assert s.model == "CLI Model"          # CLI wins over env
    assert s.reasoning_effort == "xhigh"   # env wins over default


def test_cli_beats_env(monkeypatch):
    monkeypatch.setenv("COMINTY_MODEL", "Other Model")
    assert load_settings(model="GPT-6 Luna").model == "GPT-6 Luna"
    assert load_settings().model == "Other Model"


def test_env_overrides_default(monkeypatch):
    monkeypatch.setenv("COMINTY_BASE_URL", "http://localhost:9000")
    s = load_settings()
    assert s.base_url == "http://localhost:9000"


def test_reasoning_effort_max_rejected():
    with pytest.raises(SettingsError):
        load_settings(reasoning_effort="max")


def test_reasoning_effort_invalid_rejected():
    with pytest.raises(SettingsError):
        load_settings(reasoning_effort="low")


@pytest.mark.parametrize("concurrency", [0, 1, 6, 10])
def test_concurrency_out_of_range_rejected(concurrency):
    with pytest.raises(SettingsError):
        load_settings(concurrency=concurrency)


@pytest.mark.parametrize("concurrency", [2, 3, 5])
def test_concurrency_in_range_accepted(concurrency):
    assert load_settings(concurrency=concurrency).concurrency == concurrency


def test_concurrency_bounds():
    for bad in (1, 6):
        with pytest.raises(SettingsError):
            load_settings(concurrency=bad)


def test_attempts_must_be_positive():
    with pytest.raises(SettingsError):
        load_settings(attempts=0)


def test_label_validated():
    with pytest.raises(SettingsError):
        load_settings(label="bad/label")
    with pytest.raises(SettingsError):
        load_settings(label="has space")
    assert load_settings(label="fewer-tools.v2").label == "fewer-tools.v2"


# ---- catalog display name / effort spelling (GET /agents/models) --------------

def test_model_name_high_and_xhigh():
    assert model_name(load_settings(reasoning_effort="high")) == "GPT-6 Luna (High)"
    assert model_name(load_settings(reasoning_effort="xhigh")) == "GPT-6 Luna (XHigh)"


def test_slug_alias():
    # the ticket's .env example ("gpt-6-luna") resolves to the real catalog name
    assert model_name(load_settings(model="gpt-6-luna")) == "GPT-6 Luna (High)"


def test_max_rejected():
    with pytest.raises(SettingsError):
        load_settings(reasoning_effort="max")


# ---- agent reuse ----------------------------------------------------------------

def test_agent_name_per_effort():
    # (GPT-6 Luna, high) is a known agent from exploration: reused, not re-derived
    assert resolved_agent_name(load_settings()) == "bench-luna-high"
    assert resolved_agent_name(load_settings(reasoning_effort="xhigh")) == "bench-gpt-6-luna-xhigh"


def test_agent_name_override_wins():
    s = load_settings(agent_name="my-custom-agent")
    assert resolved_agent_name(s) == "my-custom-agent"
