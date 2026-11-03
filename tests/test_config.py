import pytest

from feedback_analyzer.config import MissingConfigError, get_anthropic_api_key


def test_returns_key_when_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  sk-test-123  ")
    assert get_anthropic_api_key() == "sk-test-123"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_raises_clear_error_when_missing_or_blank(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", value)

    with pytest.raises(MissingConfigError, match="ANTHROPIC_API_KEY"):
        get_anthropic_api_key()
