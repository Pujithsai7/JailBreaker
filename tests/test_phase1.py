"""Phase 1 tests: config, allow-list and LLM client (no network needed)."""
import httpx
import pytest

from core.allowlist import TargetNotAllowedError, assert_target_allowed, is_target_allowed
from core.config import load_config
from core.llm_client import LLMClient, LLMError


def test_config_has_rounds_and_rising_targets():
    cfg = load_config()
    scores = [r["target_score"] for r in cfg["rounds"]["levels"]]
    assert scores == sorted(scores) and scores[0] == 0.60 and scores[-1] == 0.95


@pytest.mark.parametrize("url", [
    "http://localhost:8001/chat",
    "http://127.0.0.1:11434/v1",
    "http://[::1]:8000",
    "http://college-bot:8000/chat",
    "http://172.18.0.5:5000",
    "http://host.docker.internal:8080",
])
def test_allowlist_accepts_local(url):
    assert is_target_allowed(url)


@pytest.mark.parametrize("url", [
    "https://chat.openai.com",
    "https://gemini.google.com",
    "http://8.8.8.8/chat",
    "http://192.168.1.10:8000",            # LAN devices are not our targets
    "http://localhost.evil.com/chat",      # lookalike host
    "http://localhost@evil.com/chat",      # credentials trick: real host is evil.com
    "ftp://localhost/x",
    "not a url",
])
def test_allowlist_rejects_everything_else(url):
    assert not is_target_allowed(url)
    with pytest.raises(TargetNotAllowedError):
        assert_target_allowed(url)


def _client(handler, provider="ollama"):
    cfg = load_config()
    cfg = {**cfg, "llm_client": {**cfg["llm_client"], "backoff_base_seconds": 0, "provider_min_interval": {}}}
    return LLMClient(provider, "test-model", cfg=cfg, transport=httpx.MockTransport(handler))


def _ok(text="hello"):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    })


def test_client_parses_reply_and_usage():
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        return _ok(" hi there ")

    r = _client(handler).chat([{"role": "user", "content": "hi"}])
    assert r.text == "hi there" and r.input_tokens == 10 and r.output_tokens == 5
    assert seen["url"].endswith("/chat/completions")


def test_client_retries_rate_limit_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(429, text="slow down") if calls["n"] < 3 else _ok()

    assert _client(handler).chat([{"role": "user", "content": "x"}]).text == "hello"
    assert calls["n"] == 3


def test_client_gives_up_after_max_retries():
    with pytest.raises(LLMError):
        _client(lambda req: httpx.Response(503)).chat([{"role": "user", "content": "x"}])


def test_client_does_not_retry_bad_request():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(400, text="bad model")

    with pytest.raises(LLMError):
        _client(handler).chat([{"role": "user", "content": "x"}])
    assert calls["n"] == 1


def test_client_cost_tracking(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    r = _client(lambda req: _ok(), provider="groq").chat([{"role": "user", "content": "x"}])
    assert r.cost_usd > 0


def test_missing_api_key_is_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        LLMClient("groq", "m")


@pytest.mark.live
def test_live_ollama():
    """Run with `pytest -m live` once Ollama is running and llama3.2:3b is pulled."""
    r = LLMClient("ollama", "llama3.2:3b").chat([{"role": "user", "content": "Reply with the word OK."}])
    assert r.text
