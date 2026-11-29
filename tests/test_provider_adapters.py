import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from raven.qwen_client import AnthropicLLMClient, OpenAICompatibleLLMClient, QwenConfig, build_llm_client


class Response:
    def __init__(self, payload): self.payload = payload
    def raise_for_status(self): return None
    def json(self): return self.payload


def test_claude_adapter_uses_messages_contract(monkeypatch):
    seen = {}
    def post(url, **kwargs):
        seen.update(url=url, kwargs=kwargs)
        return Response({"content": [{"type": "text", "text": "claude answer"}]})
    import requests
    monkeypatch.setattr(requests, "post", post)
    client = build_llm_client(QwenConfig(provider="claude", anthropic_api_key="a-key"))
    assert isinstance(client, AnthropicLLMClient)
    assert client.complete("hello", "[memory]") == "claude answer"
    assert seen["url"].endswith("/v1/messages")
    assert seen["kwargs"]["headers"]["x-api-key"] == "a-key"


def test_codex_adapter_uses_openai_compatible_contract(monkeypatch):
    seen = {}
    def post(url, **kwargs):
        seen.update(url=url, kwargs=kwargs)
        return Response({"choices": [{"message": {"content": "codex answer"}}]})
    import requests
    monkeypatch.setattr(requests, "post", post)
    client = build_llm_client(QwenConfig(provider="codex", codex_api_key="c-key"))
    assert isinstance(client, OpenAICompatibleLLMClient)
    assert client.complete("hello", "[memory]") == "codex answer"
    assert seen["url"].endswith("/chat/completions")
    assert seen["kwargs"]["headers"]["Authorization"] == "Bearer c-key"


def test_offline_provider_never_calls_network(monkeypatch):
    import requests
    def fail(*args, **kwargs): raise AssertionError("offline provider attempted network")
    monkeypatch.setattr(requests, "post", fail)
    client = build_llm_client(QwenConfig(provider="offline", api_key="unexpected"))
    assert client.provider_name == "offline"
    assert "OFFLINE MODE" in client.complete("hello", "")
