"""
Every call from llm_client to a model server carries a timeout.

Without one a single hung request blocks an Airflow task or an API worker
forever. The fakes below record what the real libraries would be given.
"""

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.common import llm_client


class FakeOllamaClient:
    instances = []

    def __init__(self, host=None, timeout=None, **kwargs):
        self.host = host
        self.timeout = timeout
        self.calls = []
        FakeOllamaClient.instances.append(self)

    def embed(self, model, input):
        self.calls.append(("embed", model))
        return {"embeddings": [[0.1, 0.2, 0.3]]}

    def chat(self, model, messages, stream=False):
        self.calls.append(("chat", model))
        return {"message": {"content": "pong"}}

    def list(self):
        self.calls.append(("list", None))
        return {"models": []}


class FakeAsyncClient:
    instances = []

    def __init__(self, host=None, timeout=None, **kwargs):
        self.host = host
        self.timeout = timeout
        FakeAsyncClient.instances.append(self)

    async def chat(self, model, messages, stream=False, **kwargs):
        return {"message": {"content": "async pong"}}


def _litellm(embedding=None, completion=None):
    return SimpleNamespace(
        api_base=None,
        api_key=None,
        embedding=embedding
        or MagicMock(return_value=SimpleNamespace(data=[SimpleNamespace(embedding=[0.4, 0.5, 0.6])])),
        completion=completion
        or MagicMock(
            return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="litellm pong"))])
        ),
    )


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    FakeOllamaClient.instances = []
    FakeAsyncClient.instances = []
    monkeypatch.setattr(llm_client, "ollama", SimpleNamespace(Client=FakeOllamaClient), raising=False)
    monkeypatch.setattr(llm_client, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(llm_client, "OLLAMA_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "LITELLM_AVAILABLE", False)
    monkeypatch.setattr(llm_client, "LLM_TIMEOUT_S", 33.0)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_PORT", raising=False)
    llm_client._cached_ollama_client.cache_clear()
    yield
    llm_client._cached_ollama_client.cache_clear()


# ----------------------------------------------------------------------------
# ollama
# ----------------------------------------------------------------------------


def test_ollama_client_gets_configured_host_and_timeout(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")

    llm_client.get_embedding("hello world")

    (client,) = FakeOllamaClient.instances
    assert client.host == "http://ollama:11434"
    assert client.timeout == 33.0


def test_ollama_host_falls_back_to_the_package_default():
    llm_client.get_embedding("hello world")

    (client,) = FakeOllamaClient.instances
    assert client.host is None  # the ollama package then uses http://127.0.0.1:11434
    assert client.timeout == 33.0


@pytest.mark.parametrize(
    "host, port, expected",
    [
        ("ollama", "11500", "http://ollama:11500"),  # the project's .env style: bare host + OLLAMA_PORT
        ("ollama", None, "ollama"),
        ("http://ollama:11434", "9999", "http://ollama:11434"),  # a full address is used as it is
        ("ollama:11434", "9999", "ollama:11434"),
        ("", "11434", None),
    ],
)
def test_ollama_address_from_host_and_port(monkeypatch, host, port, expected):
    monkeypatch.setenv("OLLAMA_HOST", host)
    if port is None:
        monkeypatch.delenv("OLLAMA_PORT", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_PORT", port)

    assert llm_client._ollama_host() == expected


def test_one_client_is_reused_across_calls():
    llm_client.get_embedding("one")
    llm_client.get_embedding("two")
    llm_client.get_completion("three")

    assert len(FakeOllamaClient.instances) == 1
    assert [c[0] for c in FakeOllamaClient.instances[0].calls] == ["embed", "embed", "chat"]


def test_a_changed_host_gets_its_own_client(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://one:11434")
    llm_client.get_embedding("a")
    monkeypatch.setenv("OLLAMA_HOST", "http://two:11434")
    llm_client.get_embedding("b")

    assert [c.host for c in FakeOllamaClient.instances] == ["http://one:11434", "http://two:11434"]


def test_health_check_uses_the_timeout_client():
    health = llm_client.health_check()

    assert health["ollama"]["status"] == "healthy"
    assert FakeOllamaClient.instances[0].timeout == 33.0


def test_async_chat_client_gets_host_and_timeout(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")

    result = asyncio.run(llm_client.async_chat([{"role": "user", "content": "ping"}]))

    assert result == "async pong"
    (client,) = FakeAsyncClient.instances
    assert client.host == "http://ollama:11434"
    assert client.timeout == 33.0


# ----------------------------------------------------------------------------
# litellm
# ----------------------------------------------------------------------------


def test_litellm_embedding_gets_the_default_timeout(monkeypatch):
    fake = _litellm()
    monkeypatch.setattr(llm_client, "litellm", fake, raising=False)
    monkeypatch.setattr(llm_client, "LITELLM_AVAILABLE", True)

    assert llm_client.get_embedding("hello") == [0.4, 0.5, 0.6]

    assert fake.embedding.call_args.kwargs["timeout"] == 33.0


def test_litellm_completion_gets_the_default_timeout(monkeypatch):
    fake = _litellm()
    monkeypatch.setattr(llm_client, "litellm", fake, raising=False)
    monkeypatch.setattr(llm_client, "LITELLM_AVAILABLE", True)

    assert llm_client.get_completion("hi") == "litellm pong"

    assert fake.completion.call_args.kwargs["timeout"] == 33.0


def test_a_timeout_passed_by_the_caller_wins(monkeypatch):
    fake = _litellm()
    monkeypatch.setattr(llm_client, "litellm", fake, raising=False)
    monkeypatch.setattr(llm_client, "LITELLM_AVAILABLE", True)

    llm_client.get_embedding("hello", timeout=5)
    llm_client.get_completion("hi", timeout=7)

    assert fake.embedding.call_args.kwargs["timeout"] == 5
    assert fake.completion.call_args.kwargs["timeout"] == 7


def test_a_litellm_timeout_falls_back_to_ollama(monkeypatch):
    fake = _litellm(embedding=MagicMock(side_effect=TimeoutError("litellm timed out")))
    monkeypatch.setattr(llm_client, "litellm", fake, raising=False)
    monkeypatch.setattr(llm_client, "LITELLM_AVAILABLE", True)

    assert llm_client.get_embedding("hello") == [0.1, 0.2, 0.3]

    assert FakeOllamaClient.instances[0].timeout == 33.0


# ----------------------------------------------------------------------------
# the default
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env_value, expected",
    [(None, 120.0), ("45", 45.0)],
    ids=["default-120s", "env-override"],
)
def test_llm_timeout_default_and_override(monkeypatch, env_value, expected):
    if env_value is None:
        monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("LLM_TIMEOUT_S", env_value)
    try:
        assert importlib.reload(llm_client).LLM_TIMEOUT_S == expected
    finally:
        monkeypatch.undo()
        importlib.reload(llm_client)
