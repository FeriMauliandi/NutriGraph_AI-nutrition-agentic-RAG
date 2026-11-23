import pytest

import src.utils.embeddings as embeddings_module
from src.core.config import settings
from src.utils.embeddings import OpenRouterEmbeddings


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text="", headers=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text
        self.headers = headers or {}

    def json(self):
        return self._payload


def _embedding_payload(indexes):
    return {
        "data": [
            {"index": index, "embedding": [float(index), 1.0]}
            for index in indexes
        ]
    }


def _embeddings(batch_size=2, delay=0, max_tokens=16000):
    return OpenRouterEmbeddings(
        model="nvidia/nemotron-3.5-embed-8b:free",
        api_key="test-key",
        batch_size=batch_size,
        delay_seconds=delay,
        timeout=5,
        max_tokens_per_request=max_tokens,
    )


def test_embed_documents_mengurutkan_berdasarkan_index(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        return FakeResponse(payload=_embedding_payload([1, 0]))

    monkeypatch.setattr(embeddings_module.requests, "post", fake_post)

    vectors = _embeddings(batch_size=4).embed_documents(["a", "b"])

    assert captured["url"].endswith("/embeddings")
    assert captured["payload"]["model"] == "nvidia/nemotron-3.5-embed-8b:free"
    assert captured["payload"]["input"] == ["a", "b"]
    assert vectors == [[0.0, 1.0], [1.0, 1.0]]


def test_embed_documents_memecah_batch_dan_memberi_jeda(monkeypatch):
    sizes = []
    sleeps = []
    monkeypatch.setattr(
        embeddings_module.time, "sleep", lambda seconds: sleeps.append(seconds)
    )

    def fake_post(url, headers=None, json=None, timeout=None):
        sizes.append(len(json["input"]))
        return FakeResponse(payload=_embedding_payload(range(len(json["input"]))))

    monkeypatch.setattr(embeddings_module.requests, "post", fake_post)

    vectors = _embeddings(batch_size=2, delay=3).embed_documents(["a", "b", "c"])

    assert sizes == [2, 1]
    assert len(vectors) == 3
    assert sleeps == [3]


def test_embed_documents_memecah_berdasarkan_batas_token(monkeypatch):
    sizes = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sizes.append(len(json["input"]))
        return FakeResponse(payload=_embedding_payload(range(len(json["input"]))))

    monkeypatch.setattr(embeddings_module.requests, "post", fake_post)

    long_text = "x" * 4000
    _embeddings(batch_size=10, max_tokens=1000).embed_documents([long_text, long_text])

    assert sizes == [1, 1]


def test_retry_saat_rate_limit(monkeypatch):
    sleeps = []
    monkeypatch.setattr(
        embeddings_module.time, "sleep", lambda seconds: sleeps.append(seconds)
    )

    responses = [
        FakeResponse(status_code=429, text="rate limited", headers={"Retry-After": "1"}),
        FakeResponse(payload=_embedding_payload([0])),
    ]

    def fake_post(url, headers=None, json=None, timeout=None):
        return responses.pop(0)

    monkeypatch.setattr(embeddings_module.requests, "post", fake_post)

    assert _embeddings(batch_size=1).embed_documents(["a"]) == [[0.0, 1.0]]
    assert sleeps == [1.0]


def test_kuota_harian_free_model_langsung_error(monkeypatch):
    sleeps = []
    calls = []
    monkeypatch.setattr(
        embeddings_module.time, "sleep", lambda seconds: sleeps.append(seconds)
    )

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(True)
        return FakeResponse(
            status_code=429,
            text="Rate limit exceeded: free-models-per-day. Add 10 credits.",
        )

    monkeypatch.setattr(embeddings_module.requests, "post", fake_post)

    with pytest.raises(RuntimeError, match="Kuota harian"):
        _embeddings(batch_size=1).embed_documents(["a"])

    assert len(calls) == 1
    assert sleeps == []


def test_embed_query_mengirim_satu_input(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["input"] = json["input"]
        return FakeResponse(payload=_embedding_payload([0]))

    monkeypatch.setattr(embeddings_module.requests, "post", fake_post)

    assert _embeddings().embed_query("protein") == [0.0, 1.0]
    assert captured["input"] == ["protein"]


def test_get_cached_embeddings_memilih_provider_openrouter(monkeypatch):
    captured = {}

    class FakeCache:
        @classmethod
        def from_bytes_store(
            cls, underlying_embeddings, document_embedding_cache, namespace
        ):
            captured["underlying"] = underlying_embeddings
            captured["namespace"] = namespace
            return "cached-embeddings"

    monkeypatch.setattr(
        "langchain_classic.embeddings.CacheBackedEmbeddings", FakeCache
    )
    monkeypatch.setattr(
        "langchain_classic.storage.LocalFileStore", lambda path: "fake-store"
    )
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "openrouter")
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "key-123")
    embeddings_module.get_cached_embeddings.cache_clear()

    result = embeddings_module.get_cached_embeddings()

    assert result == "cached-embeddings"
    assert isinstance(captured["underlying"], OpenRouterEmbeddings)
    assert captured["namespace"] == settings.CHROMA_COLLECTION
    embeddings_module.get_cached_embeddings.cache_clear()
