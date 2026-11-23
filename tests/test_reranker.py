from langchain_core.documents import Document

import src.database.reranker as reranker_module
from src.core.config import settings
from src.database.reranker import OpenRouterReranker, build_openrouter_reranker


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _docs():
    return [
        Document(page_content="nasi goreng", metadata={"source": "a"}),
        Document(page_content="tempe", metadata={"source": "b"}),
        Document(page_content="sayur", metadata={"source": "c"}),
    ]


def _reranker(top_n=2):
    return OpenRouterReranker(
        model="cohere/rerank-v3.5",
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        top_n=top_n,
        timeout=5,
    )


def test_compress_documents_mengurutkan_hasil_dan_menambah_skor(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        return FakeResponse(
            {
                "results": [
                    {"index": 2, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.8},
                    {"index": 1, "relevance_score": 0.1},
                ]
            }
        )

    monkeypatch.setattr(reranker_module.requests, "post", fake_post)

    result = _reranker(top_n=2).compress_documents(_docs(), "makanan sehat")

    assert captured["url"] == "https://openrouter.ai/api/v1/rerank"
    assert captured["payload"]["model"] == "cohere/rerank-v3.5"
    assert captured["payload"]["query"] == "makanan sehat"
    assert captured["payload"]["documents"] == ["nasi goreng", "tempe", "sayur"]
    assert [doc.page_content for doc in result] == ["sayur", "nasi goreng"]
    assert result[0].metadata["relevance_score"] == 0.9
    assert result[0].metadata["reranker"] == "cohere/rerank-v3.5"
    assert result[0].metadata["source"] == "c"


def test_compress_documents_fallback_saat_api_gagal(monkeypatch):
    def boom(*args, **kwargs):
        raise reranker_module.requests.Timeout("timeout")

    monkeypatch.setattr(reranker_module.requests, "post", boom)

    result = _reranker(top_n=2).compress_documents(_docs(), "protein")

    assert [doc.page_content for doc in result] == ["nasi goreng", "tempe"]


def test_compress_documents_fallback_saat_hasil_kosong(monkeypatch):
    monkeypatch.setattr(
        reranker_module.requests, "post", lambda *a, **k: FakeResponse({"results": []})
    )

    result = _reranker(top_n=2).compress_documents(_docs(), "protein")

    assert [doc.page_content for doc in result] == ["nasi goreng", "tempe"]


def test_compress_documents_kosong_tidak_memanggil_api(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("API tidak boleh dipanggil")

    monkeypatch.setattr(reranker_module.requests, "post", boom)

    assert list(_reranker().compress_documents([], "protein")) == []


def test_factory_melewati_reranker_tanpa_api_key(monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", None)
    assert build_openrouter_reranker() is None


def test_factory_memakai_konfigurasi_settings(monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "key-123")
    monkeypatch.setattr(settings, "RERANKER_MODEL", "cohere/rerank-v3.5")
    monkeypatch.setattr(settings, "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

    reranker = build_openrouter_reranker(top_n=4)

    assert isinstance(reranker, OpenRouterReranker)
    assert reranker.api_key == "key-123"
    assert reranker.top_n == 4
