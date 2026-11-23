import pytest
from langchain_core.embeddings import Embeddings

import src.utils.embeddings as embeddings_module
from src.utils.embeddings import _RateLimitedEmbeddings


class FakeEmbeddings(Embeddings):
    def __init__(self, fail_times=0):
        self.fail_times = fail_times
        self.calls = []
        self.query_calls = 0

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return [[float(index), 1.0] for index, _ in enumerate(texts)]

    def embed_query(self, text):
        self.query_calls += 1
        return [0.5, 0.5]


def test_memecah_batch_sesuai_ukuran(monkeypatch):
    sleeps = []
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    underlying = FakeEmbeddings()

    wrapper = _RateLimitedEmbeddings(underlying, batch_size=2, delay_seconds=0)
    vectors = wrapper.embed_documents(["a", "b", "c", "d", "e"])

    assert [len(call) for call in underlying.calls] == [2, 2, 1]
    assert len(vectors) == 5
    assert sleeps == []


def test_memberi_jeda_antar_batch(monkeypatch):
    sleeps = []
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    underlying = FakeEmbeddings()

    _RateLimitedEmbeddings(underlying, batch_size=2, delay_seconds=7).embed_documents(
        ["a", "b", "c"]
    )

    assert sleeps == [7]


def test_retry_saat_kena_rate_limit(monkeypatch):
    sleeps = []
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    underlying = FakeEmbeddings(fail_times=1)

    vectors = _RateLimitedEmbeddings(
        underlying, batch_size=2, delay_seconds=0, max_retries=3
    ).embed_documents(["a", "b"])

    assert vectors == [[0.0, 1.0], [1.0, 1.0]]
    assert len(underlying.calls) == 2
    assert sleeps == [30]


def test_error_non_rate_limit_langsung_dilempar(monkeypatch):
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda seconds: None)

    class BrokenEmbeddings(Embeddings):
        def embed_documents(self, texts):
            raise ValueError("input tidak valid")

        def embed_query(self, text):
            raise ValueError("input tidak valid")

    with pytest.raises(ValueError):
        _RateLimitedEmbeddings(BrokenEmbeddings(), batch_size=2).embed_documents(["a"])


def test_kuota_harian_langsung_error_tanpa_menunggu(monkeypatch):
    sleeps = []
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda seconds: sleeps.append(seconds))

    class DailyQuotaEmbeddings(Embeddings):
        def embed_documents(self, texts):
            raise RuntimeError(
                "429 RESOURCE_EXHAUSTED: requests per day limit exceeded, "
                "retry in 14h48m"
            )

        def embed_query(self, text):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    with pytest.raises(RuntimeError, match="Kuota embedding harian"):
        _RateLimitedEmbeddings(DailyQuotaEmbeddings(), batch_size=2).embed_documents(
            ["a"]
        )

    assert sleeps == []


def test_embed_query_memakai_underlying():
    underlying = FakeEmbeddings()
    wrapper = _RateLimitedEmbeddings(underlying, batch_size=2, delay_seconds=0)

    assert wrapper.embed_query("protein") == [0.5, 0.5]
    assert underlying.query_calls == 1
