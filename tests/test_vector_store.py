import src.database.vector_store as vector_store_module
from src.core.config import settings


class FakeChroma:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_vector_store_memakai_collection_dan_embedding_settings(monkeypatch):
    captured = {}

    def fake_chroma(**kwargs):
        captured.update(kwargs)
        return FakeChroma(**kwargs)

    monkeypatch.setattr("langchain_chroma.Chroma", fake_chroma)
    monkeypatch.setattr(
        vector_store_module, "get_cached_embeddings", lambda: "fake-embeddings"
    )
    vector_store_module._get_vector_store.cache_clear()

    vector_store_module._get_vector_store()

    assert captured["collection_name"] == settings.CHROMA_COLLECTION
    assert captured["persist_directory"] == settings.CHROMA_DB_DIR
    assert captured["embedding_function"] == "fake-embeddings"
    vector_store_module._get_vector_store.cache_clear()
