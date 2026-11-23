import logging
from functools import lru_cache
from typing import Any, Dict, Tuple

from langchain_core.documents import Document

from src.core.config import settings
from src.utils.embeddings import get_cached_embeddings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_vector_store():
    """Chroma dengan embedding Gemini; collection terpisah per model/dimensi."""
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=settings.CHROMA_COLLECTION,
        persist_directory=settings.CHROMA_DB_DIR,
        embedding_function=get_cached_embeddings(),
    )


@lru_cache(maxsize=4)
def get_hybrid_retriever(search_type: str = "similarity", final_k: int = 3):
    """BM25 + vector retriever, dibuat lazy dan di-cache per konfigurasi."""
    from langchain_community.retrievers import BM25Retriever
    from langchain_classic.retrievers import EnsembleRetriever

    vector_store = _get_vector_store()
    vector_retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={"k": final_k},
    )

    try:
        db_data = vector_store.get()
        documents = db_data.get("documents") if db_data else None
        if not documents:
            logger.warning(
                "Collection '%s' masih kosong. Jalankan `python script/ingest_data.py`.",
                settings.CHROMA_COLLECTION,
            )
            return vector_retriever

        docs = [
            Document(page_content=text, metadata=metadata or {})
            for text, metadata in zip(documents, db_data.get("metadatas") or [])
        ]
        bm25_retriever = BM25Retriever.from_documents(docs)
        bm25_retriever.k = final_k
        return EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.6, 0.4],
        )
    except Exception as exc:  # pragma: no cover - bergantung isi Chroma
        logger.warning("Fallback ke pure vector search: %s", exc)
        return vector_retriever


_ADVANCED_RETRIEVER_CACHE: Dict[Tuple, Any] = {}


def get_advanced_retriever(
    llm, search_type: str = "similarity", final_k: int = 3, fetch_k: int = 5
):
    """MultiQuery + hybrid + reranker OpenRouter (remote, tanpa model lokal).

    Cache memakai `id(llm)` karena ChatGroq tidak hashable, ditambah identitas
    collection/reranker agar konfigurasi berbeda tidak saling tertukar.
    """
    key = (
        id(llm),
        search_type,
        final_k,
        fetch_k,
        settings.CHROMA_COLLECTION,
        settings.RERANKER_MODEL,
    )
    if key not in _ADVANCED_RETRIEVER_CACHE:
        _ADVANCED_RETRIEVER_CACHE[key] = _build_advanced_retriever(
            llm, search_type=search_type, final_k=final_k, fetch_k=fetch_k
        )
    return _ADVANCED_RETRIEVER_CACHE[key]


def _build_advanced_retriever(llm, search_type: str, final_k: int, fetch_k: int):
    from langchain_classic.retrievers import (
        EnsembleRetriever,
        MultiQueryRetriever,
    )
    from langchain_community.retrievers import BM25Retriever

    from src.database.reranker import build_openrouter_reranker

    vector_store = _get_vector_store()
    db_data = vector_store.get()
    num_docs = len(db_data.get("documents") or []) if db_data else 0

    safe_fetch_k = min(fetch_k, num_docs) if num_docs else 1
    safe_final_k = min(final_k, num_docs) if num_docs else 1

    vector_retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={"k": safe_fetch_k},
    )

    if num_docs == 0:
        logger.warning(
            "Collection '%s' masih kosong. Jalankan `python script/ingest_data.py`.",
            settings.CHROMA_COLLECTION,
        )
        base_retriever = vector_retriever
    else:
        docs = [
            Document(page_content=text, metadata=metadata or {})
            for text, metadata in zip(
                db_data.get("documents") or [], db_data.get("metadatas") or []
            )
        ]
        bm25_retriever = BM25Retriever.from_documents(docs)
        bm25_retriever.k = safe_fetch_k
        base_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.5, 0.5],
        )

    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever, llm=llm
    )
    reranker = build_openrouter_reranker(top_n=safe_final_k)
    if reranker is None:
        return multi_query_retriever

    from langchain_classic.retrievers import ContextualCompressionRetriever

    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=multi_query_retriever,
    )


def reset_retriever_cache() -> None:
    """Dipakai test/ingestion setelah ChromaDB berubah."""
    _get_vector_store.cache_clear()
    get_hybrid_retriever.cache_clear()
    _ADVANCED_RETRIEVER_CACHE.clear()
