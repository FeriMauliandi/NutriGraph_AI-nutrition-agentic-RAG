# File: src/database/reranker.py

import logging
from typing import List, Optional, Sequence

import requests
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor

from src.core.config import settings

logger = logging.getLogger(__name__)


class OpenRouterReranker(BaseDocumentCompressor):
    """Reranker remote via endpoint `/rerank` OpenRouter.

    Menggantikan cross-encoder lokal (`BAAI/bge-reranker-v2-m3`) sehingga image
    deployment tidak perlu `torch`/`sentence-transformers`. Bila API gagal atau
    timeout, dokumen dikembalikan apa adanya (fallback) agar alur RAG tidak mati.
    """

    model: str
    api_key: str
    base_url: str = "https://openrouter.ai/api/v1"
    top_n: int = 3
    timeout: float = 15.0

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks=None,
    ) -> Sequence[Document]:
        docs = list(documents)
        if not docs:
            return []

        limit = max(1, min(self.top_n, len(docs)))
        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/rerank",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [doc.page_content for doc in docs],
                    "top_n": limit,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            results = response.json().get("results") or []
        except Exception as exc:  # pragma: no cover - bergantung jaringan
            logger.warning(
                "Rerank OpenRouter gagal (%s); memakai urutan retriever.", exc
            )
            return docs[:limit]

        ranked: List[Document] = []
        for result in results:
            index = result.get("index")
            if not isinstance(index, int) or not 0 <= index < len(docs):
                continue
            metadata = dict(docs[index].metadata or {})
            metadata["relevance_score"] = result.get("relevance_score")
            metadata["reranker"] = self.model
            ranked.append(
                Document(page_content=docs[index].page_content, metadata=metadata)
            )

        if not ranked:
            logger.warning("Rerank OpenRouter tidak mengembalikan hasil yang valid.")
            return docs[:limit]
        return ranked[:limit]


def build_openrouter_reranker(top_n: int = 3) -> Optional[OpenRouterReranker]:
    """Buat reranker bila API key tersedia; `None` berarti reranker dilewati."""
    if not settings.OPENROUTER_API_KEY:
        logger.warning(
            "OPENROUTER_API_KEY belum diset; reranker OpenRouter dilewati."
        )
        return None
    return OpenRouterReranker(
        model=settings.RERANKER_MODEL,
        api_key=settings.OPENROUTER_API_KEY,
        base_url=settings.OPENROUTER_BASE_URL,
        top_n=top_n,
        timeout=settings.RERANKER_TIMEOUT,
    )
