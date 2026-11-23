# File: src/utils/embeddings.py

import logging
import os
import time
import warnings
from functools import lru_cache
from typing import List

import requests
from langchain_core.embeddings import Embeddings

from src.core.config import settings

logger = logging.getLogger(__name__)


class _RateLimitedEmbeddings(Embeddings):
    """Wrapper embedding Google Gemini dengan throttling + retry 429.

    Gemini free tier membatasi ±100 permintaan/menit dan ±1.000/hari (dihitung
    per teks), sehingga batch kecil + jeda diperlukan untuk korpus besar.
    """

    def __init__(
        self,
        underlying: Embeddings,
        batch_size: int | None = None,
        delay_seconds: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.underlying = underlying
        self.batch_size = max(1, batch_size or settings.EMBEDDING_BATCH_SIZE)
        self.delay_seconds = (
            delay_seconds
            if delay_seconds is not None
            else settings.EMBEDDING_BATCH_DELAY
        )
        self.max_retries = max(1, max_retries or settings.EMBEDDING_MAX_RETRIES)

    def _run_with_retry(self, func):
        for attempt in range(self.max_retries):
            try:
                return func()
            except Exception as exc:  # noqa: BLE001 - perlu inspeksi pesan API
                message = str(exc)
                if self._is_daily_quota_exhausted(message):
                    raise RuntimeError(
                        "Kuota embedding harian Gemini habis (free tier ±1000 "
                        "request/hari). Aktifkan billing di Google AI Studio, "
                        "atau gunakan provider OpenRouter. Progres yang sudah "
                        "dihitung tetap tersimpan di cache."
                    ) from exc
                retryable = "RESOURCE_EXHAUSTED" in message or "429" in message
                if not retryable or attempt == self.max_retries - 1:
                    raise
                wait = 30 * (attempt + 1)
                logger.warning(
                    "Embedding Gemini kena rate limit; menunggu %ss (percobaan %s/%s).",
                    wait,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(wait)

    @staticmethod
    def _is_daily_quota_exhausted(message: str) -> bool:
        lowered = message.lower()
        return "per day" in lowered or "perday" in lowered or "daily" in lowered

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(
                self._run_with_retry(
                    lambda batch=batch: self.underlying.embed_documents(batch)
                )
            )
            if start + self.batch_size < total and self.delay_seconds > 0:
                time.sleep(self.delay_seconds)
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self._run_with_retry(lambda: self.underlying.embed_query(text))


class OpenRouterEmbeddings(Embeddings):
    """Embedding remote via endpoint `/embeddings` OpenRouter.

    Default model `nvidia/nemotron-3.5-embed-8b:free` (4096 dimensi, biaya $0).
    Tidak memerlukan model lokal maupun kuota harian Google. Request dibatch
    (default 64 teks / ±16k token) untuk menekan jumlah request free tier.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        batch_size: int | None = None,
        delay_seconds: float | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        max_tokens_per_request: int = 16000,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.batch_size = max(1, batch_size or settings.EMBEDDING_BATCH_SIZE)
        self.delay_seconds = (
            delay_seconds
            if delay_seconds is not None
            else settings.EMBEDDING_BATCH_DELAY
        )
        self.timeout = (
            timeout
            if timeout is not None
            else settings.OPENROUTER_EMBEDDING_TIMEOUT
        )
        self.max_retries = max(1, max_retries or settings.EMBEDDING_MAX_RETRIES)
        self.max_tokens_per_request = max(1000, max_tokens_per_request)

    # -- public API ---------------------------------------------------------
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        batches = list(self._make_batches(texts))
        vectors: List[List[float]] = []
        for index, batch in enumerate(batches):
            vectors.extend(self._embed_batch(batch))
            if index < len(batches) - 1 and self.delay_seconds > 0:
                time.sleep(self.delay_seconds)
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self._embed_batch([text])[0]

    # -- internal -----------------------------------------------------------
    def _make_batches(self, texts: List[str]):
        batch: List[str] = []
        tokens = 0
        for text in texts:
            estimate = max(1, len(text) // 4)
            if batch and (
                len(batch) >= self.batch_size
                or tokens + estimate > self.max_tokens_per_request
            ):
                yield batch
                batch = []
                tokens = 0
            batch.append(text)
            tokens += estimate
        if batch:
            yield batch

    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    f"{self.base_url}/embeddings",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"model": self.model, "input": batch},
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                if attempt == self.max_retries - 1:
                    raise RuntimeError(
                        f"OpenRouter embedding tidak dapat dihubungi: {exc}"
                    ) from exc
                time.sleep(5 * (attempt + 1))
                continue

            if response.status_code == 200:
                return self._parse(response.json(), expected=len(batch))

            body = response.text[:600]
            if "free-models-per-day" in body.lower():
                raise RuntimeError(
                    "Kuota harian model embedding gratis OpenRouter habis "
                    "(free-models-per-day). Tambahkan kredit OpenRouter atau "
                    "gunakan model embedding berbayar. Progres yang sudah "
                    "di-embed tetap tersimpan di cache."
                )

            retryable = response.status_code in {408, 409, 429} or (
                500 <= response.status_code < 600
            )
            if not retryable or attempt == self.max_retries - 1:
                raise RuntimeError(
                    f"OpenRouter embedding gagal ({response.status_code}): {body}"
                )

            wait = self._retry_wait(response, attempt)
            logger.warning(
                "OpenRouter embedding kena rate limit/5xx; menunggu %ss "
                "(percobaan %s/%s).",
                wait,
                attempt + 1,
                self.max_retries,
            )
            time.sleep(wait)

        raise RuntimeError("OpenRouter embedding gagal setelah beberapa percobaan.")

    def _parse(self, body: dict, expected: int) -> List[List[float]]:
        data = body.get("data") or []
        if len(data) != expected:
            raise RuntimeError(
                f"Respons embedding OpenRouter tidak lengkap: "
                f"{len(data)} dari {expected} vektor."
            )
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        return [list(item["embedding"]) for item in ordered]

    @staticmethod
    def _retry_wait(response, attempt: int) -> float:
        header = response.headers.get("Retry-After")
        if header:
            try:
                return max(1.0, float(header))
            except (TypeError, ValueError):
                pass
        return 5.0 * (attempt + 1)


def _build_google_embeddings() -> Embeddings:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    if not settings.GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY belum diset. Tambahkan API key Gemini di .env "
            "atau gunakan NUTRIGRAPH_EMBEDDING_PROVIDER=openrouter."
        )
    return GoogleGenerativeAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        google_api_key=settings.GOOGLE_API_KEY,
        output_dimensionality=settings.EMBEDDING_DIMENSIONS,
    )


@lru_cache(maxsize=1)
def get_cached_embeddings():
    """Embedding remote + cache disk, dibangun lazy (bukan saat import).

    Provider dipilih oleh `NUTRIGRAPH_EMBEDDING_PROVIDER`:
    - `openrouter` (default): `nvidia/nemotron-3.5-embed-8b:free`, 4096 dimensi.
    - `google`: `gemini-embedding-001`, 768 dimensi.

    Cache dokumen disimpan di `data/cache/embeddings_store` sehingga restart
    container atau ingestion ulang tidak memanggil API untuk teks yang sama.
    """
    from langchain_classic.embeddings import CacheBackedEmbeddings
    from langchain_classic.storage import LocalFileStore

    provider = (settings.EMBEDDING_PROVIDER or "openrouter").lower()
    if provider == "google":
        underlying_embeddings: Embeddings = _RateLimitedEmbeddings(
            _build_google_embeddings()
        )
    elif provider == "openrouter":
        if not settings.OPENROUTER_API_KEY:
            raise RuntimeError(
                "OPENROUTER_API_KEY belum diset. Tambahkan API key OpenRouter "
                "di .env untuk embedding."
            )
        underlying_embeddings = OpenRouterEmbeddings(
            model=settings.EMBEDDING_MODEL,
            api_key=settings.OPENROUTER_API_KEY,
            base_url=settings.OPENROUTER_BASE_URL,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            delay_seconds=settings.EMBEDDING_BATCH_DELAY,
            timeout=settings.OPENROUTER_EMBEDDING_TIMEOUT,
            max_retries=settings.EMBEDDING_MAX_RETRIES,
        )
    else:
        raise RuntimeError(
            f"NUTRIGRAPH_EMBEDDING_PROVIDER tidak dikenal: {provider!r}. "
            "Gunakan 'openrouter' atau 'google'."
        )

    store = LocalFileStore(os.path.join(settings.CACHE_DIR, "embeddings_store"))
    with warnings.catch_warnings():
        # Pertahankan key encoder SHA-1 agar cache yang sudah ada tetap valid;
        # warning-nya hanya informatif untuk skenario serangan collision.
        warnings.filterwarnings(
            "ignore", message="Using default key encoder.*", category=UserWarning
        )
        return CacheBackedEmbeddings.from_bytes_store(
            underlying_embeddings=underlying_embeddings,
            document_embedding_cache=store,
            # Namespace memakai nama collection yang sudah disanitasi: model
            # dengan karakter seperti ":" atau "/" tidak valid sebagai key file.
            namespace=settings.CHROMA_COLLECTION,
        )
