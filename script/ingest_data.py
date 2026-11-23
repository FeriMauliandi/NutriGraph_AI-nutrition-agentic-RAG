import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.core.config import settings  # noqa: E402
from src.utils.embeddings import get_cached_embeddings  # noqa: E402
from src.utils.loader import load_data  # noqa: E402

load_dotenv()


def ingest_all_sources() -> None:
    print("Memulai proses Ingestion Data ke ChromaDB...")
    print(
        f"Embedding: {settings.EMBEDDING_MODEL} "
        f"({settings.EMBEDDING_DIMENSIONS} dimensi) | "
        f"Collection: {settings.CHROMA_COLLECTION}"
    )

    # Masukkan URL web dan path file lokal (relatif atau absolut) ke dalam list ini
    sources = [
        "data/nutrition.csv",
        "https://ayosehat.kemkes.go.id/isi-piringku-kebutuhan-gizi-harian-seimbang",
        "https://www.halodoc.com/artikel/ragam-makanan-khas-indonesia-yang-lezat-dan-bernutrisi",
        "https://www.alodokter.com/5-makanan-yang-bisa-meningkatkan-kesehatan-jantung",
        "https://www.halodoc.com/artikel/ini-kandungan-gizi-dalam-6-makanan-pokok-indonesia",
        "https://www.halodoc.com/artikel/nutrisi-pengertian-dan-jenis-jenisnya-yang-perlu-diketahui",
        "data/tentang_nutrisi.pdf",
        "https://www.halodoc.com/kesehatan/makanan-sehat",
        "https://www.halodoc.com/artikel/kebutuhan-nutrisi-harian-makan-enak-tetap-sehat",
        "https://www.alodokter.com/9-manfaat-makan-buah-dan-aturan-sehat-mengonsumsinya",
    ]

    all_documents = []
    for source in sources:
        try:
            docs = load_data(source)
            all_documents.extend(docs)
            print(f"✅ Berhasil memuat: {source}")
        except Exception as exc:
            print(f"⚠️ Gagal memuat {source}: {exc}")

    if not all_documents:
        print("❌ Gagal mengekstrak dokumen dari semua sumber. Proses dihentikan.")
        return

    # Proses Chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=150)
    chunks = text_splitter.split_documents(all_documents)

    # Embedding & Penyimpanan ke ChromaDB
    print(
        f"Memulai proses embedding {len(chunks)} chunk via "
        f"{settings.EMBEDDING_PROVIDER} API..."
    )
    from langchain_chroma import Chroma

    vector_store = Chroma(
        collection_name=settings.CHROMA_COLLECTION,
        persist_directory=settings.CHROMA_DB_DIR,
        embedding_function=get_cached_embeddings(),
    )

    # Collection di-reset agar ingestion ulang tidak menduplikasi chunk.
    vector_store.reset_collection()

    # Tambahkan bertahap agar progres terlihat; throttling sebenarnya dilakukan
    # oleh wrapper embedding (batch kecil + jeda + retry saat kena 429).
    step = 200
    completed = 0
    try:
        for start in range(0, len(chunks), step):
            vector_store.add_documents(chunks[start : start + step])
            completed = min(start + step, len(chunks))
            print(f"   ... {completed}/{len(chunks)} chunk tersimpan", flush=True)
    except Exception as exc:
        print(f"\n❌ Ingestion terhenti pada {completed}/{len(chunks)} chunk.", flush=True)
        print(f"Penyebab: {exc}", flush=True)
        print(
            "Progres embedding sudah tersimpan di data/cache/embeddings_store. "
            "Jalankan ulang script ini setelah kuota/API pulih; hanya chunk yang "
            "belum ter-embed yang akan dikirim ke API.",
            flush=True,
        )
        raise SystemExit(1) from exc

    print(
        f"Selesai! {len(chunks)} chunks tersimpan di collection "
        f"'{settings.CHROMA_COLLECTION}'."
    )


if __name__ == "__main__":
    ingest_all_sources()
