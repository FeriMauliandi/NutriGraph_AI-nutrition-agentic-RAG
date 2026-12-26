<div align="center">

# 🥗 NutriGraph AI

### Intelligent Nutrition Tracking with Agentic RAG, LangGraph & VLM

[![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_Workflow-orange)](https://langchain.com/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-teal?logo=fastapi)](https://fastapi.tiangolo.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-blueviolet)](https://www.trychroma.com/)
[![Groq](https://img.shields.io/badge/Groq-LLM%20%26%20VLM-black)](https://groq.com)
[![Pytest](https://img.shields.io/badge/Pytest-Unit%20Tested-green?logo=pytest)](https://docs.pytest.org)

</div>

---

## 📖 Tentang Proyek

**NutriGraph AI** adalah aplikasi pelacak nutrisi otonom cerdas berbasis *Agentic Workflow*. Berbeda dari kalkulator kalori konvensional, NutriGraph AI bertindak sebagai **konsultan gizi AI mandiri** yang mampu:

1. **Menganalisis Teks & Foto Makanan**: Mengintegrasikan Vision Language Model (VLM) untuk membaca foto makanan atau input bahasa alami dalam Bahasa Indonesia.
2. **Pengambilan Data Nutrisi Otonom**: Memakai database makanan Indonesia lebih dulu, lalu USDA FoodData Central sebagai fallback per item.
3. **RAG Literatur Medis**: Menggali literatur kesehatan dari database lokal menggunakan teknik *Hybrid Search* (BM25 + Vector) dan *Cross-Encoder Reranking*.
4. **Self-Correction & Klarifikasi Multiturn**: Meminta klarifikasi jika porsi/waktu makan kurang, serta melakukan retry otomatis (*self-correction*) jika API nutrisi gagal.

Proyek ini dibangun sebagai demonstrasi **End-to-End AI Engineering** yang mencakup integrasi LLM/VLM, RAG pipeline, FastAPI backend, Streamlit frontend, unit testing, dan containerization Docker.

---

## ✨ Fitur Utama

- 📸 **Multi-Modal Vision Recognition**: Identifikasi makanan langsung dari foto mengunakan Qwen Vision Language Model.
- 🚦 **Agentic Intent Routing**: Otomatis membedakan apakah pengguna ingin mencatat makanan (*track_diet*) atau bertanya seputar kesehatan umum (*general_chat*).
- 🧠 **Human-in-the-Loop**: Klarifikasi porsi/waktu memakai `interrupt()` dan dilanjutkan dengan `Command(resume=...)`, bukan memutus graph secara manual.
- 🛠️ **Tool Calling + Parallel Fan-Out**: Lookup gizi diekspos sebagai `@tool`; satu lookup deterministik disusun per item lalu `Send` menjalankannya paralel. LLM planner sengaja tidak dipakai karena pengukuran menunjukkan akurasi sama dengan tambahan latensi.
- 🇮🇩 **Local-First Nutrition Lookup**: Tiap item dicari di `nutrition.csv` (nama persis → alias → fuzzy per kata), lalu ke USDA. Baris yang kalorinya tidak cocok dengan makronya atau bernilai bahan kering dilewati.
- 🧮 **Angka Dihitung Kode**: LLM hanya menulis narasi; rincian dan total gizi berasal dari hasil lookup.
- ⚖️ **Portion-Aware USDA Matching**: Kandidat USDA diberi skor (kata kunci, kategori, tipe data) untuk menghindari salah match (mis. *egg white* untuk "telur"), dan porsi rumah tangga (`lembar`, `butir`, `porsi`, `gram`, `sdm`) dikonversi ke gram dengan asumsi yang ditampilkan ke pengguna.
- 🔍 **Advanced Hybrid Retrieval**: Kombinasi `BM25Retriever` (kata kunci) + `ChromaDB` (vektor) + reranker `cohere/rerank-v3.5` via OpenRouter untuk hasil RAG paling akurat.
- ☁️ **Cloud Embedding & Rerank**: Embedding `nvidia/nemotron-3.5-embed-8b:free` (4096 dimensi) dan reranker `cohere/rerank-v3.5`, keduanya lewat OpenRouter, sehingga deployment tidak membutuhkan `torch`/`sentence-transformers` maupun model HuggingFace lokal.
- 🔁 **Self-Correction Mechanism**: Fallback pencarian sinonim otomatis dengan hint terstruktur (tanpa mencemari prompt pengguna).
- ⚡ **High Performance Caching**: `CacheBackedEmbeddings` dan `SQLiteCache` untuk respons cepat dan efisiensi kuota LLM; retriever dimuat lazily.
- 🛡️ **Reliability Layer**: Fallback model Groq, retry policy per node, `trim_messages`, dan guardrail anti prompt-injection untuk konteks eksternal.
- 📦 **Structured Output**: Synthesizer mengembalikan `NutritionAnalysis` (total kalori/protein/karbo + rekomendasi) yang juga diekspos di API.
- 💾 **Persistent Async Checkpointing**: `AsyncSqliteSaver` + retensi thread untuk mencegah database checkpoint membengkak.
- 🧪 **Unit Tested**: 100+ test offline (interrupt/resume, tool, fan-out, reranker, embedding, porsi, node logic, API contract) dengan `pytest`.

---

## 🏗️ Arsitektur Sistem (LangGraph Workflow)

Seluruh alur percakapan dan pengambilan keputusan diatur secara eksplisit menggunakan **LangGraph StateGraph**.

```text
               Input Pengguna / Foto Makanan
                             │
                             ▼
                 🚦 intent_router
                    │         │
        [general_chat]       [track_diet]
             │                │
             ▼                ▼
   📚 Advanced RAG      🤖 extraction
   (MultiQuery +              │
    Hybrid + Reranker)        ▼
             │          ❓ clarification ◄──┐
             │                │             │
             │          interrupt()         │
             │                │             │
             │        Command(resume=...)   │
             │                │             │
             │         ┌──────┴──────┐      │
             │         ▼             ▼      │
             │   [butuh info]   [lengkap]   │
             │         │             │      │
             │         └── extraction ──────┘
             │                       │
             │                       ▼
             │            🛠️ api_tool (deterministik)
             │                       │
             │              Send fan-out per item
             │                       ▼
             │            🌐 nutrition_tool × N
             │                       │
             │                       ▼
             │                  📊 aggregate
             │                  /          \
             │            [gagal]        [sukses]
             │               │              │
             │               ▼              │
             │        🔄 self_correction    │
             │               │              │
             │               └─► extraction │
             │                              ▼
             │                    📚 RAG (Hybrid Search)
             │                              │
             └──────────────┬───────────────┘
                            ▼
                  🧠 synthesizer (NutritionAnalysis)
                            │
                            ▼
                           END
```

---

## 🛠️ Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| **Orchestration** | LangGraph 1.x (`StateGraph`, `Send`, `interrupt`, `RetryPolicy`) |
| **LLM & Vision** | Groq API (`openai/gpt-oss-20b`, fallback `llama-3.3-70b-versatile`, `qwen/qwen3.8-27b`) |
| **Tool Calling** | LangChain `@tool` + penyusunan lookup deterministik, dieksekusi paralel via `Send` |
| **Checkpointing** | `AsyncSqliteSaver` + retensi thread |
| **Vector DB** | ChromaDB (`langchain-chroma`), collection terpisah per model/dimensi |
| **Embeddings** | `nvidia/nemotron-3.5-embed-8b:free` via OpenRouter (4096 dimensi, cached) |
| **Reranker** | `cohere/rerank-v3.5` via OpenRouter `/rerank` (remote, tanpa model lokal) |
| **External API** | USDA FoodData Central API (candidate scoring + konversi porsi) |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2 |
| **Frontend UI** | Streamlit |
| **Testing** | Pytest, `unittest.mock`, `InMemorySaver` |
| **Containerization** | Docker, Docker Compose (Multi-Stage) |

---

## 📂 Struktur Direktori

```text
NutriGraph_AI/
├── backend/
│   └── main.py              # REST API Service (FastAPI)
├── frontend/
│   └── app.py               # User Interface (Streamlit)
├── src/
│   ├── agents/
│   │   ├── graph.py         # Orkestrasi LangGraph (retry, Send, interrupt)
│   │   ├── nodes.py         # Node: extraction, clarification, lookup per item, RAG, synthesizer
│   │   ├── schemas.py       # Validasi Pydantic + output terstruktur
│   │   ├── state.py         # Definisi State Graph + reducer
│   │   └── utils.py         # Helper parsing, trim history, guardrail konteks
│   ├── core/
│   │   └── config.py        # Pengaturan Centralized Envs
│   ├── database/
│   │   ├── vector_store.py  # Hybrid Search (lazy + cache)
│   │   ├── reranker.py      # Reranker OpenRouter (remote, fallback aman)
│   │   └── checkpoints.py   # Retensi / prune checkpoint SQLite
│   ├── tools/
│   │   ├── nutrition_api.py # USDA API + LangChain tool + agregasi gizi
│   │   ├── local_nutrition.py # Lookup nutrition.csv + cek kewajaran data
│   │   └── portions.py      # Konversi porsi rumah tangga → gram
│   └── utils/
│       ├── embeddings.py    # Embedding Caching Engine (lazy)
│       └── loader.py        # Data Ingestion Loader (.pdf, .csv, web)
├── script/
│   ├── ingest_data.py       # Script Pengisi Vector Database
│   ├── evaluate_ragas.py    # Evaluation Script RAGAS Framework
│   ├── evaluate_local_lookup.py # Pilih & ukur ambang fuzzy match CSV
│   ├── evaluate_tool_planner.py # Benchmark planner LLM vs lookup deterministik
│   └── prune_checkpoints.py # Prune checkpoint lama
├── tests/
│   ├── conftest.py          # Fixture & stub environment
│   ├── test_utils.py        # Unit test fungsi parser & helper
│   ├── test_schemas.py      # Unit test validasi schema Pydantic
│   ├── test_prompt_utils.py # trim_messages & guardrail konteks
│   ├── test_nutrition_api.py  # Unit test API nutrisi (dengan Mocking)
│   ├── test_nutrition_tool.py # Unit test LangChain tool USDA
│   ├── test_local_nutrition.py # Lookup lokal, cek data & fallback USDA
│   ├── test_usda_matching.py  # Skor kandidat & validasi kategori USDA
│   ├── test_portions.py       # Konversi porsi rumah tangga ke gram
│   ├── test_reranker.py       # Unit test reranker OpenRouter
│   ├── test_embeddings.py     # Unit test throttle/retry embedding Google
│   ├── test_openrouter_embeddings.py # Unit test embedding OpenRouter
│   ├── test_vector_store.py   # Collection & embedding function Chroma
│   ├── test_interrupt_flow.py # Integration test interrupt/resume
│   ├── test_nodes.py          # Unit test logika node (ekstraksi, agregasi, synthesizer)
│   ├── test_send_fanout.py    # Fan-out paralel via Send
│   ├── test_state_reducer.py  # Reducer hasil tool antar turn
│   ├── test_checkpoints.py    # Retensi / prune checkpoint
│   ├── test_api_interrupt.py  # End-to-end API + AsyncSqliteSaver
│   ├── test_api.py            # Kontrak request/response API
│   └── test_graph_flow.py     # Routing & kompilasi graph
├── data/                    # Penyimpanan cache & ChromaDB local
├── Dockerfile               # Multi-stage Docker build Backend
├── Dockerfile.frontend      # Docker build Frontend
├── docker-compose.yml       # Orchestration Backend + Frontend
├── requirements.txt         # Daftar dependency Python
└── README.md
```

---

## 🚀 Cara Menjalankan

### Opsi A: Menjalankan dengan Docker (Rekomendasi)

**Prasyarat:** Docker & Docker Compose sudah terinstall.

```bash
# 1. Clone repository
git clone https://github.com/username/NutriGraph_AI.git
cd NutriGraph_AI

# 2. Buat file .env dari template
cp .env.example .env
# Edit file .env dan masukkan GROQ_API_KEY & USDA_API_KEY Anda

# 3. Jalankan container
docker compose up -d --build

# 4. Ingest data awal ke ChromaDB (di dalam container)
docker compose exec backend python script/ingest_data.py
```

Akses Layanan:
- 🎨 **Frontend UI**: [http://localhost:8501](http://localhost:8501)
- ⚡ **Backend API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

### Opsi B: Menjalankan Secara Lokal (Manual)

**Prasyarat:** Python >= 3.12

```bash
# 1. Buat dan aktifkan virtual environment
python -m venv venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Buat file .env dan isi API key
cp .env.example .env

# 4. Jalankan Ingestion Data ke ChromaDB
python script/ingest_data.py

# 5. Jalankan Backend Server (Terminal 1)
uvicorn backend.main:app --reload --port 8000

# 6. Jalankan Frontend UI (Terminal 2)
streamlit run frontend/app.py
```

---

## ⚙️ Konfigurasi Environment

Semua variabel opsional memakai prefix `NUTRIGRAPH_` agar tidak bertabrakan dengan environment variable proyek lain di mesin yang sama:

| Variabel | Default | Keterangan |
|----------|---------|------------|
| `GROQ_API_KEY` | — | Wajib, API key Groq |
| `USDA_API_KEY` | — | Wajib, API key USDA FoodData Central |
| `GOOGLE_API_KEY` | — | Opsional, hanya untuk `NUTRIGRAPH_EMBEDDING_PROVIDER=google` |
| `OPENROUTER_API_KEY` | — | Wajib, dipakai embedding + reranker |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | Base URL API OpenRouter |
| `NUTRIGRAPH_LLM_MODEL` | `openai/gpt-oss-20b` | Model LLM utama |
| `NUTRIGRAPH_LLM_FALLBACK_MODEL` | `llama-3.3-70b-versatile` | Fallback bila model utama gagal |
| `NUTRIGRAPH_VLM_MODEL` | `qwen/qwen3.8-27b` | Model vision untuk foto makanan |
| `NUTRIGRAPH_EMBEDDING_PROVIDER` | `openrouter` | `openrouter` atau `google` |
| `NUTRIGRAPH_OPENROUTER_EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-8b:free` | Model embedding OpenRouter |
| `NUTRIGRAPH_OPENROUTER_EMBEDDING_DIMENSIONS` | `4096` | Dimensi embedding (mengubah ini membuat collection baru) |
| `NUTRIGRAPH_OPENROUTER_EMBEDDING_BATCH_SIZE` | `64` | Teks per request; besar = lebih sedikit request free tier |
| `NUTRIGRAPH_OPENROUTER_EMBEDDING_DELAY` | `4` | Jeda antar request (detik), aman untuk limit ±20 req/menit |
| `NUTRIGRAPH_OPENROUTER_EMBEDDING_TIMEOUT` | `60` | Timeout request embedding (detik) |
| `NUTRIGRAPH_OPENROUTER_EMBEDDING_MAX_RETRIES` | `4` | Retry otomatis saat 429/5xx |
| `NUTRIGRAPH_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Model Google (hanya jika provider `google`) |
| `NUTRIGRAPH_EMBEDDING_DIMENSIONS` | `768` | Dimensi Google (hanya jika provider `google`) |
| `NUTRIGRAPH_RERANKER_MODEL` | `cohere/rerank-v3.5` | Model rerank OpenRouter |
| `NUTRIGRAPH_RERANKER_TIMEOUT` | `15` | Timeout request rerank (detik) |
| `NUTRIGRAPH_CHROMA_COLLECTION` | otomatis | Nama collection; default `nutrigraph_<model>_<dimensi>` |
| `NUTRIGRAPH_MAX_HISTORY_TOKENS` | `3000` | Batas token riwayat percakapan |
| `NUTRIGRAPH_MAX_CONTEXT_CHARS` | `6000` | Batas panjang konteks eksternal |
| `NUTRIGRAPH_MAX_CLARIFICATION_ROUNDS` | `3` | Batas pertanyaan klarifikasi per sesi |
| `NUTRIGRAPH_CHECKPOINT_KEEP_THREADS` | `200` | Jumlah thread checkpoint yang dipertahankan |
| `NUTRIGRAPH_NUTRITION_CSV_PATH` | `data/nutrition.csv` | Database makanan lokal (per 100 g) |
| `NUTRIGRAPH_LOCAL_FUZZY_THRESHOLD` | `0.8` | Kemiripan minimum fuzzy match ke CSV |
| `NUTRIGRAPH_CHECKPOINT_DB_PATH` | `data/checkpoints/checkpoints.sqlite` | Lokasi database checkpoint |

Checkpoint lama bisa dibersihkan manual tanpa menunggu startup:

```bash
python script/prune_checkpoints.py --keep 200
```

> **Penting saat mengganti model embedding:** nama collection Chroma diturunkan dari provider + model + dimensi. Beralih dari Qwen/Gemini ke `nvidia/nemotron-3.5-embed-8b:free` otomatis memakai collection baru (`nutrigraph_openrouter_nvidia_nemotron_3_5_embed_8b_free_4096`). Setelah perubahan ini, **wajib** jalankan ulang ingestion; vektor lama tidak kompatibel karena dimensi dan ruang vektornya berbeda:
>
> ```bash
> python script/ingest_data.py
> ```
>
> Ingestion mengirim 64 teks per request dengan jeda 4 detik (aman untuk limit ±20 request/menit model gratis OpenRouter). Korpus ±2.000–2.500 chunk hanya butuh ±30–40 request, jadi biasanya selesai dalam beberapa menit. Perlu diingat, akun OpenRouter tanpa kredit ($10) dibatasi ±50 request model gratis per hari; request yang sama tidak diulang karena hasil embedding di-cache di `data/cache/embeddings_store`.
>
> Jika `OPENROUTER_API_KEY` tidak tersedia, embedding tidak bisa dibangun (sama seperti reranker yang otomatis dilewati). Provider Google tetap tersedia dengan `NUTRIGRAPH_EMBEDDING_PROVIDER=google`.
>
> Catatan privasi: model gratis OpenRouter dapat menyimpan/log request sesuai kebijakan mereka. Korpus di proyek ini adalah literatur publik, tetapi pertanyaan pengguna juga di-embed saat runtime; untuk produksi dengan data sensitif, pertimbangkan model embedding berbayar/no-log.

---

## ⚖️ Keputusan Desain yang Diukur

Salah satu fokus proyek ini adalah **menghapus kompleksitas yang tidak memberi nilai**, bukan menambah fitur. Contoh yang diukur memakai `script/evaluate_tool_planner.py` pada 12 item dengan kriteria kategori ketat:

| Pendekatan | Match accuracy | Waktu penyusunan | Total rata-rata |
|---|---|---|---|
| LLM tool planner | 100% (12/12) | 0,67 s | 2,66 s |
| Lookup deterministik | 100% (12/12) | 0 s | 2,00 s |

**Keputusan:** planner LLM dihapus. Akurasi tidak berubah, satu LLM call dan satu failure mode hilang, dan latensi turun ±0,67 s per turn. Lookup tetap memakai `Send` untuk paralelisasi per item.

Evaluasi yang sama juga menemukan dan memperbaiki salah-match kategori USDA (mis. *egg white* untuk "telur", *Tofu yogurt*, *Apple candied*, *Bread potato*, *Fish broth*). Benchmark dapat dijalankan ulang kapan saja:

```bash
python script/evaluate_tool_planner.py
```

**Ambang fuzzy match database lokal** dipilih di data DEV lalu diukur di data TEST terpisah (salah ketik + makanan yang memang tidak ada di CSV). Pada ambang 0,8: 10/11 nama dikenali dan 0 salah cocok dari 28 kasus TEST. Set ini kecil dan dibuat manual, jadi bacalah sebagai uji kewajaran, bukan akurasi produksi.

```bash
python script/evaluate_local_lookup.py
```

---

## 🧪 Pengujian (Unit Testing)

Project ini dilengkapi dengan rangkaian pengujian unit berbasis `pytest` yang mencakup validasi schema, fungsi parsing teks, serta simulasi API (*mocking*).

Jalankan pengujian dengan perintah:

```bash
python -m pytest tests/ -v
```

**Cakupan Test:**
- `tests/test_utils.py`: Normalisasi nama makanan, pembersihan teks, ekstraksi porsi.
- `tests/test_schemas.py`: Validasi tipe data, `Literal` intent, fallback terjemahan.
- `tests/test_nutrition_api.py`: Simulasi penanganan data API USDA & *error fallback*.
- `tests/test_nutrition_tool.py`: LangChain `@tool`, quantity, fallback query, agregasi.
- `tests/test_local_nutrition.py`: Pencocokan CSV, penolakan data janggal, fallback USDA per item.
- `tests/test_usda_matching.py`: Skor kandidat, penolakan *egg white*, pemilihan kandidat terbaik.
- `tests/test_portions.py`: Konversi porsi (`lembar`, `butir`, `gram`, `sdm`) ke gram.
- `tests/test_reranker.py`: Reranker OpenRouter (urutan skor, fallback saat API gagal).
- `tests/test_embeddings.py`: Throttling batch, jeda, dan retry 429 embedding Google.
- `tests/test_openrouter_embeddings.py`: Batching, urutan index, retry, dan limit harian OpenRouter.
- `tests/test_vector_store.py`: Chroma memakai collection + embedding function yang benar.
- `tests/test_nodes.py`: Fast-path ekstraksi, koreksi item, fan-out, agregasi, synthesizer.
- `tests/test_interrupt_flow.py`: `interrupt()` → `Command(resume=...)` pada workflow asli.
- `tests/test_send_fanout.py`: `Send` paralel per item dan penggabungan hasil.
- `tests/test_state_reducer.py`: Reducer `tool_results` (dedup & buang turn lama).
- `tests/test_checkpoints.py`: Prune checkpoint SQLite.
- `tests/test_api_interrupt.py`: End-to-end FastAPI + `AsyncSqliteSaver` (LLM di-stub).
- `tests/test_prompt_utils.py`: `trim_messages` dan guardrail `<untrusted_context>`.
- `tests/test_api.py`: Kontrak request/response API tanpa memanggil LLM.

Test berjalan offline (kecuali evaluasi RAGAS) sehingga aman dijalankan di CI. Cakupan saat ini ~74% (lihat `pytest --cov=src --cov=backend`).

---

## 📊 Evaluasi Framework (RAGAS)

Untuk mengukur kualitas RAG (Retrieval-Augmented Generation), project ini menggunakan framework **RAGAS** (`evaluate_ragas.py`) dengan metrik utama:

- **Faithfulness**: Mengukur apakah jawaban AI sesuai dengan konteks literatur lokal (bebas halusinasi).
- **Answer Relevancy**: Mengukur sejauh mana jawaban menjawab pertanyaan pengguna.
- **Context Precision & Recall**: Mengukur ketepatan dokumen yang ditarik oleh Hybrid Search.

Jalankan evaluasi RAG:
```bash
python script/evaluate_ragas.py
```

---

## 🔌 Dokumentasi REST API

### 1. Check Health Status
- **URL:** `GET /`
- **Response:** `{"message": "Dietary Tracker Agent API berjalan dengan lancar! 🚀"}`

### 2. Analisis Nutrisi (Main Endpoint)
- **URL:** `POST /api/v1/analyze`
- **Request Body:**
  ```json
  {
    "user_input": "Saya makan 2 porsi nasi goreng dan 1 es teh jam 12 siang",
    "session_id": "user_session_123",
    "image_data": null
  }
  ```
- **Response:**
  ```json
  {
    "extracted_items": ["2 porsi nasi goreng", "es teh"],
    "final_analysis": "Analisis Gizi: Total estimasi 550 Kalori...",
    "needs_clarification": false,
    "clarification_question": "",
    "analysis": {
      "summary": "Asupan siang cukup tinggi karbohidrat.",
      "total_calories": 550,
      "total_protein_g": 18,
      "total_carbs_g": 80,
      "total_fat_g": 22,
      "portion_notes": [
        "2 porsi nasi goreng ≈ 300 g (asumsi 150 g/porsi)"
      ],
      "recommendations": ["Tambahkan sayur dan protein tanpa lemak."]
    }
  }
  ```

> **Catatan Human-in-the-Loop:** jika `needs_clarification` bernilai `true`, backend menyimpan state ter-*interrupt* di `AsyncSqliteSaver` untuk `session_id` tersebut. Kirim request berikutnya dengan `session_id` yang sama untuk melanjutkan (backend otomatis memanggil `Command(resume=...)`), tanpa perlu mengirim ulang seluruh riwayat.

---

## 📜 Lisensi & Kontribusi

Dipublikasikan di bawah lisensi **MIT License**. Terbuka untuk kontribusi dan pengembangan lebih lanjut.
