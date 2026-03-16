# 🤖 RAG 2.0 Knowledge Assistant

A fully local, production-grade **Retrieval-Augmented Generation (RAG)** system built with a modern glassmorphism UI. Upload documents, ask complex questions, and get verified, grounded answers — all running privately on your own machine.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC143C?style=flat)
![Ollama](https://img.shields.io/badge/Ollama-llama3.2-black?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## ✨ Features

- 📄 **Multi-format Document Ingestion** — Upload PDF, TXT, HTML, and Markdown files directly from the UI
- 🔍 **Hybrid Search** — Combines dense vector search (Qdrant + Sentence Transformers) with BM25 keyword search for superior retrieval
- 🏆 **Cross-Encoder Re-ranking** — Reranks retrieved chunks with `ms-marco-MiniLM-L-6-v2` for precision
- 🧠 **Local LLM Generation** — Fully offline answer generation via Ollama (`llama3.2:1b` by default)
- ✅ **Hallucination Verification** — Every answer is verified against source context with a confidence score
- 💾 **Persistent Memory** — Documents are cached locally; the BM25 index and vector DB persist across sessions
- 🗑️ **Document Management** — Remove individual documents from both the vector DB and BM25 index via the UI
- 🌙 **Modern Dark UI** — Glassmorphism design with animated buttons and a custom dark theme

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────┐
│  Query Processor    │  ← Intent analysis + query expansion
└─────────┬───────────┘
          │
    ┌─────▼──────┐
    │   Hybrid   │  ← Vector Search (Qdrant) + Keyword Search (BM25)
    │  Retrieval │     Score fusion: 0.7 × semantic + 0.3 × keyword
    └─────┬──────┘
          │
    ┌─────▼──────┐
    │  Re-ranker │  ← Cross-Encoder (ms-marco-MiniLM-L-6-v2)
    └─────┬──────┘
          │
    ┌─────▼──────┐
    │ Generator  │  ← Ollama (llama3.2:1b) with optional LLMLingua compression
    └─────┬──────┘
          │
    ┌─────▼──────┐
    │  Verifier  │  ← Hallucination check + confidence score
    └─────┬──────┘
          │
    ┌─────▼──────┐
    │   Memory   │  ← Interaction logging
    └────────────┘
```

### Project Structure

```
rag2/
├── src/
│   ├── config.py              # Central configuration (models, paths, params)
│   ├── ui/
│   │   └── app.py             # Streamlit frontend
│   ├── db/
│   │   └── vector_store.py    # Qdrant vector DB manager
│   ├── pipeline/
│   │   └── document_parser.py # Document loading & chunking
│   ├── retrieval/
│   │   ├── retriever.py       # Hybrid search (Vector + BM25)
│   │   ├── reranker.py        # Cross-encoder reranking
│   │   └── query_processor.py # Query expansion & intent analysis
│   ├── generation/
│   │   ├── generator.py       # LLM answer generation (Ollama + LLMLingua)
│   │   └── verifier.py        # Answer verification / hallucination check
│   └── memory/
│       └── memory.py          # Interaction memory logging
├── data/
│   ├── raw/                   # Uploaded source documents
│   └── processed/             # Chunked document cache (docs_cache.json)
├── run.bat                    # One-click Windows startup script
└── requirements.txt
```

---

## 🚀 Getting Started

### Prerequisites

| Tool | Purpose | Install |
|------|---------|---------|
| **Python 3.10+** | Runtime | [python.org](https://www.python.org) |
| **Docker Desktop** | Runs Qdrant vector DB | [docker.com](https://www.docker.com/products/docker-desktop) |
| **Ollama** | Local LLM inference | [ollama.com](https://ollama.com) |

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/rag2.git
cd rag2
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Pull the LLM Model

```bash
ollama pull llama3.2:1b
```

### 4. Start Qdrant (via Docker)

```bash
docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

### 5. Launch the App

**Option A — One-click (Windows):**
```bat
run.bat
```
This script automatically checks for Ollama, starts Qdrant if needed, and launches the Streamlit UI.

**Option B — Manual:**
```bash
streamlit run src/ui/app.py
```

The app will be available at **http://localhost:8501**

---

## ⚙️ Configuration

All key parameters live in `src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `LLM_MODEL` | `llama3.2:1b` | Ollama model to use for generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformer for embeddings |
| `RERANKER_MODEL` | `ms-marco-MiniLM-L-6-v2` | Cross-encoder for reranking |
| `CHUNK_SIZE` | `500` | Characters per document chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K_RETRIEVAL` | `20` | Candidates retrieved before reranking |
| `TOP_K_RERANKED` | `5` | Final chunks passed to the LLM |
| `USE_LLMLINGUA` | `False` | Enable context compression (requires more RAM) |
| `QDRANT_HOST` | `localhost` | Qdrant host |
| `QDRANT_PORT` | `6333` | Qdrant port |

---

## 🔧 How to Use

1. **Upload a Document** — Use the sidebar to upload a PDF, TXT, HTML, or Markdown file.
2. **Click "🚀 Ingest Document"** — The system parses, chunks, embeds, and indexes the file.
3. **Ask Questions** — Type your question in the chat input at the bottom.
4. **Review the Answer** — Each response includes a verification confidence score and hallucination check result.
5. **Manage Knowledge** — Use the "📚 Managed Knowledge" panel in the sidebar to remove documents from memory.

---

## 🧩 Core Components

### Hybrid Retrieval
Combines two complementary search strategies and merges scores:
- **Vector Search** (70% weight) — Semantic similarity via Qdrant + Sentence Transformers
- **Keyword Search** (30% weight) — Exact term matching via BM25 (rank-bm25)

### Re-ranking
A `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder scores each candidate chunk against the query, promoting the most relevant chunks to the top.

### Answer Generation
Uses a locally running **Ollama** instance (defaults to `llama3.2:1b`). Optionally integrates **LLMLingua** for prompt compression to reduce token usage on longer documents.

### Verification
After generation, a structured verifier checks whether the answer is actually supported by the retrieved context and returns:
- `is_supported` — Boolean hallucination flag
- `confidence_score` — Float score (0.0 – 1.0)

---

## 📦 Key Dependencies

| Package | Role |
|---------|------|
| `streamlit` | Web UI framework |
| `qdrant-client` | Vector database client |
| `sentence-transformers` | Embedding model |
| `rank-bm25` | BM25 keyword index |
| `langchain` + `langchain-community` | LLM orchestration |
| `unstructured` | Document parsing (PDF, HTML, etc.) |
| `llmlingua` | Optional context compression |
| `ragas` | Evaluation framework |

---

## 🛣️ Roadmap

- [ ] Add support for DOCX and CSV ingestion
- [ ] Multi-collection / project support
- [ ] API endpoint via FastAPI (`src/api/`)
- [ ] Evaluation dashboard using RAGAS metrics
- [ ] Cloud LLM provider support (OpenAI, Gemini)
- [ ] Enable LLMLingua compression by default when hardware allows

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

<p align="center">Built with ❤️ using Streamlit · Qdrant · Ollama · LangChain</p>
