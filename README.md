# 📚 Enterprise RAG Document & Policy Assistant

Ask natural-language questions about company policies, handbooks, contracts or SOPs and get answers grounded in your own PDFs, **cited by file name and page number**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)

## ✨ Features

- **Multi-PDF ingestion** with page-aware chunking
- **Local embeddings** (`BAAI/bge-small-en-v1.5` via FastEmbed): free, CPU-only, no embedding API key
- **In-memory FAISS search**: no database to install
- **Choice of LLM**: Google Gemini or Groq, switchable from the sidebar
- **Verifiable citations**: PDF name, page number and the exact passage under every answer
- **Conversational memory**: follow-up questions are rewritten into standalone search queries
- **Streaming responses** in a clean chat UI
- **Graceful failures**: missing or invalid keys, corrupt files, scanned PDFs, password-protected PDFs, rate limits

## 🏗️ Architecture

```text
                 INGESTION
PDFs ──► pypdf ──► page-aware chunking ──► FastEmbed ──► FAISS index
         (text +   (RecursiveCharacter     (bge-small)   (in memory)
          page no.) TextSplitter)                            │
                                                             │
                 QUERY                                       ▼
Question ──► query rewrite ──────────────────────► similarity search
             (uses chat history)                             │
                                                        top-k chunks
                                                             │
Answer + citations ◄── Gemini / Groq ◄── grounded prompt ◄───┘
```

## 📁 Project structure

```text
enterprise-rag-assistant/
├── .streamlit/
│   └── config.toml      # Theme and server settings
├── .gitignore
├── app.py               # Streamlit UI
├── rag_engine.py        # PDF processing, embeddings, retrieval, generation
├── requirements.txt
└── README.md
```

## 🚀 Setup

### Prerequisites

- Python 3.10 or newer
- A free API key from [Google AI Studio](https://aistudio.google.com/apikey) **or** [Groq Console](https://console.groq.com/keys)

### Installation

```bash
git clone https://github.com/<your-username>/enterprise-rag-assistant.git
cd enterprise-rag-assistant

python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell

pip install -r requirements.txt
streamlit run app.py
```

Open <http://localhost:8501>. The first time you process documents, the embedding model (about 70 MB) is downloaded into `.model_cache/`. Later runs reuse it.

## 🧭 Usage

1. Select **Google Gemini** or **Groq** and paste the matching API key.
2. Upload one or more text-based PDFs.
3. Click **Process documents**.
4. Ask questions. Expand any source under an answer to read the passage it came from.

## ⚙️ Configuration

| Setting | Default | Where |
|---|---|---|
| Gemini model | `gemini-3.8-flash` | Sidebar, or `PROVIDERS` in `rag_engine.py` |
| Groq model | `openai/gpt-oss-120b` | Sidebar, or `PROVIDERS` in `rag_engine.py` |
| Passages per question | 5 | Sidebar → Advanced settings |
| Chunk size / overlap | 1000 / 150 characters | Sidebar → Advanced settings |
| Embedding model | `BAAI/bge-small-en-v1.5` | `EMBEDDING_MODEL` in `rag_engine.py` |
| Max upload size | 50 MB per file | `.streamlit/config.toml` |

Providers retire models regularly. If one stops working, enter a current ID under **Advanced settings → Custom model ID**. No code change is needed.

## 🔒 Security and privacy

- API keys are entered in a masked field, held in session memory and never written to disk.
- PDFs are parsed and embedded locally. Only your question, recent chat turns and the retrieved passages are sent to the selected LLM provider.
- The index lives in the user's session and is discarded when the session ends.
- Document text is treated as untrusted in the system prompt to reduce prompt-injection risk.

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| "No extractable text found" | The PDF is scanned. Run OCR first, e.g. `ocrmypdf in.pdf out.pdf`. |
| "Rate limit or quota reached" | Wait a minute, pick the smaller model, or lower **Passages per question**. |
| "This model is not available" | Enter a current model ID under **Custom model ID**. |
| "Could not load the embedding model" | Check that `huggingface.co` is reachable for the first-run download. |

## 📌 Known limitations

- The default embedding model is optimized for English.
- Page numbers are the PDF's physical page positions, which can differ from printed page labels.
- Tables and images are not specially parsed; there is no built-in OCR.
- Before a multi-user company deployment, add authentication, document-level access control and a persistent vector store.

## 💼 CV / Resume bullet points

- Designed and built an end-to-end **Retrieval-Augmented Generation (RAG)** application with Python, LangChain 1.x, FAISS and Streamlit for question answering over multi-document enterprise policy PDFs.
- Implemented **page-aware ingestion and source attribution**, linking generated answers to the originating PDF, page number and passage for auditability.
- Integrated **two LLM providers (Google Gemini and Groq)** behind a single interface with token streaming and history-aware query rewriting.
- Eliminated embedding API costs by running **BGE-small embeddings locally on CPU** with ONNX Runtime (FastEmbed).
- Engineered **fault-tolerant document processing** that isolates corrupt, scanned and password-protected files without failing the batch, with actionable errors for authentication and rate-limit failures.
- Separated retrieval and generation logic from the UI into a **framework-independent backend module**, enabling reuse behind a REST API or other clients.

## 📄 License

Free to use and modify. Add the license of your choice (e.g. MIT) before publishing.
