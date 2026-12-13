# RAG-Chatbox

Chat with your own documents. Every answer cites the passage it came from.

![The app](docs/screenshot.png)

Drop in your notes, PDFs or saved web pages. The app splits them into passages,
indexes them, and answers questions using only what it finds — with a clickable
citation on every claim. If nothing matches, it says so instead of guessing.

Runs entirely on your machine. No API key, no account, no cost.

---

## Setup

Needs [Python 3.11+](https://www.python.org/downloads/),
[Node 18+](https://nodejs.org) and [Ollama](https://ollama.com).

```bash
git clone https://github.com/hinnaparwezuc/RAG-Chatbox.git
cd RAG-Chatbox

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate.bat

cd backend
pip install -r requirements.txt -r requirements-embeddings.txt
```

Pull a model for Ollama:

```bash
ollama pull llama3.2:3b
```

---

## Running it

Three things, each in its own terminal.

**1. Ollama** (skip if it already runs in your system tray)

```bash
ollama serve
```

**2. Backend**, from `backend/`

```bash
uvicorn app.main:app --reload
```

**3. Frontend**, from `frontend/`

```bash
npm install
npm run dev
---

## Adding documents from the command line

```bash
cd backend
python scripts/ingest.py ~/notes      # index a file or folder
python scripts/ingest.py --list       # see what's indexed
python scripts/search.py "a question" # search without generating an answer
```

Supports `.txt`, `.md`, `.pdf`, `.html` and `.rst`.

---

## How it works

```
your documents ──▶ split into passages ──▶ embedded ──▶ stored in ChromaDB
                                                              │
your question ──▶ embedded ──────────────────────────────────▶│
                                                              ▼
                                                    the closest passages
                                                              │
                 conversation history ────────────────────────┤
                                                              ▼
                                                      a cited answer
```

Embeddings run locally with `all-MiniLM-L6-v2`. Answers are generated locally
with Ollama. Conversations are stored in SQLite, so a thread survives a restart.

---

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

57 tests, a few seconds, no API key and no model download needed.

---

## Built with

Python · FastAPI · ChromaDB · sentence-transformers · SQLite · React ·
TypeScript · Vite

## License

MIT
