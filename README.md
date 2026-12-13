# RAG-Chatbox

A retrieval-augmented chat agent that answers questions about your own documents
and remembers the conversation.

Point it at a folder of notes, PDFs or web pages. It splits them into passages,
embeds them locally, and stores them in a vector database. Questions are answered
from the passages that actually match, with a citation on every claim — and if
nothing matches, it says so instead of guessing.

**Status: complete.** Index your documents, then chat with them in the browser —
answers stream in with a citation on every claim, and each thread is remembered.

---

## Why this exists

Most RAG demos glue a vector store to an LLM and stop there. The parts that
decide whether the thing is actually usable get skipped: what happens when a
question matches nothing, how a follow-up question gets interpreted, whether
re-indexing a folder duplicates everything. This project takes those seriously.

---

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/hinnaparwezuc/RAG-Chatbox.git
cd RAG-Chatbox

python -m venv .venv
source .venv/bin/activate          # Windows: source .venv/Scripts/activate

cd backend
pip install -r requirements.txt
pip install -r requirements-embeddings.txt
```

Index some documents and query them:

```bash
python scripts/ingest.py ~/notes
python scripts/search.py "what did I write about caching"
```

Output looks like this:

```
2 passage(s) for 'what did I write about caching':

[1] architecture.md  chunk 3
    84% ################
    Cache invalidation happens on write, not on a timer, because stale
    reads were the larger of the two problems here.
```

Other commands:

```bash
python scripts/ingest.py --list        # what's indexed
python scripts/ingest.py --reset       # drop the index
python scripts/search.py "query" --full --top-k 10
```

### Talking to your documents

Generation runs locally by default, so there is nothing to sign up for. Install
[Ollama](https://ollama.com), then pull a model:

```bash
ollama pull llama3.2:3b
```

Start the server from `backend/`:

```bash
uvicorn app.main:app --reload
```

It serves on `http://127.0.0.1:8000`, with interactive API docs at `/docs`.

### The web interface

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Threads and documents on the left, the
conversation in the middle, and the passages behind each answer on the right —
click any citation number in the text to highlight the passage it came from.

For a single-process deployment, build the frontend instead and let the API
serve it. `uvicorn` picks up `frontend/dist` automatically if it exists, so
everything runs on port 8000:

```bash
cd frontend && npm run build
```

### Driving it from the command line

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message": "what did I write about caching?"}'
```

The response is a Server-Sent Event stream. A `sources` event arrives first,
carrying the retrieved passages, then one `token` event per fragment of the
answer, then `done`. Passing the `conversation_id` from the `start` event back
on your next request continues the same thread, with history and all.

### Using Claude instead

A 3B model running on a laptop writes noticeably worse answers than a frontier
model, and is less reliable about citation format. To switch, put an Anthropic
key in `.env`:

```bash
cp .env.example .env
```

```
LLM_BACKEND=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

Roughly a cent per question at current Sonnet pricing. Nothing else changes —
both backends implement the same two-method protocol, so the agent cannot tell
them apart.

### Running without the model download

`sentence-transformers` pulls in PyTorch, around 1 GB. To skip it while trying
things out, use the hash-based embedding backend:

```bash
EMBEDDING_BACKEND=hash python scripts/ingest.py ~/notes
```

Retrieval quality drops a lot — relevance scores will look low — but the whole
pipeline runs. This is what the test suite and CI use.

---

## Configuration

Copy `.env.example` to `.env` and edit. Every value has a working default except
the API key, which is only needed once the chat layer lands.

| Variable | Default | What it does |
| --- | --- | --- |
| `LLM_BACKEND` | `ollama` | `ollama` runs locally and free; `anthropic` calls the API |
| `OLLAMA_MODEL` | `llama3.2:3b` | Local model used for answers |
| `ANTHROPIC_API_KEY` | — | Only needed when `LLM_BACKEND=anthropic` |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Model that writes answers |
| `EMBEDDING_BACKEND` | `sentence-transformers` | Or `hash` to skip the download |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Runs locally, no API cost |
| `CHUNK_SIZE` | `900` | Max characters per passage |
| `CHUNK_OVERLAP` | `150` | Characters carried between passages |
| `TOP_K` | `5` | Passages retrieved per question |
| `MAX_DISTANCE` | `0.75` | Cosine distance past which a passage is dropped |
| `HISTORY_WINDOW` | `12` | Messages replayed as conversation history |
| `DATA_DIR` | `./data` | Where the index and conversations live |

`.env` is gitignored. `.env.example` is the template, and every value in it has
a working default — you only need a `.env` at all if you want to change something.

---

## How it works

```
documents ──▶ loaders ──▶ chunking ──▶ embeddings ──▶ ChromaDB
                                                          │
question ──▶ embeddings ─────────────────────────────────▶│
                                                          ▼
                                                    top-k passages
                                                          │
            conversation history (SQLite) ────────────────┤
                                                          ▼
                                                    cited answer
```

| Module | Responsibility |
| --- | --- |
| `app/config.py` | Settings from `.env`, validated at startup |
| `app/loaders.py` | txt, md, pdf, html, rst → plain text |
| `app/chunking.py` | Split on natural boundaries, with overlap |
| `app/embeddings.py` | Local model, or hash fallback, behind one protocol |
| `app/vectorstore.py` | ChromaDB wrapper, persisted to disk |
| `app/ingest.py` | load → chunk → embed → upsert, with dedup |
| `app/memory.py` | Conversation history in SQLite |
| `app/llm.py` | Ollama and Anthropic backends, behind one protocol |
| `app/prompts.py` | The three system prompts a turn can use |
| `app/rag.py` | The agent loop: rewrite, retrieve, stream, persist |
| `app/main.py` | FastAPI app, chat served as Server-Sent Events |
| `app/deps.py` | Wiring, overridable in tests |
| `frontend/src/useChat.ts` | Conversation state and the streaming turn |
| `frontend/src/format.tsx` | Markdown subset rendered to React, never raw HTML |
| `frontend/src/components/` | Threads, transcript, evidence rail, composer |
| `scripts/ingest.py` | Indexing CLI |
| `scripts/search.py` | Retrieval-only CLI, for checking relevance |

---

## Design decisions

**Chunks break on meaning, not on a character count.** Splitting every N
characters cuts sentences in half and produces passages that embed poorly. The
chunker tries paragraphs first, then sentences, and only falls back to a hard
slice when a single sentence exceeds the budget. Overlap carries the tail of one
chunk into the next, so a fact that straddles a boundary stays findable from
either side.

**Re-indexing is cheap.** Chunk IDs are content hashes of `source + index +
text`. Re-ingest an unchanged file and every ID already exists, so nothing is
written. Edit one paragraph and only the chunks that changed are re-embedded.

**Two embedding backends behind one protocol.** The real one runs
all-MiniLM-L6-v2 locally, so embedding costs nothing and needs no network. The
hash backend is a deterministic bag-of-words with no dependencies, which lets the
test suite and CI run in seconds without a gigabyte of PyTorch. `Embedder` is a
`Protocol`, so neither implementation inherits anything — swapping them is a
config string.

**Irrelevant passages are dropped, not ranked.** A vector search always returns
something. Without a distance cutoff, a question about an unrelated topic gets
answered from whatever happened to be closest, which is how RAG systems end up
confidently wrong. `MAX_DISTANCE` discards anything too far away, so the honest
answer — nothing here matches — is available.

**Conversation ordering uses a sequence, not a timestamp.** Messages written in
the same second have identical timestamps, and ordering by them scrambled
transcripts: an answer could sort before its own question. Messages carry an
autoincrement `seq` and are ordered by that. This was a real bug, caught by a
test that writes twenty messages in a tight loop.

---

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

57 tests, around five seconds, no API key and no model download required. The
embedding model and Claude are both replaced by fakes, which is what the
`Embedder` and `LanguageModel` protocols exist for.

They cover the claims the project rests on: no chunk ever exceeds its size
budget, no content is lost in chunking, re-ingesting a file adds nothing,
unrelated queries return no passages, conversation history survives a restart in
the right order, citations arrive before the first token of the answer, and a
failed query rewrite degrades retrieval instead of breaking the turn.

Linting and formatting:

```bash
ruff check .
ruff format --check .
```

CI runs all of this on every push.

---

## Roadmap

- [x] Document loaders for txt, md, pdf, html
- [x] Boundary-aware chunking with overlap
- [x] Local embeddings with an offline fallback
- [x] ChromaDB vector store with content-hash dedup
- [x] Ingestion and search CLIs
- [x] SQLite conversation memory
- [x] Agent loop — follow-up rewriting, citation prompting, streaming
- [x] HTTP API with Server-Sent Events
- [x] Web chat interface

The piece that ties memory to retrieval is follow-up rewriting. "What about the
second one?" is a useless embedding query on its own; it gets rewritten into a
standalone question using the conversation history before anything is retrieved.

---

## License

MIT
