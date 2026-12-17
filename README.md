
# RAG Chatbox

A full-stack, locally hosted retrieval-augmented generation (RAG) application that enables users to ask questions about their documents and receive answers supported by source citations.

Built with FastAPI, React, ChromaDB, and Ollama, the application runs locally without requiring external LLM API keys.

## Key Features

- Semantic document search using vector embeddings
- Source-grounded responses with citations
- Interactive chat interface with an evidence panel
- Persistent conversation history using SQLite
- Local LLM inference through Ollama
- Document ingestion supporting TXT, Markdown, PDF, HTML, and RST
- 57 automated backend tests

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[Document Processing]
    B --> C[Text Embeddings]
    C --> D[(ChromaDB)]
    E[User Query] --> F[Semantic Retrieval]
    D --> F
    F --> G[Retrieved Context]
    G --> H[Ollama LLM]
    I[(SQLite Conversation History)] --> H
    H --> J[Response with Citations]
```

## Technical Stack

| Component | Technology |
| --- | --- |
| Backend | Python, FastAPI |
| Frontend | React, TypeScript, Vite |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers |
| Language Model | Ollama, Llama 3.2 |
| Data Persistence | SQLite |
| Testing | pytest |

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js 18+
- Ollama

### Installation

```bash
git clone https://github.com/hinnaparwezuc/RAG-Chatbox.git
cd RAG-Chatbox

python -m venv .venv
source .venv/bin/activate

cd backend
pip install -r requirements.txt -r requirements-embeddings.txt
```

For Windows, activate the environment using:

```bash
.venv\Scripts\activate
```

Download the language model:

```bash
ollama pull llama3.2:3b
```

### Run the Application

Start Ollama:

```bash
ollama serve
```

Start the backend from `backend/`:

```bash
uvicorn app.main:app --reload
```

Start the frontend from `frontend/`:

```bash
npm install
npm run dev
```

## Document Ingestion

From the backend directory:

```bash
python scripts/ingest.py ~/notes
python scripts/ingest.py --list
python scripts/search.py "a question"
```

## Testing

The backend includes 57 automated tests that run without external API keys or model downloads.

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

## Future Improvements

- Retrieval quality benchmarking
- Citation accuracy evaluation
- Response latency measurement
- Improved handling of insufficient source information

## License

MIT
