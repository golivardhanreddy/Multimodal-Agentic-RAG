# Multimodal Agentic RAG

> Index text, web pages, PDFs, images, audio and video in one vector space, then ask questions and see which sources were used.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.9-3178C6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-7-646CFF?logo=vite&logoColor=white)


> **Important:** this is a local demo, not a production system. For uploaded files, the answering model receives only the title and notes, **not the file contents**. See [Limitations](#limitations-and-future-improvements).

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Project](#running-the-project)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Data Flow](#data-flow)
- [Storage](#storage)
- [AI Implementation](#ai-implementation)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Security](#security)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Overview

Text search alone cannot find a relevant image or audio clip. This project embeds every source with **Gemini Embedding 2**, so different media types can be ranked against one question. A **Google ADK** agent writes the answer from the retrieved evidence.

**Objectives**

- Show multimodal retrieval in a small, readable codebase.
- Show which sources were retrieved for each answer.
- Make the embedding space visible in 3D.

**Intended uses:** learning, demos and prototypes.

## Features

All features below are implemented.

| Feature | How it works | Where |
|---|---|---|
| Text ingestion | Splits text into 170-word chunks with a 35-word overlap and embeds each chunk | `rag_store.py` |
| URL ingestion | Downloads a page, removes scripts, styles, navigation, header and footer, keeps the first 12,000 characters | `server.py` |
| File ingestion | Embeds the file, then blends it (68%) with an embedding of its title and notes (32%) | `rag_store.py` |
| Retrieval | Cosine similarity over all chunks; keeps the best chunk per source | `rag_store.py` |
| Answering | A new ADK agent and session for each question | `server.py`, `agent.py` |
| Citations | Ranked sources shown in a panel next to the answer | `App.tsx` |
| 3D view | PCA projection of source and query vectors, drawn with Three.js | `rag_store.py`, `App.tsx` |
| Source removal | Deletes a source and all its chunks | `rag_store.py` |

**Example:** add a text note titled `Leave policy`, then ask `How many leave days do I get?`. The note appears in the citations with a similarity score.

The **Agent Trace** panel shows three fixed steps built by the backend. It is a summary, not a log of the agent's real tool calls.

## Architecture

```mermaid
flowchart TD
    U[User] --> FE[React and Vite frontend]
    FE -->|HTTP| API[FastAPI backend]
    API -->|URL sources| WEB[Public web page]
    API --> STORE[MultimodalRagStore in memory]
    STORE -->|Embed text and media| EMB[Gemini Embedding 2]
    STORE -->|Audio, video, large files| FILES[Gemini File API]
    FILES --> EMB
    API -->|Question and retrieved evidence| ADK[Google ADK agent]
    ADK --> LLM[gemini-3-flash-preview]
    API -->|Answer, matches, 3D points| FE
```

| Component | Responsibility |
|---|---|
| `frontend/src/App.tsx` | Source manager, question panel, answer, citations, trace and 3D view |
| `backend/server.py` | HTTP API, input checks, URL fetching, ADK run |
| `backend/rag_store.py` | Chunking, embedding, storage, search, PCA |
| `backend/app_state.py` | One shared store for the whole process |
| `backend/agentic_rag_agent/agent.py` | Agent prompt, model settings and tools |

![Original architecture diagram](assets/multimodal-agentic-rag-architecture.png)

## Technology Stack

| Category | Technology | Purpose |
|---|---|---|
| Languages | Python, TypeScript, CSS | Backend and frontend |
| Backend | FastAPI, Uvicorn, Pydantic, python-multipart | API, server, validation, uploads |
| AI | `google-genai`, `google-adk` | Embeddings and agent |
| Processing | NumPy, HTTPX, Beautiful Soup | PCA maths, URL download, HTML parsing |
| Frontend | React 19, Three.js, Lucide | UI, 3D view, icons |
| Build | Vite 7, `tsc` | Dev server, type check, bundle |
| Testing | `unittest` | Backend tests |

There is no database, container setup or CI configuration.

## Project Structure

```text
.
├── assets/
│   └── multimodal-agentic-rag-architecture.png
├── backend/
│   ├── agentic_rag_agent/
│   │   ├── __init__.py
│   │   └── agent.py                  # ADK agent definition
│   ├── app_state.py                  # Shared store instance
│   ├── rag_store.py                  # Ingestion, search, projection
│   ├── server.py                     # FastAPI entry point
│   ├── requirements.txt
│   ├── test_concurrent_requests.py
│   ├── test_projection.py
│   └── test_request_correctness.py
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   ├── styles.css
│   │   └── vite-env.d.ts
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── .gitignore
└── README.md
```

## Prerequisites

**Required**

- Python 3.10 or newer (checked with 3.12.3)
- Node.js `^20.19.0` or `>=22.12.0` (checked with 22.24.0) and npm
- Git
- A Google AI Studio API key with access to the Gemini models
- Internet access

**Optional**

- A browser with WebGL is needed for the 3D view.

Tested on Linux only (install, tests, build, server start). macOS and Windows are not verified. No GPU is needed because the models run on Google's servers.

## Installation

### 1. Clone

```bash
git clone https://github.com/golivardhanreddy/Multimodal-Agentic-RAG.git
cd Multimodal-Agentic-RAG
```

### 2. Backend

macOS or Linux:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
cd backend
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Frontend

From the repository root:

```bash
cd frontend
npm ci
```

No database setup or migration is needed.

## Configuration

| Variable | Used by | Purpose | Required | Default / example |
|---|---|---|---|---|
| `GOOGLE_API_KEY` | Backend | Embeddings and answers | **Yes** | `your-api-key` |
| `PORT` | Backend | Port for `python server.py` | No | `8897` |
| `ALLOWED_ORIGINS` | Backend | Comma-separated CORS origins | No | `http://localhost:5177,http://127.0.0.1:5177` |
| `ALLOW_PRIVATE_URLS` | Backend | `true` allows private and local URLs | No | unset |
| `VITE_API_URL` | Frontend | Backend address | No | `http://localhost:8897` |

**The backend does not load `.env` files.** Set its variables in the terminal that starts it.

```bash
export GOOGLE_API_KEY="your-api-key"          # macOS / Linux
```

```powershell
$env:GOOGLE_API_KEY = "your-api-key"          # Windows PowerShell
```

The frontend can read `frontend/.env` (ignored by Git):

```env
VITE_API_URL=http://localhost:8897
```

Never put the API key in a `VITE_` variable. Vite can expose those values to the browser.

## Running the Project

Use two terminals. Both commands below listen on your computer only.

**Terminal 1: backend** (virtual environment active, key set)

```bash
cd backend
uvicorn server:app --host 127.0.0.1 --port 8897
```

**Terminal 2: frontend**

```bash
cd frontend
npx vite --host 127.0.0.1
```

Open <http://localhost:5177>. Check the backend at <http://localhost:8897/health>. `"status": "ok"` means a key is set and ADK imported. It does **not** prove the key works.

`python server.py` and `npm run dev` also work, but both listen on **all network interfaces**. Read [Security](#security) first.

**Build the frontend**

```bash
npm run build      # output in frontend/dist
npm run preview    # local preview of the build; listens on all interfaces
```

The preview normally uses port 4173. Add that origin to `ALLOWED_ORIGINS`, or the browser will block API calls. No production deployment setup is included.

## Usage

1. Add a source using the **Text**, **URL** or **File** tab.
2. For files, write **notes that state the key facts**. The answer model reads these notes, not the file.
3. Ask a question in the **Q&A** panel.
4. Check the answer against the **Citations** panel.
5. Hover over points in the 3D view to inspect them.

### Command line (macOS / Linux)

```bash
# Add text
curl -X POST http://localhost:8897/sources/text \
  -H "Content-Type: application/json" \
  -d '{"title":"Note","text":"Cats sleep a lot."}'

# Add a web page
curl -X POST http://localhost:8897/sources/url \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com"}'

# Add a file
curl -X POST http://localhost:8897/sources/file \
  -F "file=@report.pdf" -F "title=Report" -F "notes=Summary of key facts"

# Ask
curl -X POST http://localhost:8897/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How much do cats sleep?","top_k":6}'
```

## API Reference

**No endpoint has authentication.** Interactive docs are at <http://localhost:8897/docs> (FastAPI default).

| Method | Path | Purpose | Input | Success | Errors |
|---|---|---|---|---|---|
| `GET` | `/health` | Setup status and counts | None | 200 | None handled |
| `GET` | `/space` | Sources, 3D points, recent events | None | 200 | None handled |
| `POST` | `/sources/text` | Add text | JSON: `title`, `text`, optional `modality` (`"text"`) | 200 | 400, 422 |
| `POST` | `/sources/url` | Fetch and add a page | JSON: `url`, optional `title` | 200 | 400, 422 |
| `POST` | `/sources/file` | Add a file | Multipart: `file`, optional `title`, `notes` | 200 | 400, 422 |
| `DELETE` | `/sources/{source_id}` | Remove a source | Path: `source_id` | 200 | 404 |
| `POST` | `/ask` | Answer a question | JSON: `question`, optional `top_k` (1 to 12, default 6) | 200 | 400, 422, 500, 503 |

JSON requests use `Content-Type: application/json`. Errors with a handled cause return:

```json
{ "detail": "Source not found." }
```

Status 422 is FastAPI's validation error, where `detail` is a list. A 500 returns plain text.

### Response examples

These shapes were captured with Gemini calls replaced by stubs. IDs, scores and answer text are illustrative.

`POST /sources/text`, `/sources/url`, `/sources/file`:

```json
{
  "source": {
    "id": "b2bc6d724c",
    "title": "Note",
    "modality": "text",
    "summary": "Cats sleep a lot.",
    "chunks": 1,
    "created_at": 1798031062.1,
    "metadata": {}
  },
  "space": { "...": "same shape as GET /space" }
}
```

For files, `metadata` holds `mime_type`, `bytes`, `embedding_path` and `annotation_blended`.

`GET /space`:

```json
{
  "sources": [],
  "points": [],
  "events": [],
  "provider": "gemini-embedding-2",
  "dimensions": 768,
  "model": "gemini-embedding-2",
  "projection": { "method": "pca_3d", "basis": "current source vectors plus active query when present" }
}
```

`GET /health` returns `status`, `adk`, `setup_error`, `sources`, `chunks`, `dimensions`, `provider`, `modalities`, `chunk_modalities` and `projection`. Here `sources` and `chunks` are counts.

`DELETE /sources/{source_id}` returns `{ "deleted": "<id>", "space": { } }`.

`POST /ask` returns:

```json
{
  "answer": "(model answer)",
  "matches": [
    {
      "id": "b2bc6d724c",
      "source_id": "b2bc6d724c",
      "title": "Note",
      "modality": "text",
      "text": "Cats sleep a lot.",
      "score": 1.0,
      "projection": { "x": -1.325, "y": 0.0, "z": 0.0 },
      "metadata": { "best_chunk": "b2bc6d724c-1", "chunk_index": 1 }
    }
  ],
  "query_point": { "...": "id, title, modality, projection, color, score, preview" },
  "trace": [ { "agent": "retrieval_tool", "status": "complete", "detail": "..." } ],
  "space": { "...": "same shape as GET /space" }
}
```

## Data Flow

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant A as FastAPI
    participant S as Store
    participant G as Gemini
    U->>F: Add a source
    F->>A: POST /sources/...
    A->>S: Validate and ingest
    S->>G: Embed
    G-->>S: Vectors
    S-->>F: Source and updated space
    U->>F: Ask a question
    F->>A: POST /ask
    A->>S: Search
    S->>G: Embed question
    G-->>S: Query vector
    S-->>A: Ranked matches and 3D points
    A->>G: Run ADK agent with the same matches
    G-->>A: Answer
    A-->>F: Answer, matches, trace, space
```

- **Validation:** Pydantic checks JSON bodies. URLs must be HTTP or HTTPS. Uploads are limited to 120 MB.
- **Atomic publishing:** a source and its chunks appear only after all embeddings succeed.
- **Concurrency:** blocking work runs in a thread pool, and embedding calls run outside the store lock.
- **Errors:** ingestion failures return 400. Failures during search or answering in `/ask` are mostly unhandled and return 500.

## Storage

There is **no database**. Data lives in Python lists and is lost on restart.

| Entity | Main fields | Relationship |
|---|---|---|
| `RackSource` | id, title, modality, summary, chunks, metadata | Has one or more chunks |
| `RackChunk` | id, source_id, text, vector (768 numbers), metadata | Belongs to one source |

- Search checks every chunk; there is no index.
- The last 80 events are kept, including question text.
- Original file bytes are not stored. Temporary files and Gemini File API uploads are deleted after embedding (remote deletion failures are recorded as events).

## AI Implementation

| Item | Value |
|---|---|
| Embedding model | `gemini-embedding-2`, 768 dimensions |
| Answer model | `gemini-3-flash-preview` (a preview model) |
| Temperature | 0.25 |
| Maximum output tokens | 900 |
| Agent tools | `inspect_embedding_space`, `retrieve_relevant_context` |
| Reranking | None |
| Evaluation of answer quality | None |

- The backend searches **once** per question. The agent's retrieval tool returns that fixed result, even if the agent passes a different query. The agent cannot search again or refine its query.
- The prompt asks for a short, grounded answer without raw citation IDs. This is an instruction, not a guarantee.
- Text is embedded with the prefix `task: retrieval document:`, questions with `task: question answering | query:`. Google's [Gemini Embedding 2 guide](https://developers.googleblog.com/building-with-gemini-embedding-2/) shows a `title: ... | text: ...` format for documents, so this is worth testing.
- Files over 18 MB, audio and video go through the Gemini File API, with up to 90 seconds of waiting for processing.

## Testing

From `backend/` with the virtual environment active:

```bash
python -m unittest discover -p 'test_*.py'
```

**Result on 23 December 2026:** 16 tests passed (Linux, Python 3.12.3, no API key).

| File | Covers |
|---|---|
| `test_projection.py` | PCA geometry, and ingestion and retrieval with an offline transport |
| `test_concurrent_requests.py` | Requests that overlap with slow embedding calls |
| `test_request_correctness.py` | Atomic ingestion, ADK session cleanup, upload handling |

Not covered: live Gemini calls, answer quality, URL safety and the frontend. `npm run build` succeeded, with a warning that the JavaScript bundle is over 500 kB.

## Troubleshooting

**Seen while checking this project**

| Symptom | Cause | Fix |
|---|---|---|
| `/health` shows `setup_required` | No API key | Set `GOOGLE_API_KEY`, then restart the backend |
| `/ask` returns 500 without a key | Search error is not handled | Same as above; check the backend log |
| Adding a source returns 400 about the key | No API key | Same as above |

**General suggestions (not reproduced)**

- **CORS error:** add your frontend address to `ALLOWED_ORIGINS`.
- **Port in use:** change the backend `--port` and set `VITE_API_URL` to match.
- **`ModuleNotFoundError: app_state`:** start the backend from inside `backend/`.
- **PowerShell blocks activation:** check your execution policy.
- **Audio or video upload fails on Windows:** the code reopens an open temporary file, which Windows usually blocks. Try WSL or Linux.
- **Model not found:** check Google's [deprecation page](https://ai.google.dev/gemini-api/docs/deprecations) and update the model name in `agent.py` or `rag_store.py`.

## Security

**Do not expose this application to the internet as it is.**

| Risk | Detail |
|---|---|
| No authentication | Anyone who can reach the API can add, read and delete data and spend your API quota |
| Open network binding | `python server.py` and the npm scripts listen on `0.0.0.0` |
| URL fetch bypass (SSRF) | Only the first URL is checked. A redirect can reach a local or private address. Reproduced with a mocked redirect |
| Shared data | All users share one index; `/space` shows source summaries and recent questions |
| No rate limits | Upload and question volume are unlimited |
| Vulnerable packages | `npm audit` on 23 December 2026 reported 10 issues (1 critical, 4 high), including in Vite |
| Data leaves your machine | Sources and questions are sent to Google |

CORS only restricts browsers. It is not access control. Keep keys out of Git.

# Limitations and Future Improvements

Current limitations

- Answers cannot read uploaded files.This includes `.txt` and `.md`. Only the title and notes reach the model.
- URL sources keep only the first 12,000 characters. There is no special handling for URLs that point to PDFs or other non-HTML content.
- Data is lost on restart.
- The agent cannot run a second search.
- The 3D view reduces 768 dimensions to 3, so distances are approximate. Points can move between questions.
- Python dependencies have minimum versions only, so installs can differ over time.

Possible improvements (none are implemented)

1. Extract text from documents and pass media to the answer model.
2. Check every redirect and add authentication.
3. Update frontend packages.
4. Add persistent storage with a vector database.
5. Return clear errors from `/ask`.
6. Add retrieval and answer evaluations.

## Contributing

1. Fork the repository.
2. Create a branch: `git checkout -b feature/short-description`.
3. Make focused changes.
4. Run the backend tests and `npm run build`.
5. Commit, push and open a pull request that explains the change and how you tested it.


## Acknowledgements
- [Gemini Embedding 2](https://developers.googleblog.com/building-with-gemini-embedding-2/) and the [Gemini API](https://ai.google.dev/gemini-api/docs)
- Google ADK, FastAPI, React, Vite, Three.js, Lucide, NumPy, HTTPX and Beautiful Soup
