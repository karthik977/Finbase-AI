# FinBase AI Support

A polished customer-support assistant for the six FinBase financial policy PDFs supplied with the ARTH Python Full Stack Developer assignment. It retrieves evidence from those documents, returns page-level citations and abstains when the available evidence is weak.

## What it does

- Ingests and indexes all six supplied PDF knowledge-base documents.
- Extracts text with page tracking, cleans it, and builds overlapping, page-aware chunks.
- Embeds chunks and questions with `sentence-transformers/all-MiniLM-L6-v2`.
- Stores embeddings and metadata in a local SQLite vector store and ranks results with cosine similarity plus a small lexical signal.
- Requires either a 0.65 cosine score or 0.40 key-term overlap before answering; generic brand and phrasing words do not count as evidence.
- Uses Gemini for concise, constrained generation when `GEMINI_API_KEY` is configured. Without a key, it returns relevant evidence sentences instead of inventing a model answer.
- Shows citations, excerpts, document names, page numbers and match scores in the support UI.
- Provides a small retrieval evaluation set and focused backend tests.

## Architecture

```mermaid
flowchart LR
  PDF[6 policy PDFs] --> Extract[PyMuPDF extraction by page]
  Extract --> Clean[Normalize and chunk with overlap]
  Clean --> Embed[all-MiniLM-L6-v2 embeddings]
  Embed --> SQLite[(SQLite vector store)]
  User[Customer question] --> QEmbed[Query embedding]
  QEmbed --> Retrieve[Cosine + lexical retrieval]
  SQLite --> Retrieve
  Retrieve --> Gate{Evidence threshold}
  Gate -->|Weak evidence| Abstain[Safe abstention]
  Gate -->|Relevant evidence| LLM[Gemini or evidence-only answer]
  LLM --> Response[Answer and source citations]
  Abstain --> Response
  Response --> UI[React support interface]
```

## Project structure

```text
backend/
  app/                 FastAPI API, PDF ingestion, retrieval and answer generation
  data/                Six assignment PDFs
  tests/               Focused RAG tests
  requirements.txt
  .env.example
evaluation/
  questions.json       Six answerable questions and one unsupported question
frontend/
  src/                 React chat UI
Dockerfile             Single-container production build (API serves the React app)
render.yaml            Render deployment blueprint
```

## Run locally

Requirements: Python 3.11+, Node.js 20+, npm, and an internet connection for the first embedding-model download.

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Optionally add your own Gemini API key to `backend/.env`. The backend loads it automatically; keys are not needed for retrieval or evidence-only answers.

```powershell
python -m app.ingestion
uvicorn app.main:app --reload
```

The first index build downloads the embedding model and may take a few minutes. The resulting SQLite index is generated in `backend/vector_store/` and should not be committed. Re-run ingestion after changing source PDFs or chunking settings.

### Frontend

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The dev server proxies `/api` requests to FastAPI on port 8000.

## API

FastAPI serves interactive OpenAPI documentation at `http://localhost:8000/docs`.

- `GET /api/health` — index status, chunk count, and active answer mode.
- `GET /api/sources` — indexed PDF inventory.
- `POST /api/chat` — question, optional recent conversation history, answer, grounding flag, mode and page citations.

Example:

```json
{
  "message": "What are the foreclosure charges for a personal loan?",
  "history": []
}
```

## Technical decisions

- **PDF extraction:** PyMuPDF preserves original page numbers for citations. PDF text/table extraction is imperfect, so financial figures and tabular answers should be checked against the supplied pages.
- **Chunking:** chunks are page-bounded, paragraph-aware and capped at 1,050 characters, with a 180-character overlap to retain nearby policy context. Metadata includes source PDF, title, page and detected section heading.
- **Embeddings:** the compact MiniLM sentence-transformer model runs locally and does not require a paid embedding API. Its first run downloads the model from Hugging Face.
- **Vector storage:** SQLite keeps the assignment self-contained; normalized float vectors are cosine-ranked at query time with a lexical signal to help with exact financial terms and identifiers.
- **Generation:** Gemini 4 Hydrogen is optional and receives retrieved excerpts only, with instructions to preserve conditions, avoid unsupported claims and abstain. The API never returns a fabricated success answer when evidence retrieval fails. Without Gemini, answers are assembled from matching evidence sentences.
- **Limitations:** a local SQLite scan is appropriate for these six small documents but not a high-volume production vector database. Section labeling, PDF table preservation, retrieval thresholds and answer quality require evaluation against the original pages.

## Evaluation

With the backend dependencies installed and the document index built:

```powershell
cd backend
python -m app.evaluate
pytest
```

The evaluation reports Recall@K, mean reciprocal rank, top-1 citation-source accuracy, expected-answer fact coverage, and unsupported-question abstention accuracy. Expected-fact coverage is a phrase check, not proof that an answer contains no extra incorrect claims. Manually review the response and cited page for each test, especially amounts, time periods, fees, and table-derived rules. Record measured results only; do not claim unrun scores.

Latest local run: **7 questions** (6 answerable, 1 unsupported), with **1.000** retrieval Recall@K, MRR, top-1 source accuracy, expected-fact coverage, all-facts accuracy, and unsupported-abstention accuracy. The focused backend suite passes **9 tests**. These are small-fixture metrics, not a guarantee of production accuracy.

## Presentation script (about 3–4 minutes)

- **0:00–0:25 — Problem:** “FinBase AI Support answers customer questions from the six policy PDFs in the assignment. It cites the source document and page, and it abstains when the documents do not support an answer.”
- **0:25–1:15 — Architecture:** “The FastAPI backend extracts text page by page with PyMuPDF, creates overlapping chunks, embeds them locally with MiniLM, and stores the vectors and metadata in SQLite. At question time, hybrid similarity and lexical retrieval find evidence. An evidence threshold gates the answer; Gemini is optional, while the default path selects facts from the retrieved text. React presents the answer with its citations.”
- **1:15–2:25 — Demonstration:** Ask for the credit-card annual fees and cashback benefits. Show the Neo, Luxe, and Metal details, then open the cited PDF page to verify the values. Ask whether FinBase offers a 30-year home loan and show that the assistant declines to invent an answer. Briefly point out the source/page citations and responsive chat UI.
- **2:25–3:15 — Evaluation:** “The seven-question fixture covers six supported questions and one unsupported question. The latest run reports 1.000 on retrieval Recall@K, MRR, top-1 source accuracy, expected-fact coverage, all-facts accuracy, and unsupported-abstention accuracy. These are phrase-based checks on a small fixture, so they do not prove every generated statement is correct.”
- **3:15–3:40 — Trade-offs and close:** “SQLite keeps this assignment easy to run locally, but it is not intended for a high-volume production corpus. PDF table extraction and financial facts still need human verification. The project includes setup, tests, evaluation, and deployment scaffolding; publishing it requires the owner's GitHub and hosting accounts.”

## Deployment

The included `Dockerfile` builds the frontend and serves it and the API together. The Render blueprint uses a free web service without a persistent disk to avoid deployment charges. The service may sleep, and its SQLite index and model cache are ephemeral; after a restart it rebuilds the index from the PDFs, so the first request may be slow. For durable production use, choose a paid plan and attach persistent storage. `GEMINI_API_KEY` is optional; set it in the deployment dashboard only if you want Gemini-generated prose. After deployment, verify `/api/health`, `/docs`, the chat UI and an unsupported question.

## Assignment submission checklist

- [x] Create the [FinBase AI GitHub repository](https://github.com/karthik977/Finbase-AI) and push this source tree, including the six assignment PDFs.
- [x] Build the index, run the backend tests and evaluation, and verify the card-fee answer and citations against the source PDF.
- [ ] Deploy and verify the public application URL. The Render blueprint uses an ephemeral free instance.
- [x] Record a short UI demo and prepare the narration script below. The clip is a silent walkthrough, not the narrated assignment explanation.
- [ ] Record and share a narrated video under five minutes explaining the architecture, choices, evaluation, limitations and live demonstration.
- [ ] Submit the repository, public app and video links through the NxtWave submission form.

## Environment variables

See [`backend/.env.example`](backend/.env.example). Do not commit `.env` or API keys.
