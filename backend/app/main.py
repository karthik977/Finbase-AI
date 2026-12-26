import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import EMBEDDING_MODEL, GEMINI_API_KEY, PROJECT_DIR, VECTOR_DB_PATH
from app.rag import get_rag_service
from app.schemas import ChatRequest, ChatResponse, HealthResponse
from app.vector_store import VectorStore


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(
    title="FinBase Support API",
    description="Citation-grounded financial customer support powered by RAG.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store = VectorStore(VECTOR_DB_PATH)
    count = store.count()
    return HealthResponse(
        status="ready" if count else "needs_index",
        indexed_chunks=count,
        embedding_model=EMBEDDING_MODEL,
        answer_mode="gemini" if GEMINI_API_KEY else "extractive",
    )


@app.get("/api/sources")
def sources() -> list[dict]:
    return VectorStore(VECTOR_DB_PATH).sources()


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    store = VectorStore(VECTOR_DB_PATH)
    if not store.count():
        raise HTTPException(
            status_code=503,
            detail="The knowledge base is not indexed yet. Run `python -m app.ingestion` from backend/.",
        )
    try:
        result = await get_rag_service().answer(request.message, request.history)
    except Exception as error:
        logger.exception("Failed to answer a customer-support question")
        raise HTTPException(
            status_code=502,
            detail="The support answer service is temporarily unavailable. Please try again.",
        ) from error
    return ChatResponse(**result)


frontend_dist = PROJECT_DIR / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
