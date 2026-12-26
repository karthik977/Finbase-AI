from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)


class Citation(BaseModel):
    source: str
    title: str
    page: int
    section: str | None = None
    excerpt: str
    similarity: float


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    mode: Literal["gemini", "extractive", "abstain"]


class HealthResponse(BaseModel):
    status: Literal["ready", "needs_index"]
    indexed_chunks: int
    embedding_model: str
    answer_mode: Literal["gemini", "extractive"]
