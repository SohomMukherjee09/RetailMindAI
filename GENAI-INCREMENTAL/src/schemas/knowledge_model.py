from pydantic import BaseModel, Field


class KnowledgeQueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    source_types: list[str] | None = None
    top_k: int = Field(default=8, ge=1, le=20)
    session_id: str | None = None


class PersistentQueryRequest(BaseModel):
    user_id: int = Field(gt=0)
    chat_id: int = Field(gt=0)
    question: str = Field(min_length=1)
