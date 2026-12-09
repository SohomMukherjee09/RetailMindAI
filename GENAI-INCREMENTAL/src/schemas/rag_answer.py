from pydantic import BaseModel
from schemas.citation import Citation


class RAGAnswer(BaseModel):
    answer: str
    citations: list[Citation] = []
    retrieved:list
    abstained: bool = False
