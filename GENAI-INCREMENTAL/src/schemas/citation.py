from pydantic import BaseModel


class Citation(BaseModel):
    document_id: str
    source_type: str
    page: int | None = None
    chunk_id: str | None = None
