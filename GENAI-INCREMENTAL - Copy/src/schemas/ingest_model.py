from pydantic import BaseModel
from config.settings import KnowledgeBase_doc_path
class IngestRequest(BaseModel):
    data_dir: str = KnowledgeBase_doc_path
    registry_path: str = "KnowledgeBase/metadata/documents_metadata.json"
    chunk_size: int = 500
    chunk_overlap: int = 50
