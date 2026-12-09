from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from config.settings import KnowledgeBase_doc_path


def load_documents(file_path: str | Path = KnowledgeBase_doc_path):
    dir_path = Path(file_path)
    if not dir_path.exists():
        raise FileNotFoundError(f"KnowledgeBase directory not found: {dir_path}")

    docs = []

    
    for file in sorted(dir_path.rglob("*.pdf")):
        
        pages = PyPDFLoader(str(file)).load()

        docs.extend(pages)

    return docs