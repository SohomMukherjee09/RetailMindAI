# from langchain_core.document_loaders import 
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
def load_data(file_path):
    dir_path = Path(file_path)
    docs = []
    for file in dir_path.rglob("*.pdf"):
        pages = PyPDFLoader(str(file)).load()
        docs.extend(pages)

    return docs



