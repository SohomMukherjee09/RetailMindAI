from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split validated documents into chunks and attach deterministic chunk IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)

    doc_counters = {}


    for chunk in chunks:
        doc_id = chunk.metadata.get("document_id", "unknown")
        index = doc_counters.get(doc_id, 0)
        doc_counters[doc_id] = index + 1

        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{doc_id}-chunk-{index}"

    return chunks
