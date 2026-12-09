from ingestion.loaders import load_documents
from ingestion.normalizer import normalise_documents
from ingestion.metadata import validate_metadata
from ingestion.chunking import chunk_documents
from ingestion.indexer import embedded_chunks
#  check which chunking is best and use that


def ingest_documents():
    # 1. Load
    raw_docs = load_documents()

    # 2. Normalise
    normalised_docs = normalise_documents(raw_docs)

    # 3. Validate metadata
    valid_docs = validate_metadata(normalised_docs)

    # 4. Chunk
    chunks = chunk_documents(valid_docs, chunk_size=500, chunk_overlap=100)

    # Embbed
    ids = embedded_chunks(chunks)

    return {
        "raw_pages_loaded": len(raw_docs),
        "normalised_pages": len(normalised_docs),
        "valid_pages": len(valid_docs),
        "total_chunks": len(chunks),
        "example_document": normalised_docs[0],
        "validate_metadata_output": valid_docs[0],
        "example_chunk": chunks[0],
        "chunk_output": ids,
    }
