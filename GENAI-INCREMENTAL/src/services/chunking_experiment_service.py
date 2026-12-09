from ingestion.loaders import load_documents
from ingestion.normalizer import normalise_documents
from ingestion.metadata import validate_metadata
from ingestion.chunking import chunk_documents


def _chunk_summary(chunks):
    lengths = [len(c.page_content) for c in chunks]
    return {
        "chunk_count": len(chunks),
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "avg_length": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "three_examples": [
            {"chunk_id": c.metadata.get("chunk_id"), "text": c.page_content}
            for c in chunks[:3]
        ],
    }


def compare_chunking():
    """Compare recursive chunking (500 vs 900) and semantic chunking on 2 policy docs."""
    raw_docs = load_documents()
    normalised_docs = normalise_documents(raw_docs)
    valid_docs = validate_metadata(normalised_docs)

    policy_docs = [
        d for d in valid_docs
        if d.metadata.get("document_id") in {"POL-001", "POL-002"}
    ]

    chunks_500 = chunk_documents(policy_docs, chunk_size=500, chunk_overlap=100)
    chunks_900 = chunk_documents(policy_docs, chunk_size=900, chunk_overlap=100)

    try:
        from langchain_experimental.text_splitter import SemanticChunker
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        sem_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
        sem_chunks = sem_splitter.split_documents(policy_docs)
        semantic_summary = _chunk_summary(sem_chunks)
    except Exception as exc:
        semantic_summary = {"skipped_reason": str(exc)}

    return {
        "documents": ["POL-001", "POL-002"],
        "recursive_500_overlap_100": _chunk_summary(chunks_500),
        "recursive_900_overlap_100": _chunk_summary(chunks_900),
        "semantic_chunking": semantic_summary,
    }