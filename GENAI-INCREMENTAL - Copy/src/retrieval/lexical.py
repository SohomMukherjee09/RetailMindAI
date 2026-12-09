from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from ingestion.indexer import embeddings
from retrieval.filters import build_filters


def _tokenize(text):
    return text.lower().split()


def bm25_retrieve(
    query,
    k=8,
    source_types=None,
    role=None,
    department=None,
    effective_date=None,
    version=None,
):
    filters = build_filters(
        role=role,
        source_types=source_types,
        department=department,
        effective_date=effective_date,
        version=version,
    )

    vectorstore = Chroma(
        collection_name="knowledgehub_claims",
        embedding_function=embeddings,
        persist_directory="./data/chroma",
    )

    stored = vectorstore.get(
        where=filters,
        include=["documents", "metadatas"],
    )

    texts = stored["documents"]
    metadatas = stored["metadatas"]

    if not texts:
        return []

    bm25 = BM25Okapi([_tokenize(text) for text in texts])
    scores = bm25.get_scores(_tokenize(query))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )[:k]

    return [
        Document(
            page_content=texts[index],
            metadata=metadatas[index],
        )
        for index in ranked_indices
    ]