from langchain_chroma import Chroma
from ingestion.indexer import embeddings
from retrieval.filters import build_filters


def retrieve_chunks(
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

    return vectorstore.similarity_search(
        query,
        k=k,
        filter=filters,
    )