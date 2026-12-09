from langchain_core.documents import Document


def reciprocal_rank_fusion(
    dense_chunks: list[Document],
    bm25_chunks: list[Document],
    rrf_k: int = 60,
    top_k: int = 8,
) -> list[Document]:
    """Fuse dense and BM25 results using Reciprocal Rank Fusion (k=60)."""


    scores= {}
    docs_by_id = {}

    for result_list in (dense_chunks, bm25_chunks):
        for rank, doc in enumerate(result_list, start=1):
            chunk_id = doc.metadata["chunk_id"]
            docs_by_id[chunk_id] = doc
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_k]
    return [docs_by_id[cid] for cid in ranked_ids]
