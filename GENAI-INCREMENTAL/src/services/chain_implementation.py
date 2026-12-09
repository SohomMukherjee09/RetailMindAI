from rag.chain import generate_answer
from retrieval.dense_retriever import retrieve_chunks
from retrieval.lexical import bm25_retrieve
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank_chunks


def hybrid_retrieve(question, top_k=5, **filters):
    dense_chunks = retrieve_chunks(
        question,
        k=8,
        **filters,
    )

    bm25_chunks = bm25_retrieve(
        question,
        k=8,
        **filters,
    )

    fused_chunks = reciprocal_rank_fusion(
        dense_chunks,
        bm25_chunks,
        rrf_k=60,
        top_k=8,
    )

    return rerank_chunks(
        question,
        fused_chunks,
        top_k=top_k,
    )


def chain_implement_with_hybrid_retrieve(
    question,
    top_k=5,
    **filters,
):
    chunks = hybrid_retrieve(
        question,
        top_k=top_k,
        **filters,
    )

    return generate_answer(question, chunks)


def chain_implement(question, top_k=8, **filters):
    chunks = retrieve_chunks(
        question,
        k=top_k,
        **filters,
    )

    return generate_answer(question, chunks)