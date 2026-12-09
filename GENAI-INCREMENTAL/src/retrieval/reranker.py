from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_chunks(query: str, chunks: list[Document], top_k: int = 5) -> list[Document]:
   
    if not chunks:
        return []

    before_ids = [c.metadata.get("chunk_id", "") for c in chunks]
    scores = reranker.predict([(query, c.page_content) for c in chunks])

    ranked = sorted(zip(chunks, scores), key=lambda item: float(item[1]), reverse=True)[:top_k]
    reranked_docs = [doc for doc, _ in ranked]

    
    after_ids = [doc.metadata.get("chunk_id", "") for doc in reranked_docs]

    print(f"Rerank before: {before_ids}")
    print(f"Rerank after:  {after_ids}")
    return reranked_docs
