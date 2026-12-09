from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def verify_persistence():
    """Reopen ChromaDB and retrieve one chunk from each source group."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        output_dimensionality=768,
    )
    vectorstore = Chroma(
        collection_name="knowledgehub_claims",
        embedding_function=embeddings,
        persist_directory="./data/chroma",
    )

    samples = {}
    for source_type, query in [
        ("policy", "comprehensive motor policy own damage"),
        ("sop", "new claim registration checklist"),
        ("historical_claim", "front bumper historical claim"),
    ]:
        results = vectorstore.similarity_search(query, k=1, filter={"source_type": source_type})
        if results:
            doc = results[0]
            samples[source_type] = {
                "text": doc.page_content[:200],
                "metadata": doc.metadata,
            }
        else:
            samples[source_type] = None

    return {
        "total_chunks_in_collection": vectorstore._collection.count(),
        "samples_by_source_type": samples,
    }
