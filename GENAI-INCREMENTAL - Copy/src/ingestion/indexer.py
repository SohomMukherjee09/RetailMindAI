from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
#  Check Re - Ingestion
load_dotenv()
embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        output_dimensionality=768,
)

def embedded_chunks(chunks):
    if not chunks:
        return []

    ids = [chunk.metadata["chunk_id"] for chunk in chunks]

    

    vectorstore = Chroma(
        collection_name="knowledgehub_claims",
        embedding_function=embeddings,
        persist_directory="./data/chroma",
    )

    vectorstore.add_documents(documents=chunks, ids=ids)
    return ids
