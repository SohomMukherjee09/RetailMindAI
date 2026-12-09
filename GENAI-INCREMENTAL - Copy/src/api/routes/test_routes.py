from fastapi import APIRouter
from services.ingestion_service import ingest_documents
from services.chunking_experiment_service import compare_chunking
from services.persistence_service import verify_persistence
from retrieval.dense_retriever import retrieve_chunks
router = APIRouter(prefix="/test")


@router.post("/ingest")
def test_ingest():
    return ingest_documents()


@router.post("/compare-chunking")
def test_compare_chunking():
    return compare_chunking()


@router.get("/verify-persistence")
def test_verify_persistence():
    return verify_persistence()

@router.get("/retrieve")
def test_retrieve(req:str):
    return retrieve_chunks(req)