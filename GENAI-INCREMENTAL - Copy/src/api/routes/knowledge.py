import os

from fastapi import APIRouter, Depends, HTTPException
from services.chain_implementation import (
    chain_implement,
    chain_implement_with_hybrid_retrieve,
)
from services.evaluation_service import evaluate_retrieval

router = APIRouter(prefix="/knowledge")


def get_role():
    role = "claims_officer"

    if role not in ["claims_officer", "claims_reviewer"]:
        raise HTTPException(
            status_code=403,
            detail="Missing or unknown role",
        )

    return role


@router.post("/query")
def knowledge_query(ques: str, role: str = Depends(get_role)):
    return chain_implement(
        question=ques,
        role=role,
    )


@router.post("/hybrid-query-retrieval")
def hybrid_knowledge_query(
    ques: str,
    role: str = Depends(get_role),
):
    return chain_implement_with_hybrid_retrieve(
        question=ques,
        role=role,
    )


@router.post("/compare-hybrid-dense-bm25-retrieval")
def compare_retreiver(
    include_answers: bool = False,
    role: str = Depends(get_role),
):
    return evaluate_retrieval(
        include_answers=include_answers,
        role=role,
    )