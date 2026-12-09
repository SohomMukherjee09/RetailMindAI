from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from api.routes.knowledge import get_role
from database.connection import get_db
from database.models import Chat
from rag.chain import generate_answer, rewrite_question
from retrieval.filters import build_filters
from schemas.knowledge_model import PersistentQueryRequest
from services.chain_implementation import hybrid_retrieve


router = APIRouter(tags=["Knowledge"])


@router.post("/persistent-query")
def persistent_query(
    request: PersistentQueryRequest,
    db: Session = Depends(get_db),
    role: str = Depends(get_role),
):
    chat = db.query(Chat).filter(
        Chat.id == request.chat_id,
        Chat.user_id == request.user_id,
    ).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    history = chat.messages or []
    query = rewrite_question(request.question, history)
    chunks = hybrid_retrieve(query, role=role)
    result = generate_answer(request.question, chunks, history=history)

    chat.messages = history + [
        {"role": "user", "content": request.question},
        {"role": "assistant", "content": result["answer"]},
    ]
    db.commit()

    return {
        # "user_id": chat.user_id,
        # "chat_id": chat.id,
        "rewritten_query": query,
        "applied_filters": build_filters(role),
        **result
    }
