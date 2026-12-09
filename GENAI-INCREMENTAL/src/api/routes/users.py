from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from database.connection import Base, engine, get_db
from schemas.user_model import (
    CreateChatRequest,
    LoginRequest,
    MessageRequest,
    RegisterRequest,
)
from services import user_service


Base.metadata.create_all(engine)
router = APIRouter(tags=["Users and chats"])


@router.post("/users/register", status_code=201)
def register(request: RegisterRequest, db: Session = Depends(get_db)):
    return user_service.register(request, db)


@router.post("/users/login")
def login(request: LoginRequest, db: Session = Depends(get_db)):
    return user_service.login(request, db)


@router.post("/chats", status_code=201)
def create_chat(request: CreateChatRequest, db: Session = Depends(get_db)):
    return user_service.create_chat(request, db)


@router.get("/chats/{chat_id}")
def get_chat(chat_id: int, user_id: int, db: Session = Depends(get_db)):
    return user_service.get_chat(chat_id, user_id, db)


@router.post("/chats/{chat_id}/messages")
def add_message(
    chat_id: int,
    request: MessageRequest,
    db: Session = Depends(get_db),
):
    return user_service.add_message(chat_id, request, db)
