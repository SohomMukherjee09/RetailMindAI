from fastapi import HTTPException
from sqlalchemy.orm import Session

from database.models import Chat, User
from schemas.user_model import (
    CreateChatRequest,
    LoginRequest,
    MessageRequest,
    RegisterRequest,
)


def chat_details(chat):
    return {
        "chat_id": chat.id,
        "user_id": chat.user_id,
        "title": chat.title,
        "messages": chat.messages,
    }


def find_chat(db, user_id, chat_id):
    chat = db.query(Chat).filter(
        Chat.id == chat_id,
        Chat.user_id == user_id,
    ).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


def register(request: RegisterRequest, db: Session):
    user = User(username=request.username, password=request.password)
    db.add(user)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(status_code=409, detail="Username already exists")
    db.refresh(user)
    return {"user_id": user.id, "username": user.username}


def login(request: LoginRequest, db: Session):
    user = db.query(User).filter(
        User.username == request.username,
        User.password == request.password,
    ).first()
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")

    return {"user_id": user.id, "username": user.username}


def create_chat(request: CreateChatRequest, db: Session):
    if not db.get(User, request.user_id):
        raise HTTPException(status_code=404, detail="User not found")

    chat = Chat(user_id=request.user_id, title=request.title)
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return chat_details(chat)


def get_chat(chat_id: int, user_id: int, db: Session):
    chat = find_chat(db, user_id, chat_id)
    return chat_details(chat)


def add_message(
    chat_id: int,
    request: MessageRequest,
    db: Session,
):
    chat = find_chat(db, request.user_id, chat_id)
    chat.messages = chat.messages + [{
        "role": request.role,
        "content": request.content,
    }]
    db.commit()
    db.refresh(chat)
    return chat_details(chat)
