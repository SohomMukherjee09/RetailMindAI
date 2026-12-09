from typing import Literal
from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=128)


class CreateChatRequest(BaseModel):
    user_id: int = Field(gt=0)
    title: str = Field(default="New chat", min_length=1, max_length=100)


class MessageRequest(BaseModel):
    user_id: int = Field(gt=0)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)
