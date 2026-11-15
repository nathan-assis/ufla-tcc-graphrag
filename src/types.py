from pydantic import BaseModel
from typing import TypedDict, TypeAlias


class Node(TypedDict):
    curso: str
    titulo: str
    autor: str
    orientador: str
    resumo: str
    url: str


class EdgeData(TypedDict):
    weight: float


Edge: TypeAlias = tuple[str, str, EdgeData]


class ChatRequest(BaseModel):
    message: str