from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from BelgeNavi import build_app, run

app = FastAPI(title="BelgeNavi")
graph = build_app()


class Ask(BaseModel):
    query: str
    lang: Literal["auto", "tr", "en", "ar"] = "auto"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask):
    return run(body.query, graph, body.lang)
