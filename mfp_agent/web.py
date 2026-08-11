from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import MyFitnessPalAgent
from .config import get_config

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    session_id: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    agent = MyFitnessPalAgent()
    await agent.start()
    app.state.agent = agent
    app.state.sessions = {}
    try:
        yield
    finally:
        await agent.close()


app = FastAPI(title="MyFitnessPal Agent", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, object]:
    settings = app.state.agent.settings
    return {
        "status": "ok",
        "mode": settings.mode,
        "model": settings.model,
        "multimodality": settings.multimodality,
        "tools": app.state.agent.tool_names,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    session_id = request.session_id or str(uuid4())
    history = app.state.sessions.get(session_id, [])
    try:
        answer, updated = await app.state.agent.ask(
            request.message, history, session_id=session_id
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    app.state.sessions[session_id] = updated
    return ChatResponse(answer=answer, session_id=session_id)


def main() -> None:
    web = get_config().web
    uvicorn.run(
        "mfp_agent.web:app",
        host=web.host,
        port=web.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
