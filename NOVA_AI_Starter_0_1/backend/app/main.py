import os
from pathlib import Path
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="NOVA AI API", version="0.1.1")
origins = [x.strip() for x in os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:8080").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Message] = Field(default_factory=list, max_length=12)

class ChatResponse(BaseModel):
    reply: str
    mode: Literal["demo", "provider"]

@app.get("/health")
async def health():
    enabled = os.getenv("LLM_ENABLED", "false").lower() == "true"
    configured = bool(os.getenv("LLM_BASE_URL") and os.getenv("LLM_API_KEY") and os.getenv("LLM_MODEL"))
    return {"status": "ok", "llm_enabled": enabled and configured, "version": "0.1.1"}

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    enabled = os.getenv("LLM_ENABLED", "false").lower() == "true"
    base = os.getenv("LLM_BASE_URL", "").rstrip("/")
    key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL", "")
    if not (enabled and base and key and model):
        return ChatResponse(
            reply="Recebi sua mensagem. O servidor da NOVA está funcionando, mas ainda está em modo de demonstração. Configure um provedor de IA no servidor para ativar respostas inteligentes.",
            mode="demo",
        )
    messages = [{"role": m.role, "content": m.content} for m in req.history]
    messages.append({"role": "user", "content": req.message})
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": model, "messages": messages, "temperature": 0.7},
            )
            response.raise_for_status()
            data = response.json()
            reply = data["choices"][0]["message"]["content"]
            if not isinstance(reply, str) or not reply.strip():
                raise ValueError("Resposta vazia do provedor")
            return ChatResponse(reply=reply, mode="provider")
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        raise HTTPException(status_code=502, detail="Não foi possível obter resposta do provedor configurado.")

# Serve the PWA and API from the same origin, so the browser needs no hardcoded server URL.
frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
