import os
from pathlib import Path
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

load_dotenv()

app = FastAPI(title="NOVA AI API", version="0.2.0")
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
    mode: Literal["demo", "provider", "native"]

CORE_PATH = Path(__file__).resolve().parents[1] / "nova_core.pt"
_core_instance = None
_core_load_error = None

def get_native_core():
    """Load the experimental checkpoint only when explicitly enabled."""
    global _core_instance, _core_load_error
    if _core_instance is not None:
        return _core_instance
    if _core_load_error is not None:
        return None
    if not CORE_PATH.is_file():
        _core_load_error = "checkpoint_missing"
        return None
    try:
        from app.nova_core import load_nova_core
        _core_instance = load_nova_core(CORE_PATH, device="cpu")
        return _core_instance
    except Exception as exc:
        # Keep the production chat alive if optional native dependencies fail.
        _core_load_error = type(exc).__name__
        return None

def generate_native_reply(message: str) -> str:
    model, vocabulary, device = get_native_core()
    from app.nova_core import generate_text
    generated = generate_text(model, vocabulary, message + "\nNOVA:", device, max_new_tokens=160)
    return generated[len(message):].strip()

@app.get("/health")
async def health():
    enabled = os.getenv("LLM_ENABLED", "false").lower() == "true"
    configured = bool(os.getenv("LLM_BASE_URL") and os.getenv("LLM_API_KEY") and os.getenv("LLM_MODEL"))
    native_requested = os.getenv("NOVA_CORE_CHAT_ENABLED", "false").lower() == "true"
    return {
        "status": "ok",
        "llm_enabled": enabled and configured,
        "native_requested": native_requested,
        "native_checkpoint_present": CORE_PATH.is_file(),
        "version": "0.2.0",
    }

@app.get("/api/core/status")
async def core_status():
    requested = os.getenv("NOVA_CORE_CHAT_ENABLED", "false").lower() == "true"
    if not requested:
        return {
            "enabled": False,
            "checkpoint_present": CORE_PATH.is_file(),
            "ready": False,
            "reason": "disabled_by_configuration",
        }
    instance = await run_in_threadpool(get_native_core)
    if instance is None:
        return {
            "enabled": True,
            "checkpoint_present": CORE_PATH.is_file(),
            "ready": False,
            "reason": _core_load_error or "load_failed",
        }
    return {"enabled": True, "checkpoint_present": True, "ready": True, "device": instance[2]}

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    native_enabled = os.getenv("NOVA_CORE_CHAT_ENABLED", "false").lower() == "true"
    if native_enabled:
        native = await run_in_threadpool(get_native_core)
        if native is not None:
            try:
                reply = await run_in_threadpool(generate_native_reply, req.message)
                if reply:
                    return ChatResponse(reply=reply, mode="native")
            except Exception:
                # A failed experimental generation must not take down the chat.
                pass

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
