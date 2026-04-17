"""
RAG-SLM Backend Server
FastAPI server that handles: model selection, document ingestion,
vector search, and streaming chat with locally hosted SLMs via Ollama.
"""

import os
import json
import asyncio
import httpx
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ingest import ingest_file, ingest_url, ingest_text
from retriever import Retriever
from sql_agent import SQLAgent

app = FastAPI(title="RAG-SLM API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
retriever = Retriever()
sql_agent_instance = SQLAgent()


# ── Root ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "title": "RAG-SLM API",
        "description": "Backend for Local AI Chatbot with Knowledge Distillation.",
        "endpoints": {
            "web_ui": "http://localhost:3000",
            "api_docs": "http://localhost:8000/docs",
            "health": "/api/health"
        }
    }


# ── Models ──────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    model: str
    collection: str = "default"
    top_k: int = 4
    system_prompt: Optional[str] = None
    history: list = []
    mode: str = "auto"


class IngestURLRequest(BaseModel):
    url: str
    collection: str = "default"


class IngestTextRequest(BaseModel):
    text: str
    source_name: str = "manual"
    collection: str = "default"

class IngestDBRequest(BaseModel):
    db_uri: str
    extra_context: Optional[str] = ""

class MySQLConnectRequest(BaseModel):
    host: str
    port: int = 3306
    user: str
    password: str
    database: str
    extra_context: Optional[str] = ""


# ── Ollama helpers ───────────────────────────────────────────────────────────

async def list_ollama_models() -> list[dict]:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{OLLAMA_BASE}/api/tags")
            r.raise_for_status()
            return r.json().get("models", [])
    except Exception:
        return []


async def stream_ollama(model: str, messages: list, system: str) -> AsyncGenerator[str, None]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": 0.7, "num_ctx": 4096},
    }
    if system:
        payload["system"] = system

    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream("POST", f"{OLLAMA_BASE}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                    if chunk.get("done"):
                        yield f"data: {json.dumps({'type': 'done'})}\n\n"
                except json.JSONDecodeError:
                    pass

async def generate_ollama_nonstream(model: str, messages: list, system: str) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 4096},
    }
    if system:
        payload["system"] = system

    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{OLLAMA_BASE}/api/chat", json=payload)
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "")

async def classify_query(model: str, message: str, schema_context: str) -> str:
    """Classify the user query as 'sql' or 'rag' based on DB context."""
    prompt = (
        f"You are a router. Based on the Database Schema and Documentation below, decide if this question should be answered by querying the SQL database or searching through general documents.\n\n"
        f"Database Context:\n{schema_context}\n\n"
        f"Question: {message}\n"
        f"Output ONLY one word: 'sql' (if it requires specific DB lookups/stats) or 'rag' (if it is a general question or about documents)."
    )
    res = await generate_ollama_nonstream(model, [{"role": "user", "content": prompt}], "You are a specialized routing assistant.")
    res = res.strip().lower()
    return "sql" if "sql" in res else "rag"

# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/api/models")
async def get_models():
    """List all locally available Ollama models."""
    models = await list_ollama_models()
    return {"models": models}


@app.get("/api/collections")
async def get_collections():
    """List all document collections in the vector store."""
    return {"collections": retriever.list_collections()}


@app.post("/api/ingest/file")
async def ingest_file_route(
    file: UploadFile = File(...),
    collection: str = Form("default"),
):
    """Ingest a file (PDF, CSV, JSON, TXT) into the vector store."""
    content = await file.read()
    suffix = Path(file.filename).suffix.lower()
    try:
        chunks = ingest_file(content, suffix, file.filename)
        count = retriever.add_documents(chunks, collection=collection)
        return {"message": f"Ingested {count} chunks from {file.filename}", "collection": collection}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ingest/url")
async def ingest_url_route(req: IngestURLRequest):
    """Scrape and ingest content from a URL."""
    try:
        chunks = await ingest_url(req.url)
        count = retriever.add_documents(chunks, collection=req.collection)
        return {"message": f"Ingested {count} chunks from {req.url}", "collection": req.collection}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ingest/text")
async def ingest_text_route(req: IngestTextRequest):
    """Ingest raw text directly."""
    try:
        chunks = ingest_text(req.text, source=req.source_name)
        count = retriever.add_documents(chunks, collection=req.collection)
        return {"message": f"Ingested {count} chunks", "collection": req.collection}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/ingest/db")
async def ingest_db_route(req: IngestDBRequest):
    """Connect to an external database via SQLAlchemy URI."""
    try:
        msg = sql_agent_instance.connect(req.db_uri, extra_context=req.extra_context)
        return {"message": msg, "collection": "sql_db"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/connect/mysql")
async def connect_mysql_route(req: MySQLConnectRequest):
    """Connect to a MySQL database via individual credentials."""
    from urllib.parse import quote_plus
    try:
        # Build pymysql URI — password is URL-encoded for special chars
        uri = (
            f"mysql+pymysql://{req.user}:{quote_plus(req.password)}"
            f"@{req.host}:{req.port}/{req.database}"
        )
        msg = sql_agent_instance.connect(uri, extra_context=req.extra_context)
        return {"message": msg, "host": req.host, "database": req.database}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    RAG or Text-to-SQL chat endpoint with optional automatic routing.
    """
    mode = req.mode
    if mode == "auto" and sql_agent_instance.engine:
        # Automatic routing if DB exists
        schema_context = sql_agent_instance.get_schema_context()
        mode = await classify_query(req.model, req.message, schema_context)

    if mode == "sql":
        if not sql_agent_instance.engine:
            raise HTTPException(status_code=400, detail="No database connected.")
            
        schema_context = sql_agent_instance.get_schema_context()
        sql_prompt = (
            f"You are a SQL generator. Based on the schema and documentation below, generate ONLY a valid SQL SELECT query to answer the user's question.\n"
            f"Database Context:\n{schema_context}\n\n"
            f"Question: {req.message}\n"
            f"Output ONLY the SQL string. Do not use Markdown formatting or backticks. Do not explain anything."
        )
        
        # 1. Ask Model for SQL query
        raw_query = await generate_ollama_nonstream(req.model, [{"role":"user", "content": sql_prompt}], "You are a specialized SQL generator. Output exact queries only.")
        clean_query = raw_query.replace("```sql", "").replace("```", "").strip()
        
        # 2. Execute it via SQLAgent (which runs safety checks)
        exec_result = sql_agent_instance.execute_query(clean_query)
        
        # 3. Stream final natural language response based on the DB result
        final_prompt = (
            f"The user asked: {req.message}\n"
            f"I ran this SQL query: {clean_query}\n"
            f"The DB returned:\n{exec_result}\n\n"
            f"Based on these results, provide a conversational and helpful answer to the user's original question."
        )
        messages = [{"role": "user", "content": final_prompt}]
        
        async def sql_event_stream():
            yield f"data: {json.dumps({'type': 'sources', 'sources': [{'source': 'Generated SQL', 'text': clean_query, 'score': 'DB'}]})}\n\n"
            async for chunk in stream_ollama(req.model, messages, "You are a helpful database assistant."):
                yield chunk
                
        return StreamingResponse(sql_event_stream(), media_type="text/event-stream")

    # 1. Retrieve relevant context
    context_docs = retriever.query(req.message, collection=req.collection, top_k=req.top_k)
    context_text = "\n\n---\n\n".join(
        f"[Source: {d['source']}]\n{d['text']}" for d in context_docs
    )

    # 2. Build system prompt
    system = req.system_prompt or (
        "You are a helpful assistant that answers questions based on the provided context. "
        "Be concise, accurate, and conversational. If the answer is not in the context, say so honestly."
    )

    # 3. Build message history
    messages = []
    for turn in req.history[-10:]:  # last 10 turns for context window
        messages.append({"role": turn["role"], "content": turn["content"]})
        
    # Inject context into the user's current message instead of system prompt
    # to ensure small models reliably pay attention to it.
    user_content = req.message
    if context_text:
        user_content = (
            f"Context information is below.\n"
            f"---------------------\n"
            f"{context_text}\n"
            f"---------------------\n"
            f"Given the context information and no prior knowledge, answer the following question:\n"
            f"{req.message}"
        )
        
    messages.append({"role": "user", "content": user_content})

    # 4. Stream response
    async def event_stream():
        # Send retrieved sources first
        sources = [{"text": d["text"][:200], "source": d["source"], "score": d["score"]} for d in context_docs]
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
        # Stream tokens
        async for chunk in stream_ollama(req.model, messages, system):
            yield chunk

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.delete("/api/collection/{name}")
async def delete_collection(name: str):
    """Delete a document collection."""
    retriever.delete_collection(name)
    return {"message": f"Deleted collection '{name}'"}


@app.get("/api/health")
async def health():
    models = await list_ollama_models()
    return {
        "status": "ok",
        "ollama": len(models) > 0,
        "model_count": len(models),
        "collections": retriever.list_collections(),
    }
