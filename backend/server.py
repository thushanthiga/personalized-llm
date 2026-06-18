"""
RAG-SLM Backend Server
FastAPI server that handles: model selection, document ingestion,
vector search, and streaming chat with locally hosted SLMs via Ollama.
"""

import os
import json
import asyncio
import httpx
from datetime import datetime
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ingest import ingest_file, ingest_url, ingest_text
from retriever import Retriever
from sql_agent import SQLAgent
from web_search import AsyncWebSearch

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
        "options": {"temperature": 0.1, "num_ctx": 4096},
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
    """Classify the user query as 'sql', 'rag', or 'web'."""
    prompt = (
        f"You are a router. Decide if this question should be answered by querying the SQL database, searching local documents (RAG), or searching the web for real-time info.\n\n"
        f"Database Context:\n{schema_context}\n\n"
        f"Question: {message}\n"
        f"Output ONLY one word: 'sql', 'rag', or 'web' (for current events, news, or general real-time knowledge)."
    )
    res = await generate_ollama_nonstream(model, [{"role": "user", "content": prompt}], "You are a specialized routing assistant.")
    res = res.strip().lower()
    if "sql" in res: return "sql"
    if "web" in res: return "web"
    return "rag"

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
    current_time = datetime.now().strftime("%A, %B %d, %Y %I:%M %p")

    if mode == "auto":
        # Always use the smart classifier to decide between SQL, RAG, and Web
        schema_context = sql_agent_instance.get_schema_context() if sql_agent_instance.engine else "No database connected."
        mode = await classify_query(req.model, req.message, schema_context)
        # Note: If classify_query returns 'sql' but no engine, it will fall through to error below

    if mode == "sql":
        if not sql_agent_instance.engine:
            raise HTTPException(status_code=400, detail="No database connected.")
            
        schema_context = sql_agent_instance.get_schema_context()
        sql_prompt = (
            f"You are a SQL generator for a recruitment database. Based on the schema context below, generate ONLY a valid SQL SELECT query to answer the user's question.\n\n"
            f"Schema Context:\n{schema_context}\n\n"
            f"Question: {req.message}\n"
            f"Rules:\n"
            f"1. Output ONLY the SQL string.\n"
            f"2. Use exact table and column names.\n"
            f"3. Do not include any explanations, markers, or preamble.\n"
        )
        
        # 1. Ask Model for SQL query
        raw_query = await generate_ollama_nonstream(req.model, [{"role":"user", "content": sql_prompt}], "You are a specialized SQL generator.")
        clean_query = sql_agent_instance.clean_sql(raw_query)
        
        # 2. Execute it via SQLAgent (which runs safety checks)
        exec_result = sql_agent_instance.execute_query(clean_query)
        
        # Self-correction loop: if a column was missing, try one more time with the hint
        if "Execution Error: Missing column" in exec_result:
            retry_msg = (
                f"The previous query failed with this error: {exec_result}\n"
                f"Please generate the CORRECTED SQL SELECT query using only the available columns listed in the error. Output ONLY the SQL."
            )
            raw_query = await generate_ollama_nonstream(req.model, [{"role":"user", "content": retry_msg}], "You are a SQL debugger.")
            clean_query = sql_agent_instance.clean_sql(raw_query)
            exec_result = sql_agent_instance.execute_query(clean_query)

        # 3. Stream final natural language response based on the DB result
        final_system = (
            "You are a helpful database assistant. Use the provided SQL result to answer the user's question directly. "
            "CRITICAL: Never tell the user to 'run the query' themselves. You have already run it. Just give them the information."
        )
        final_prompt = (
            f"User Question: {req.message}\n"
            f"Generated Query: {clean_query}\n"
            f"Database Result: {exec_result}\n\n"
            f"Final Answer:"
        )
        messages = [{"role": "user", "content": final_prompt}]
        
        async def sql_event_stream():
            # Send the (possibly corrected) query as a source
            yield f"data: {json.dumps({'type': 'sources', 'sources': [{'source': 'Auto-Generated SQL', 'text': clean_query, 'score': 'DB'}]})}\n\n"
            async for chunk in stream_ollama(req.model, messages, final_system):
                yield chunk
                
        return StreamingResponse(sql_event_stream(), media_type="text/event-stream")

    # 1. Retrieve relevant context
    context_docs = []
    is_web = (mode == "web")
    
    # --- MULTI-AGENT ROUTER ---
    is_weather = any(k in req.message.lower() for k in ["weather", "temp", "climate", "rain", "forecast"])
    is_date_time = any(k in req.message.lower() for k in ["date", "time", "clock", "what day", "what month", "today"])
    
    context_docs = []
    agent_name = "General"

    if is_web:
        # 1. TIME AGENT (Strictly local, no web)
        if is_date_time and not is_weather:
            agent_name = "Time Agent"
            is_web = False # Stop web search
            print(f"--- ROUTING TO: {agent_name} (Using System Clock) ---")
        
        # 2. WEATHER AGENT (Forced reputable domains)
        elif is_weather:
            agent_name = "Weather Agent"
            web_engine = AsyncWebSearch(max_results=req.top_k)
            # Add site: restrictions to the query to force reputable domains
            weather_query = f"{req.message} site:weather.com OR site:accuweather.com OR site:bbc.com"
            context_docs = await web_engine.search_and_read(weather_query, max_read=2)
            print(f"--- ROUTING TO: {agent_name} (Forcing Reputable Domains) ---")

        # 3. GENERAL WEB AGENT
        else:
            agent_name = "Web Agent"
            web_engine = AsyncWebSearch(max_results=req.top_k)
            # Subject locking for follow-ups
            search_query = req.message
            if req.history:
                first_msg = next((m["content"] for m in req.history if m["role"] == "user"), "")
                search_query = f"{req.message} regarding {first_msg}"
            
            context_docs = await web_engine.search_and_read(search_query, max_read=2)
            print(f"--- ROUTING TO: {agent_name} (Deep Scrape) ---")

    if mode == "rag" or mode == "auto":
        context_docs = retriever.query(req.message, collection=req.collection, top_k=req.top_k)
        
        # Fallback to web if no RAG results or scores are not high enough
        # Raised threshold to 0.5 to be more skeptical of old documents for potential web queries
        max_score = max([d["score"] for d in context_docs]) if context_docs else 0
        if max_score < 0.5:
            is_web = True

    if is_web and not context_docs and not is_date_time:
        # Fallback if specific agent failed to find docs
        web_engine = AsyncWebSearch(max_results=req.top_k)
        context_docs = await web_engine.search_and_read(req.message, max_read=1)

    context_text = "\n\n---\n\n".join(
        f"[Source {i+1}: {d['source']}]\n{d['text']}" for i, d in enumerate(context_docs)
    )

    # 2. Build system prompt
    time_context = (
        f"--- SYSTEM CLOCK ---\n"
        f"Current Time: {current_time}\n"
        f"Rule: Trust this clock over any conflicting dates in documents or search results.\n"
        f"--------------------\n\n"
    )
    
    default_base = (
        "You are a helpful assistant that answers questions based on the provided context. "
        "Be concise, accurate, and conversational."
    )
    if is_web:
        default_base = (
            "You are a ChatGPT-style Research Assistant. Your goal is to provide a comprehensive, structured answer based on the search results. "
            f"--- CRITICAL INSTRUCTIONS FOR RESPONSE ---\n"
            f"1. You are a PURE ANSWER MACHINE. Provide ONLY the direct answer.\n"
            f"2. TRUST THE SYSTEM CLOCK: Today is {current_time}. If any search results mention a different date (like March or April), THEY ARE WRONG. Ignore them completely.\n"
            f"3. FOLLOW-UP PRIORITY: Pay absolute attention to the user's latest request.\n"
            f"4. INLINE CITATIONS: Use [1], [2], etc. to cite your sources.\n"
            f"5. NO META-TALK: No 'Based on...', no 'The user asked...'.\n"
            f"6. BE CONCISE: Give the answer in one or two short sentences."
        )
    
    base_system = req.system_prompt or default_base
    system = time_context + base_system

    # 3. Build message history
    # For small models, limit history when doing heavy web-search to avoid context overflow
    history_limit = 5 if is_web else 10
    messages = []
    for turn in req.history[-history_limit:]:
        # SANITIZE: Ensure content exists and is a string to avoid 400 errors
        content = turn.get("content")
        if content and isinstance(content, str) and content.strip():
            messages.append({"role": turn["role"], "content": content.strip()})
        
    # Inject context into the user's current message
    user_content = f"[SYSTEM: Today is {current_time}]\n\n{req.message}"
    if context_text:
        header = "VERIFIED WEB CONTEXT:" if is_web else "LOCAL DOCUMENT CONTEXT:"
        instruction = (
            f"Using the verified context below, answer the user's question directly. "
            f"IMPORTANT: Today's date is {current_time}. "
            "Ignore any historical data or social media posts. Focus on facts and numbers (like temperatures or rates)."
        )
        user_content = (
            f"--- {header} ---\n"
            f"{context_text}\n"
            f"---------------------\n\n"
            f"RULE: Be a PURE ANSWER MACHINE. No meta-talk. No hashtags.\n"
            f"USER QUESTION: {req.message}"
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
