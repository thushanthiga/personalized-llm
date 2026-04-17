"""
Ingestion pipeline: loads, parses, and chunks documents.
Supports: PDF, CSV, JSON, TXT, HTML (via URLs)
"""

import io
import csv
import json
import re
import textwrap
from typing import Optional
import httpx


CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 80   # overlap between chunks


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, source: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Split text into overlapping chunks."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # Try to break at sentence boundary
        if end < len(text):
            last_period = chunk.rfind(". ")
            if last_period > chunk_size // 2:
                end = start + last_period + 1
                chunk = text[start:end]
        chunks.append({
            "text": chunk.strip(),
            "source": source,
            "chunk_id": idx,
        })
        start = end - overlap
        idx += 1
    return chunks


# ── File parsers ─────────────────────────────────────────────────────────────

def _parse_txt(content: bytes, filename: str) -> list[dict]:
    text = content.decode("utf-8", errors="replace")
    return chunk_text(text, source=filename)


def _parse_pdf(content: bytes, filename: str) -> list[dict]:
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
        full_text = "\n\n".join(text_parts)
        return chunk_text(full_text, source=filename)
    except ImportError:
        raise RuntimeError("pdfplumber not installed. Run: pip install pdfplumber")


def _parse_csv(content: bytes, filename: str) -> list[dict]:
    text = content.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return []
    # Convert each row to readable text
    docs = []
    for i, row in enumerate(rows):
        row_text = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
        docs.append({
            "text": row_text,
            "source": f"{filename}:row{i+1}",
            "chunk_id": i,
        })
    return docs


def _parse_json(content: bytes, filename: str) -> list[dict]:
    data = json.loads(content.decode("utf-8"))
    # Handle list of objects (Q&A pairs, records, etc.)
    if isinstance(data, list):
        chunks = []
        for i, item in enumerate(data):
            text = json.dumps(item, ensure_ascii=False, indent=None)
            chunks.append({
                "text": text,
                "source": f"{filename}:item{i}",
                "chunk_id": i,
            })
        return chunks
    # Handle single object or nested
    text = json.dumps(data, ensure_ascii=False, indent=2)
    return chunk_text(text, source=filename)


def _parse_html(html: str, source: str) -> list[dict]:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
    except ImportError:
        # Fallback: strip tags with regex
        text = re.sub(r"<[^>]+>", " ", html)
    return chunk_text(text, source=source)


# ── Public API ────────────────────────────────────────────────────────────────

def ingest_file(content: bytes, suffix: str, filename: str) -> list[dict]:
    """Parse a file by extension and return chunks."""
    parsers = {
        ".pdf": _parse_pdf,
        ".txt": _parse_txt,
        ".md":  _parse_txt,
        ".csv": _parse_csv,
        ".json": _parse_json,
        ".jsonl": _parse_json,
    }
    parser = parsers.get(suffix)
    if not parser:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: {list(parsers)}")
    return parser(content, filename)


async def ingest_url(url: str) -> list[dict]:
    """Fetch a URL and extract text content."""
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        r = await client.get(url, headers={"User-Agent": "RAG-Bot/1.0"})
        r.raise_for_status()
        content_type = r.headers.get("content-type", "")
        if "json" in content_type:
            return _parse_json(r.content, source=url)
        return _parse_html(r.text, source=url)


def ingest_text(text: str, source: str = "manual") -> list[dict]:
    """Ingest raw text directly."""
    return chunk_text(text, source=source)
