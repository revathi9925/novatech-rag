"""PDF/TXT text extraction and page-aware chunking with overlap."""
from __future__ import annotations

import re


def extract_pages(file_bytes: bytes, filename: str) -> list[dict]:
    """Return [{'source', 'page', 'text'}] for a PDF or TXT file."""
    name = filename.lower()
    if name.endswith(".pdf"):
        import fitz  # PyMuPDF

        pages = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append({"source": filename, "page": i, "text": text})
        return pages
    text = file_bytes.decode("utf-8", errors="ignore").strip()
    return [{"source": filename, "page": 1, "text": text}] if text else []


def _clean(text: str) -> str:
    """Tidy extracted text but keep line breaks so lists and sections stay readable."""
    lines = []
    for line in text.replace("\r", "").split("\n"):
        line = " ".join(line.split())
        if re.fullmatch(r"[=\-_*#~ ]{3,}", line):  # decorative separator lines
            continue
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _split(text: str, size: int, overlap: int) -> list[str]:
    text = _clean(text)
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # snap to a word boundary
            cut = max(text.rfind("\n", start + size // 2, end),
                      text.rfind(" ", start + size // 2, end))
            end = cut if cut != -1 else end
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(pages: list[dict], chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    """Chunk each page separately so every chunk keeps its page number."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    out = []
    for p in pages:
        for j, piece in enumerate(_split(p["text"], chunk_size, overlap)):
            out.append({"source": p["source"], "page": p["page"], "chunk": j, "text": piece})
    return out
