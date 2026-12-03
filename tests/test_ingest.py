import fitz
import pytest

from rag.ingest import chunk_pages, extract_pages


def test_chunks_keep_page_numbers_and_overlap():
    pages = [{"source": "a.txt", "page": 7, "text": " ".join(f"w{i}" for i in range(300))}]
    chunks = chunk_pages(pages, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(c["page"] == 7 and len(c["text"]) <= 200 for c in chunks)
    # consecutive chunks share text (overlap)
    assert set(chunks[0]["text"].split()[-3:]) & set(chunks[1]["text"].split())


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_pages([{"source": "a", "page": 1, "text": "x"}], 100, 100)


def test_pdf_extraction_gives_one_entry_per_page():
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "first page about retrieval")
    doc.new_page().insert_text((72, 72), "second page about chunking")
    pages = extract_pages(doc.tobytes(), "x.pdf")
    assert [p["page"] for p in pages] == [1, 2]
    assert "chunking" in pages[1]["text"]


def test_empty_text_gives_no_pages():
    assert extract_pages(b"   ", "empty.txt") == []
