from __future__ import annotations

import io
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
}


def clean_text(raw: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_bytes(filename: str, content: bytes) -> tuple[str, int]:
    """Extract plain text and estimated page count from PDF, DOCX, or text files."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[Page {idx}]\n{page_text}")
        combined = clean_text("\n\n".join(pages))
        return combined, max(len(reader.pages), 1)

    if ext == ".docx":
        doc = DocxDocument(io.BytesIO(content))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        combined = clean_text("\n\n".join(parts))
        est_pages = max(1, math.ceil(len(combined.split()) / 350))
        return combined, est_pages

    if ext in {".txt", ".md", ".csv"}:
        try:
            decoded = content.decode("utf-8")
        except UnicodeDecodeError:
            decoded = content.decode("latin-1", errors="replace")
        combined = clean_text(decoded)
        est_pages = max(1, math.ceil(len(combined.split()) / 350))
        return combined, est_pages

    raise ValueError(f"Unsupported file type: {ext}")


def tokenize(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-]*", text.lower())
        if tok not in STOPWORDS and len(tok) > 1
    ]


def split_sentences(text: str) -> list[str]:
    """Split text into meaningful sentences, stripping page markers."""
    cleaned = re.sub(r"\[Page \d+\]\s*", "", text)
    # Split on sentence-ending punctuation followed by whitespace or newline
    raw_parts = re.split(r"(?<=[.!?])\s+|\n{2,}", cleaned)
    sentences = []
    for part in raw_parts:
        s = re.sub(r"\s+", " ", part).strip()
        if len(s) >= 25 and len(s.split()) >= 5:
            sentences.append(s)
    return sentences


def chunk_text(text: str, chunk_size: int = 220, overlap: int = 40) -> list[dict[str, Any]]:
    """Split text into overlapping word chunks for retrieval and prompting."""
    words = text.split()
    if not words:
        return []

    chunks: list[dict[str, Any]] = []
    step = max(chunk_size - overlap, 50)
    idx = 0
    chunk_num = 1
    while idx < len(words):
        window = words[idx : idx + chunk_size]
        chunk_str = " ".join(window)
        chunks.append(
            {
                "index": chunk_num,
                "text": chunk_str,
                "tokens": tokenize(chunk_str),
            }
        )
        if idx + chunk_size >= len(words):
            break
        idx += step
        chunk_num += 1
    return chunks


def rank_relevant_chunks(
    text: str, query: str, top_k: int = 4
) -> list[tuple[float, dict[str, Any]]]:
    """Rank chunks against a query using BM25-inspired term overlap."""
    chunks = chunk_text(text)
    if not chunks:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return [(1.0, c) for c in chunks[:top_k]]

    doc_freq: Counter[str] = Counter()
    for ch in chunks:
        for tok in set(ch["tokens"]):
            doc_freq[tok] += 1

    n_docs = len(chunks)
    avg_len = sum(len(c["tokens"]) for c in chunks) / max(n_docs, 1)
    k1 = 1.5
    b = 0.75

    scored: list[tuple[float, dict[str, Any]]] = []
    query_lower = query.lower().strip()

    for ch in chunks:
        tf = Counter(ch["tokens"])
        doc_len = max(len(ch["tokens"]), 1)
        score = 0.0
        for q_tok in query_tokens:
            freq = tf.get(q_tok, 0)
            if freq == 0:
                continue
            df = doc_freq.get(q_tok, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (doc_len / max(avg_len, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        # Phrase bonus
        if len(query_lower) > 5 and query_lower in ch["text"].lower():
            score += 3.0

        scored.append((score, ch))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]
