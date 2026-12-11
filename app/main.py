from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.ai_engine import (
    answer_document_question,
    generate_qa_pairs,
    get_engine_status,
)
from app.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES, STATIC_DIR
from app.extractor import clean_text, extract_text_from_bytes
from app.storage import (
    add_chat_message,
    create_document,
    delete_document,
    delete_qa_pair,
    get_document,
    init_db,
    list_documents,
    replace_or_append_qa_pairs,
)

SAMPLE_DOCUMENT_TITLE = "Introduction to Artificial Intelligence & RAG Systems"
SAMPLE_DOCUMENT_TEXT = """Artificial Intelligence (AI) refers to the simulation of human intelligence processes by computer systems, including learning, reasoning, and self-correction. Modern AI relies heavily on Machine Learning (ML), a subset of AI where algorithms improve automatically through experience and training data without being explicitly programmed for every rule.

Deep Learning is a specialized branch of Machine Learning that uses multi-layered artificial neural networks to model complex patterns in text, images, and audio. Large Language Models (LLMs) such as Google Gemini are transformer-based deep learning models trained on vast corpora to understand and generate human-like language.

Retrieval-Augmented Generation (RAG) is an architectural pattern that combines an information retrieval system with a generative language model. First, source documents such as PDFs, DOCX files, or Markdown notes are extracted and divided into overlapping text chunks. Next, a search or ranking mechanism such as BM25 or vector embeddings retrieves the most relevant chunks for a user query. Finally, the retrieved context is supplied to the AI model so that its generated answers remain grounded in the actual document rather than relying solely on parametric memory.

Document Question-and-Answer (Q&A) Generators automate assessment creation and knowledge extraction. They can produce multiple-choice questions (MCQs), True/False verification items, and short-answer conceptual questions directly from study material. Effective Q&A systems cite exact source excerpts, minimize hallucinations, and allow learners to export study sets into formats such as JSON, Markdown, and CSV.
"""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="AI-Based Document Q&A Generator System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextDocumentRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=160)
    content: str = Field(..., min_length=30)


class GenerateQARequest(BaseModel):
    count: int = Field(default=6, ge=1, le=20)
    question_type: Literal["mixed", "short_answer", "mcq", "true_false"] = "mixed"
    difficulty: Literal["all", "easy", "medium", "hard"] = "all"
    topic_focus: str = Field(default="", max_length=200)
    replace_existing: bool = False
    provider: Literal["auto", "gemini", "ollama", "offline"] = "auto"


class AskQuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    provider: Literal["auto", "gemini", "ollama", "offline"] = "auto"


@app.get("/api/health")
async def health():
    status = await get_engine_status()
    return {"status": "ok", "engines": status}


@app.get("/api/documents")
def api_list_documents():
    return {"documents": list_documents()}


@app.post("/api/documents/sample")
def api_create_sample_document():
    doc = create_document(
        title=SAMPLE_DOCUMENT_TITLE,
        filename="sample-ai-rag-guide.txt",
        file_type="txt",
        page_count=1,
        content=clean_text(SAMPLE_DOCUMENT_TEXT),
    )
    return {"document": doc}


@app.post("/api/documents/text")
def api_create_text_document(payload: TextDocumentRequest):
    cleaned = clean_text(payload.content)
    if len(cleaned) < 30:
        raise HTTPException(status_code=422, detail="Document text is too short.")
    doc = create_document(
        title=payload.title.strip(),
        filename="pasted-notes.txt",
        file_type="txt",
        page_count=1,
        content=cleaned,
    )
    return {"document": doc}


@app.post("/api/documents/upload")
async def api_upload_document(
    file: UploadFile = File(...),
    title: str = Form(default=""),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 15 MB limit.")

    try:
        text, page_count = extract_text_from_bytes(file.filename, raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse document: {exc}") from exc

    if len(text) < 20:
        raise HTTPException(
            status_code=422,
            detail="Could not extract enough readable text from this file.",
        )

    doc_title = title.strip() or Path(file.filename).stem.replace("-", " ").replace("_", " ").strip()
    doc = create_document(
        title=doc_title or file.filename,
        filename=file.filename,
        file_type=ext.lstrip("."),
        page_count=page_count,
        content=text,
    )
    return {"document": doc}


@app.get("/api/documents/{doc_id}")
def api_get_document(doc_id: str):
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document": doc}


@app.delete("/api/documents/{doc_id}")
def api_delete_document(doc_id: str):
    deleted = delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True}


@app.post("/api/documents/{doc_id}/generate-qa")
async def api_generate_qa(
    doc_id: str,
    payload: GenerateQARequest,
    x_gemini_key: str = Header(default=""),
):
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    items, engine = await generate_qa_pairs(
        doc["content"],
        title=doc["title"],
        count=payload.count,
        question_type=payload.question_type,
        difficulty=payload.difficulty,
        topic_focus=payload.topic_focus,
        api_key_override=x_gemini_key,
        provider=payload.provider,
    )

    saved = replace_or_append_qa_pairs(
        doc_id,
        items,
        replace=payload.replace_existing,
    )
    return {"qa_pairs": saved, "engine": engine, "count": len(saved)}


@app.delete("/api/documents/{doc_id}/qa/{qa_id}")
def api_delete_qa_pair(doc_id: str, qa_id: str):
    deleted = delete_qa_pair(doc_id, qa_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Q&A item not found.")
    return {"deleted": True}


@app.post("/api/documents/{doc_id}/ask")
async def api_ask_document(
    doc_id: str,
    payload: AskQuestionRequest,
    x_gemini_key: str = Header(default=""),
):
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    user_msg = add_chat_message(doc_id, "user", payload.question.strip(), engine="user")
    result = await answer_document_question(
        doc["content"],
        title=doc["title"],
        question=payload.question.strip(),
        api_key_override=x_gemini_key,
        provider=payload.provider,
    )
    assistant_msg = add_chat_message(
        doc_id,
        "assistant",
        result["answer"],
        sources=result.get("sources") or [],
        engine=result.get("engine", "offline-nlp"),
    )
    return {"user_message": user_msg, "assistant_message": assistant_msg}


@app.get("/api/documents/{doc_id}/export")
def api_export_qa(
    doc_id: str,
    format: Literal["json", "markdown", "csv"] = Query(default="json"),
):
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    qa_pairs = doc["qa_pairs"]
    safe_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in doc["title"]).strip("_") or "document"

    if format == "json":
        payload = json.dumps(
            {
                "document": {
                    "id": doc["id"],
                    "title": doc["title"],
                    "filename": doc["filename"],
                    "word_count": doc["word_count"],
                },
                "qa_pairs": qa_pairs,
            },
            indent=2,
        )
        return Response(
            content=payload,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{safe_slug}_qa.json"'},
        )

    if format == "markdown":
        lines = [f"# Q&A Set: {doc['title']}", ""]
        for idx, qa in enumerate(qa_pairs, start=1):
            lines.append(f"## {idx}. {qa['question']}")
            lines.append(f"- **Type:** `{qa['question_type']}` | **Difficulty:** `{qa['difficulty']}`")
            if qa.get("options"):
                lines.append("- **Options:**")
                for opt in qa["options"]:
                    lines.append(f"  - {opt}")
            lines.append(f"- **Answer:** {qa['answer']}")
            if qa.get("explanation"):
                lines.append(f"- **Explanation:** {qa['explanation']}")
            if qa.get("source_excerpt"):
                lines.append(f"- **Source Excerpt:** > {qa['source_excerpt']}")
            lines.append("")
        md_text = "\n".join(lines)
        return Response(
            content=md_text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_slug}_qa.md"'},
        )

    # CSV export
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        ["Index", "Type", "Difficulty", "Question", "Options", "Answer", "Explanation", "Source Excerpt", "Engine"]
    )
    for idx, qa in enumerate(qa_pairs, start=1):
        writer.writerow(
            [
                idx,
                qa["question_type"],
                qa["difficulty"],
                qa["question"],
                " | ".join(qa.get("options") or []),
                qa["answer"],
                qa.get("explanation", ""),
                qa.get("source_excerpt", ""),
                qa.get("engine", ""),
            ]
        )
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_slug}_qa.csv"'},
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/")
def serve_frontend():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Frontend not found. Place static/index.html."})
    return FileResponse(index_path)
