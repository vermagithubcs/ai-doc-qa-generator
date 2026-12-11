# AI-Based Document Q&A Generator System

A full-stack **FastAPI (Python)** + **HTML/CSS/JavaScript** application that extracts text from uploaded documents (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`) or pasted notes, generates structured Q&A sets (`MCQ`, `Short Answer`, `True/False`), and provides grounded document chat with source citations.

## Tech Stack
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`static/`)
- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic (`app/main.py`)
- **Document Extraction:** `pypdf`, `python-docx`, overlapping chunking + BM25-style ranking (`app/extractor.py`)
- **AI Q&A Engine:** Google Gemini API + optional local Ollama + built-in Offline NLP Q&A generator (`app/ai_engine.py`)
- **Database:** SQLite (`data/docqa.db`) via `app/storage.py`

## Running Locally

```powershell
cd d:\NeetTestSeries\ai-doc-qa
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

### Optional AI API Key
The app works out-of-the-box with its built-in **Offline NLP Engine**. To enable Google Gemini generation:
1. Copy `.env.example` to `.env` and add `GEMINI_API_KEY=...`, **or**
2. Click **Configure Gemini Key** in the top-right corner of the web UI.

## Running Tests

```powershell
cd d:\NeetTestSeries\ai-doc-qa
.\.venv\Scripts\python.exe -m pytest -v
```
