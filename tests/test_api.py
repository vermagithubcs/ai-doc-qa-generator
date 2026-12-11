from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import storage
from app.main import app


@pytest.fixture(autouse=True)
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_docqa.db"
    monkeypatch.setattr(storage, "DB_PATH", db_file)
    storage.init_db()
    yield


def test_health_and_frontend():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["engines"]["offline_fallback"] is True

        home = client.get("/")
        assert home.status_code == 200
        assert "AI-Based Document Q&amp;A Generator" in home.text


def test_sample_document_generate_qa_ask_and_export():
    with TestClient(app) as client:
        sample = client.post("/api/documents/sample")
        assert sample.status_code == 200
        doc_id = sample.json()["document"]["id"]

        gen = client.post(
            f"/api/documents/{doc_id}/generate-qa",
            json={
                "count": 6,
                "question_type": "mixed",
                "difficulty": "all",
                "provider": "offline",
            },
        )
        assert gen.status_code == 200
        gen_body = gen.json()
        assert gen_body["count"] == 6
        assert gen_body["engine"] == "offline-nlp"
        q_types = {item["question_type"] for item in gen_body["qa_pairs"]}
        assert {"short_answer", "mcq", "true_false"}.issubset(q_types)

        ask = client.post(
            f"/api/documents/{doc_id}/ask",
            json={"question": "What is Retrieval-Augmented Generation?", "provider": "offline"},
        )
        assert ask.status_code == 200
        assistant = ask.json()["assistant_message"]
        assert "Retrieval-Augmented Generation" in assistant["content"] or "retrieval" in assistant["content"].lower()
        assert len(assistant["sources"]) >= 1

        for fmt in ("json", "markdown", "csv"):
            exp = client.get(f"/api/documents/{doc_id}/export?format={fmt}")
            assert exp.status_code == 200
            assert len(exp.text) > 20


def test_text_upload_and_file_upload_and_delete():
    with TestClient(app) as client:
        txt_res = client.post(
            "/api/documents/text",
            json={
                "title": "Photosynthesis Summary",
                "content": (
                    "Photosynthesis is the biological process by which green plants convert light energy "
                    "into chemical energy. Chlorophyll absorbs sunlight to synthesize glucose from carbon "
                    "dioxide and water, releasing oxygen as a byproduct."
                ),
            },
        )
        assert txt_res.status_code == 200
        doc_id = txt_res.json()["document"]["id"]

        file_res = client.post(
            "/api/documents/upload",
            files={"file": ("notes.md", b"# Topic\nFastAPI is a modern Python web framework for building APIs quickly.", "text/markdown")},
            data={"title": "FastAPI Notes"},
        )
        assert file_res.status_code == 200
        file_id = file_res.json()["document"]["id"]

        listed = client.get("/api/documents").json()["documents"]
        assert len(listed) == 2

        del_res = client.delete(f"/api/documents/{doc_id}")
        assert del_res.status_code == 200
        assert client.get(f"/api/documents/{doc_id}").status_code == 404
        assert client.delete(f"/api/documents/{file_id}").status_code == 200


def test_vercel_serverless_data_dir_and_routes(monkeypatch: pytest.MonkeyPatch):
    import tempfile
    from app import config
    from app.main import app as fastapi_app

    monkeypatch.setenv("VERCEL", "1")
    resolved = config._resolve_data_dir()
    assert str(resolved).startswith(tempfile.gettempdir())

    with TestClient(fastapi_app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/api/health").status_code == 200
        assert client.get("/favicon.ico").status_code == 204
