from __future__ import annotations

import json
import random
import re
from collections import Counter
from typing import Any

import httpx

from app.config import GEMINI_API_KEY, GEMINI_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL
from app.extractor import STOPWORDS, rank_relevant_chunks, split_sentences, tokenize


def _extract_json_block(raw: str) -> Any:
    """Parse JSON from an LLM response, stripping markdown code fences if present."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        text = fence_match.group(1).strip()
    return json.loads(text)


async def _call_gemini(prompt: str, api_key: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.35,
            "maxOutputTokens": 4096,
        },
    }
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(
            url,
            params={"key": api_key},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise ValueError("Gemini returned an empty response.")
    return text


async def _call_ollama(prompt: str) -> str:
    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    text = (data.get("response") or "").strip()
    if not text:
        raise ValueError("Ollama returned an empty response.")
    return text


def _normalize_qa_item(raw: dict[str, Any], engine: str) -> dict[str, Any]:
    q_type = str(raw.get("question_type") or "short_answer").lower().strip()
    if q_type not in {"short_answer", "mcq", "true_false"}:
        q_type = "short_answer"

    difficulty = str(raw.get("difficulty") or "medium").lower().strip()
    if difficulty not in {"easy", "medium", "hard"}:
        difficulty = "medium"

    options = raw.get("options") or []
    if not isinstance(options, list):
        options = []
    options = [str(opt).strip() for opt in options if str(opt).strip()]

    return {
        "question": str(raw.get("question") or "").strip(),
        "answer": str(raw.get("answer") or "").strip(),
        "question_type": q_type,
        "difficulty": difficulty,
        "options": options,
        "correct_option": raw.get("correct_option"),
        "explanation": str(raw.get("explanation") or "").strip(),
        "source_excerpt": str(raw.get("source_excerpt") or "").strip(),
        "engine": engine,
    }


def _collect_candidate_terms(text: str, sentences: list[str]) -> list[str]:
    """Collect meaningful domain terms, numbers, and capitalized phrases for distractors."""
    terms: list[str] = []
    # Multi-word capitalized phrases (e.g., "Machine Learning", "FastAPI")
    cap_phrases = re.findall(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,2}\b", text)
    for phrase in cap_phrases:
        if phrase.lower() not in STOPWORDS and len(phrase) >= 3:
            terms.append(phrase)

    # High-frequency content tokens
    freq = Counter(tokenize(text))
    for word, _ in freq.most_common(60):
        if len(word) >= 4:
            terms.append(word.capitalize() if word.isalpha() else word)

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for t in terms:
        key = t.lower()
        if key not in seen:
            seen.add(key)
            unique.append(t)
    return unique


def _score_sentence(sentence: str, doc_freq: Counter[str], topic_tokens: set[str]) -> float:
    tokens = tokenize(sentence)
    if not tokens:
        return 0.0
    score = sum(1.0 / max(doc_freq.get(t, 1), 1) for t in set(tokens))
    # Bonus for definitional / explanatory markers
    lower = sentence.lower()
    for cue in (" is ", " are ", " refers to ", " defined as ", " means ", " because ", " enables ", " consists of "):
        if cue in lower:
            score += 1.5
    if re.search(r"\b\d+(?:\.\d+)?%?\b", sentence):
        score += 0.8
    if topic_tokens:
        overlap = len(set(tokens) & topic_tokens)
        score += overlap * 3.0
    # Prefer balanced sentence lengths
    word_len = len(sentence.split())
    if 10 <= word_len <= 36:
        score += 1.0
    return score


def _make_short_answer(sentence: str, difficulty: str) -> dict[str, Any]:
    # Pattern 1: "X is/are/refers to/means Y"
    m = re.match(
        r"^([A-Z][^,.;:]{2,55}?)\s+(is|are|refers to|means|represents|denotes|defines)\s+(.+)$",
        sentence,
    )
    if m:
        subject = m.group(1).strip()
        verb = m.group(2).strip()
        if len(subject.split()) <= 7 and subject.lower() not in {"it", "this", "that", "they", "these", "those"}:
            q_verb = "are" if verb == "are" else "is"
            question = f"What {q_verb} {subject} according to the document?"
            return {
                "question": question,
                "answer": sentence,
                "question_type": "short_answer",
                "difficulty": difficulty,
                "options": [],
                "correct_option": None,
                "explanation": f"Directly explained in the source text regarding {subject}.",
                "source_excerpt": sentence,
                "engine": "offline-nlp",
            }

    # Pattern 2: Cause / purpose sentence
    if any(cue in sentence.lower() for cue in ("because", "due to", "in order to", "so that", "therefore")):
        tokens = tokenize(sentence)
        focus = " ".join(tokens[:4]) if tokens else "this process"
        question = f"Explain the reason or outcome described regarding {focus}."
    else:
        # Extract leading subject or top keywords
        words = [w for w in tokenize(sentence) if len(w) > 3]
        topic = " ".join(words[:3]) if words else "this concept"
        question = f"What does the document state about {topic}?"

    return {
        "question": question,
        "answer": sentence,
        "question_type": "short_answer",
        "difficulty": difficulty,
        "options": [],
        "correct_option": None,
        "explanation": "Grounded directly in the uploaded document.",
        "source_excerpt": sentence,
        "engine": "offline-nlp",
    }


def _make_mcq(
    sentence: str,
    candidate_terms: list[str],
    difficulty: str,
    rng: random.Random,
) -> dict[str, Any]:
    # Pick a strong target term present in the sentence
    targets = re.findall(r"\b[A-Z][a-zA-Z0-9\-]{3,}(?:\s+[A-Z][a-zA-Z0-9\-]{2,})?\b", sentence)
    if not targets:
        nums = re.findall(r"\b\d+(?:\.\d+)?%?\b", sentence)
        targets = nums
    if not targets:
        toks = [w for w in tokenize(sentence) if len(w) >= 5]
        targets = toks[:2]

    if not targets:
        return _make_short_answer(sentence, difficulty)

    target = targets[0].strip()
    # Replace first occurrence case-insensitively with blank
    blanked = re.sub(re.escape(target), "________", sentence, count=1, flags=re.IGNORECASE)
    if "________" not in blanked:
        return _make_short_answer(sentence, difficulty)

    # Pick 3 distractors distinct from target
    pool = [
        t for t in candidate_terms
        if t.lower() != target.lower() and t.lower() not in target.lower() and target.lower() not in t.lower()
    ]
    rng.shuffle(pool)
    distractors = pool[:3]
    while len(distractors) < 3:
        fallback_list = ["Metadata indexing", "Linear regression", "Static buffering", "Cache invalidation"]
        candidate = fallback_list[len(distractors)]
        if candidate.lower() != target.lower():
            distractors.append(candidate)

    raw_options = [target] + distractors
    rng.shuffle(raw_options)
    labels = ["A", "B", "C", "D"]
    labeled_options = [f"{lbl}. {opt}" for lbl, opt in zip(labels, raw_options)]
    correct_idx = raw_options.index(target)
    correct_label = labels[correct_idx]

    return {
        "question": f"Fill in the blank based on the document: {blanked}",
        "answer": f"{correct_label}. {target}",
        "question_type": "mcq",
        "difficulty": difficulty,
        "options": labeled_options,
        "correct_option": correct_label,
        "explanation": f'In the document, the exact statement is: "{sentence}"',
        "source_excerpt": sentence,
        "engine": "offline-nlp",
    }


def _make_true_false(
    sentence: str,
    candidate_terms: list[str],
    difficulty: str,
    make_false: bool,
    rng: random.Random,
) -> dict[str, Any]:
    statement = sentence
    is_true = True

    if make_false:
        # Try replacing a key term or number to create a plausible false statement
        nums = re.findall(r"\b(\d+)\b", sentence)
        if nums:
            orig = nums[0]
            alt = str(int(orig) + rng.choice([2, 5, 10]))
            statement = sentence.replace(orig, alt, 1)
            is_true = False
        else:
            toks = [w for w in tokenize(sentence) if len(w) >= 5]
            replacements = [t for t in candidate_terms if t.lower() not in sentence.lower()]
            if toks and replacements:
                target = toks[0]
                rep = rng.choice(replacements[:10])
                statement = re.sub(re.escape(target), rep, sentence, count=1, flags=re.IGNORECASE)
                if statement != sentence:
                    is_true = False

    answer_label = "True" if is_true else "False"
    return {
        "question": f"True or False: {statement}",
        "answer": answer_label,
        "question_type": "true_false",
        "difficulty": difficulty,
        "options": ["True", "False"],
        "correct_option": answer_label,
        "explanation": (
            f'Confirmed directly by the document: "{sentence}"'
            if is_true
            else f'This statement contradicts the document, which actually states: "{sentence}"'
        ),
        "source_excerpt": sentence,
        "engine": "offline-nlp",
    }


def generate_qa_offline(
    text: str,
    *,
    count: int = 8,
    question_type: str = "mixed",
    difficulty: str = "all",
    topic_focus: str = "",
) -> list[dict[str, Any]]:
    sentences = split_sentences(text)
    if not sentences:
        # Fallback if text is very short or has no punctuation
        chunks = [c["text"] for c in rank_relevant_chunks(text, topic_focus or "summary", top_k=count)]
        sentences = [c[:260] for c in chunks if c.strip()]

    if not sentences:
        return []

    doc_freq: Counter[str] = Counter()
    for s in sentences:
        for tok in set(tokenize(s)):
            doc_freq[tok] += 1

    topic_tokens = set(tokenize(topic_focus))
    ranked = sorted(
        sentences,
        key=lambda s: _score_sentence(s, doc_freq, topic_tokens),
        reverse=True,
    )

    candidate_terms = _collect_candidate_terms(text, sentences)
    rng = random.Random(hash(text[:200]) & 0xFFFFFFFF)

    types_cycle = (
        ["short_answer", "mcq", "true_false"]
        if question_type == "mixed"
        else [question_type]
    )
    diff_cycle = ["easy", "medium", "hard"] if difficulty == "all" else [difficulty]

    results: list[dict[str, Any]] = []
    for idx in range(min(count, max(len(ranked), 1))):
        sentence = ranked[idx % len(ranked)]
        q_type = types_cycle[idx % len(types_cycle)]
        diff = diff_cycle[idx % len(diff_cycle)]

        if q_type == "mcq":
            item = _make_mcq(sentence, candidate_terms, diff, rng)
        elif q_type == "true_false":
            item = _make_true_false(sentence, candidate_terms, diff, idx % 2 == 1, rng)
        else:
            item = _make_short_answer(sentence, diff)

        results.append(item)

    return results


def answer_question_offline(text: str, question: str) -> dict[str, Any]:
    ranked_chunks = rank_relevant_chunks(text, question, top_k=3)
    if not ranked_chunks:
        return {
            "answer": "The document appears to be empty, so I cannot answer that question.",
            "sources": [],
            "engine": "offline-nlp",
        }

    top_score, _ = ranked_chunks[0]
    combined_context = "\n".join(ch["text"] for _, ch in ranked_chunks)
    sentences = split_sentences(combined_context)
    q_tokens = set(tokenize(question))

    scored_sents: list[tuple[float, str]] = []
    for s in sentences:
        s_tokens = set(tokenize(s))
        overlap = len(q_tokens & s_tokens)
        ratio = overlap / max(len(q_tokens), 1)
        scored_sents.append((overlap + ratio, s))

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    best_sents = [s for sc, s in scored_sents[:3] if sc > 0]

    if not best_sents or top_score <= 0.0:
        fallback_excerpts = [ch["text"][:240] + "..." for _, ch in ranked_chunks[:2]]
        return {
            "answer": (
                "I could not find a direct match for your question in the document. "
                "Here is the closest relevant context found:"
            ),
            "sources": fallback_excerpts,
            "engine": "offline-nlp",
        }

    answer = " ".join(best_sents[:2])
    return {
        "answer": answer,
        "sources": best_sents[:3],
        "engine": "offline-nlp",
    }


async def generate_qa_pairs(
    text: str,
    *,
    title: str,
    count: int = 8,
    question_type: str = "mixed",
    difficulty: str = "all",
    topic_focus: str = "",
    api_key_override: str = "",
    provider: str = "auto",
) -> tuple[list[dict[str, Any]], str]:
    """Generate Q&A pairs using Gemini, optional Ollama, or built-in offline NLP fallback."""
    effective_key = (api_key_override or GEMINI_API_KEY).strip()

    # Select context chunks focused on topic_focus if given, else representative spread
    if topic_focus.strip():
        chunks = [ch["text"] for _, ch in rank_relevant_chunks(text, topic_focus, top_k=6)]
        context = "\n\n".join(chunks)
    else:
        context = text[:16000]

    prompt = f"""You are an expert educational assessment and Q&A generator.
Given the document "{title}" below, generate exactly {count} high-quality question-and-answer items strictly grounded in the document.

Requirements:
- Question type preference: {question_type} ("mixed" means include a balance of "short_answer", "mcq", and "true_false").
- Difficulty preference: {difficulty} ("all" means mix "easy", "medium", and "hard").
- Topic focus: {topic_focus or "Cover key concepts across the document"}
- For "mcq", provide 4 options formatted like ["A. ...", "B. ...", "C. ...", "D. ..."] and set "correct_option" to "A", "B", "C", or "D".
- For "true_false", set "options" to ["True", "False"] and "correct_option" to "True" or "False".
- For "short_answer", set "options" to [] and "correct_option" to null.
- Return ONLY a valid JSON array of objects with keys:
  "question", "answer", "question_type", "difficulty", "options", "correct_option", "explanation", "source_excerpt".

Document content:
\"\"\"
{context}
\"\"\"
"""

    if provider in {"auto", "gemini"} and effective_key:
        try:
            raw = await _call_gemini(prompt, effective_key)
            parsed = _extract_json_block(raw)
            if isinstance(parsed, list) and parsed:
                items = [_normalize_qa_item(item, f"gemini ({GEMINI_MODEL})") for item in parsed[:count]]
                items = [i for i in items if i["question"] and i["answer"]]
                if items:
                    return items, f"gemini ({GEMINI_MODEL})"
        except Exception:
            if provider == "gemini":
                pass

    if provider == "ollama":
        try:
            raw = await _call_ollama(prompt)
            parsed = _extract_json_block(raw)
            if isinstance(parsed, list) and parsed:
                items = [_normalize_qa_item(item, f"ollama ({OLLAMA_MODEL})") for item in parsed[:count]]
                items = [i for i in items if i["question"] and i["answer"]]
                if items:
                    return items, f"ollama ({OLLAMA_MODEL})"
        except Exception:
            pass

    items = generate_qa_offline(
        text,
        count=count,
        question_type=question_type,
        difficulty=difficulty,
        topic_focus=topic_focus,
    )
    return items, "offline-nlp"


async def answer_document_question(
    text: str,
    *,
    title: str,
    question: str,
    api_key_override: str = "",
    provider: str = "auto",
) -> dict[str, Any]:
    """Answer a user's question about the document using Gemini, Ollama, or offline RAG."""
    effective_key = (api_key_override or GEMINI_API_KEY).strip()
    ranked = rank_relevant_chunks(text, question, top_k=4)
    context_blocks = [ch["text"] for _, ch in ranked]
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else text[:8000]

    prompt = f"""You are an AI document assistant for "{title}".
Answer the user's question strictly using the provided document excerpts. If the answer is not in the excerpts, clearly state that the document does not mention it.
Return ONLY valid JSON with keys:
- "answer": clear, concise answer grounded in the text
- "sources": array of 1-3 short verbatim quotes from the excerpts supporting the answer

Excerpts:
\"\"\"
{context}
\"\"\"

User Question: {question}
"""

    if provider in {"auto", "gemini"} and effective_key:
        try:
            raw = await _call_gemini(prompt, effective_key)
            parsed = _extract_json_block(raw)
            if isinstance(parsed, dict) and parsed.get("answer"):
                return {
                    "answer": str(parsed["answer"]).strip(),
                    "sources": [str(s).strip() for s in (parsed.get("sources") or []) if str(s).strip()],
                    "engine": f"gemini ({GEMINI_MODEL})",
                }
        except Exception:
            pass

    if provider == "ollama":
        try:
            raw = await _call_ollama(prompt)
            parsed = _extract_json_block(raw)
            if isinstance(parsed, dict) and parsed.get("answer"):
                return {
                    "answer": str(parsed["answer"]).strip(),
                    "sources": [str(s).strip() for s in (parsed.get("sources") or []) if str(s).strip()],
                    "engine": f"ollama ({OLLAMA_MODEL})",
                }
        except Exception:
            pass

    return answer_question_offline(text, question)


async def get_engine_status() -> dict[str, Any]:
    ollama_ready = False
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            ollama_ready = resp.status_code == 200
    except Exception:
        ollama_ready = False

    return {
        "gemini_configured": bool(GEMINI_API_KEY),
        "gemini_model": GEMINI_MODEL,
        "ollama_running": ollama_ready,
        "ollama_model": OLLAMA_MODEL,
        "offline_fallback": True,
    }
