import os, json, time, re, hashlib, io, math
from pathlib import Path
from collections import Counter
import requests
import numpy as np
from pypdf import PdfReader
from dotenv import load_dotenv

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")
STORAGE = BASE / "storage"
DOC_DIR = STORAGE / "documents"
LEGACY_STORE = STORAGE / "index.json"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
TOP_K = int(os.getenv("TOP_K", "4"))
RRF_K = int(os.getenv("RRF_K", "60"))

def get_config():
    return {"llm_model": LLM_MODEL, "embedding_model": EMBED_MODEL,
            "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "top_k": TOP_K,
            "retrieval": "hybrid (Nomic cosine + BM25-style keyword search)"}

def ollama_status():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        names = {m.get("name", "") for m in r.json().get("models", [])}
        missing = [m for m in [LLM_MODEL, EMBED_MODEL] if not (m in names or (":" not in m and f"{m}:latest" in names))]
        if missing:
            return False, "Ollama is running, but exact model tags are missing: " + ", ".join(missing)
        return True, "Connected"
    except requests.RequestException as exc:
        return False, f"Cannot reach Ollama at {OLLAMA_URL}: {exc}"

def _embed(texts):
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    r = requests.post(f"{OLLAMA_URL}/api/embed",
                      json={"model": EMBED_MODEL, "input": texts},
                      timeout=600)
    r.raise_for_status()
    data = r.json()
    if "embeddings" not in data:
        raise RuntimeError(f"Ollama embedding response missing 'embeddings': {data}")
    return np.asarray(data["embeddings"], dtype=np.float32)

def _tokens(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())

def _chunks(text, page, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        part = " ".join(words[start:start + size]).strip()
        if len(part) > 40:
            out.append({"page": page, "text": part})
        if start + size >= len(words):
            break
    return out

def _doc_path(doc_id):
    return DOC_DIR / f"{doc_id}.json"

def _load_documents():
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    docs = []
    for path in sorted(DOC_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("chunks") and data.get("vectors"):
                docs.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    # One-time compatibility migration from the previous single-document index.
    if not docs and LEGACY_STORE.exists():
        try:
            old = json.loads(LEGACY_STORE.read_text(encoding="utf-8"))
            if old.get("chunks") and old.get("vectors"):
                raw_id = hashlib.sha1(old.get("document_name", "legacy").encode()).hexdigest()[:12]
                old["doc_id"] = raw_id
                old.setdefault("created_at", "Migrated from previous CampusAI index")
                _doc_path(raw_id).write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
                docs = [old]
        except (OSError, json.JSONDecodeError):
            pass
    return docs

def load_index():
    docs = _load_documents()
    chunks, vectors = [], []
    for doc in docs:
        for chunk, vector in zip(doc.get("chunks", []), doc.get("vectors", [])):
            chunks.append({**chunk, "doc_id": doc.get("doc_id"), "document_name": doc.get("document_name")})
            vectors.append(vector)
    return {"documents": [{"doc_id": d.get("doc_id"), "document_name": d.get("document_name"),
                           "page_count": d.get("page_count", 0), "chunk_count": len(d.get("chunks", []))}
                          for d in docs],
            "chunks": chunks, "vectors": vectors,
            "document_name": docs[0].get("document_name") if len(docs) == 1 else None,
            "page_count": docs[0].get("page_count", 0) if len(docs) == 1 else sum(d.get("page_count", 0) for d in docs)}

def ingest_pdf(pdf_bytes, filename):
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read this PDF: {exc}")
    if reader.is_encrypted:
        try:
            result = reader.decrypt("")
            if not result:
                raise ValueError("This PDF is password protected.")
        except Exception:
            raise ValueError("This PDF is password protected.")
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        chunks.extend(_chunks(text, page_no))
    if not chunks:
        raise ValueError("No selectable text found. Scanned image-only PDFs need OCR and are not supported in this version.")
    vectors = []
    for i in range(0, len(chunks), 24):
        vectors.extend(_embed([c["text"] for c in chunks[i:i + 24]]).tolist())
    doc_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    payload = {"doc_id": doc_id, "document_name": Path(filename).name,
               "page_count": len(reader.pages), "chunks": chunks, "vectors": vectors,
               "config": get_config(), "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    _doc_path(doc_id).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return {"doc_id": doc_id, "pages": len(reader.pages), "chunks": len(chunks),
            "document_name": Path(filename).name}

def delete_document(doc_id):
    path = _doc_path(doc_id)
    if path.exists():
        path.unlink()
        return True
    return False

def clear_index():
    for path in DOC_DIR.glob("*.json"):
        path.unlink()
    if LEGACY_STORE.exists():
        LEGACY_STORE.unlink()

def _bm25_scores(query, chunks):
    qterms = set(_tokens(query))
    docs = [_tokens(c.get("text", "")) for c in chunks]
    n = len(docs)
    if not n or not qterms:
        return np.zeros(n, dtype=np.float32)
    avgdl = sum(map(len, docs)) / max(n, 1)
    df = Counter(term for doc in docs for term in set(doc))
    scores = np.zeros(n, dtype=np.float32)
    k1, b = 1.5, 0.75
    for i, terms in enumerate(docs):
        counts = Counter(terms)
        dl = len(terms)
        for term in qterms:
            freq = counts.get(term, 0)
            if not freq:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            scores[i] += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / max(avgdl, 1)))
    return scores

def retrieve(question, top_k=None, document_ids=None):
    docs = _load_documents()
    if document_ids:
        allowed = set(document_ids)
        docs = [d for d in docs if d.get("doc_id") in allowed]
    chunks, vectors = [], []
    for doc in docs:
        for chunk, vector in zip(doc["chunks"], doc["vectors"]):
            chunks.append({**chunk, "doc_id": doc["doc_id"], "document_name": doc["document_name"]})
            vectors.append(vector)
    if not chunks:
        raise ValueError("Upload and process at least one PDF first.")
    qv = _embed([question])[0]
    matrix = np.asarray(vectors, dtype=np.float32)
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(qv) + 1e-10
    semantic = (matrix @ qv) / denom
    lexical = _bm25_scores(question, chunks)
    sem_order = np.argsort(semantic)[::-1]
    lex_order = np.argsort(lexical)[::-1]
    sem_rank = np.empty(len(chunks), dtype=int); sem_rank[sem_order] = np.arange(1, len(chunks) + 1)
    lex_rank = np.empty(len(chunks), dtype=int); lex_rank[lex_order] = np.arange(1, len(chunks) + 1)
    # Reciprocal Rank Fusion combines the two rankings without mixing incomparable raw scores.
    rrf = 1 / (RRF_K + sem_rank) + np.where(lexical > 0, 1 / (RRF_K + lex_rank), 0.0)
    k = max(1, int(top_k or TOP_K))
    ids = np.argsort(rrf)[::-1][:k]
    results = []
    for i in ids:
        results.append({**chunks[int(i)], "score": float(rrf[int(i)]),
                        "semantic_score": float(semantic[int(i)]),
                        "keyword_score": float(lexical[int(i)])})
    return results

def _generate(prompt, num_predict=240):
    r = requests.post(f"{OLLAMA_URL}/api/generate",
                      json={"model": LLM_MODEL, "prompt": prompt, "stream": False,
                            "options": {"temperature": 0.1, "num_ctx": 3072, "num_predict": num_predict},
                            "keep_alive": "5m"}, timeout=600)
    r.raise_for_status()
    return r.json().get("response", "").strip()

def answer_question(question, conversation_history=None, document_ids=None):
    start = time.perf_counter()
    sources = retrieve(question, document_ids=document_ids)
    context = "\n\n".join(
        f"[Source: {s['document_name']}, Page {s['page']}]\n{s['text']}" for s in sources)
    history_text = ""
    if conversation_history:
        recent = conversation_history[-6:]
        history_text = "\n".join(f"{m.get('role','user').upper()}: {m.get('content','')}" for m in recent)
    prompt = f"""You are CampusAI, a careful document-grounded assistant.
Use ONLY the source passages below for factual claims. Conversation history is only for resolving follow-up references; it is not evidence.
For broad requests such as "what does it say?", summarize the supplied passages and clearly say this is a retrieved-context summary, not necessarily the entire document.
For missing information, clearly state that the selected document(s) do not provide enough information.
Cite every important factual paragraph using [Document: filename, Page N]. Never invent a citation.
Be accurate, concise, and preserve names and numbers exactly as written.

RECENT CONVERSATION:
{history_text or "(none)"}

SOURCE PASSAGES:
{context}

QUESTION: {question}
ANSWER:"""
    answer = _generate(prompt, 240)
    return {"answer": answer, "sources": sources, "latency": time.perf_counter() - start}

def summarize_document(document_ids=None, page_start=None, page_end=None):
    docs = _load_documents()
    if document_ids:
        allowed = set(document_ids)
        docs = [d for d in docs if d["doc_id"] in allowed]
    if not docs:
        raise ValueError("Upload a PDF before requesting a summary.")
    summaries = []
    for doc in docs:
        selected = [(c["page"], c["text"]) for c in doc["chunks"]
                    if (page_start is None or c["page"] >= page_start)
                    and (page_end is None or c["page"] <= page_end)]
        if not selected:
            continue
        # Batch passages to keep the prompt within a modest context window.
        batch_summaries = []
        for i in range(0, len(selected), 4):
            batch = selected[i:i + 4]
            ctx = "\n\n".join(f"[Page {p}] {t}" for p, t in batch)
            prompt = f"""Summarize the following document passages faithfully. Keep important facts, names, dates, requirements and numbers. Add page citations [Page N]. Do not add outside information.
PASSAGES:
{ctx}
SUMMARY:"""
            batch_summaries.append(_generate(prompt, 180))
        combined = "\n\n".join(batch_summaries)
        final_prompt = f"""Create a clear, structured summary of this document using only the notes below. Include key topics, important requirements, dates/numbers where present, and page citations. Do not invent missing details.
DOCUMENT: {doc['document_name']}
NOTES:
{combined}
FINAL SUMMARY:"""
        summaries.append({"document_name": doc["document_name"],
                          "summary": _generate(final_prompt, 260)})
    return summaries
