# CampusAI — Local Multi-Document Research Assistant

CampusAI is a local Retrieval-Augmented Generation (RAG) app built with Streamlit and Ollama. It supports multiple PDFs, hybrid semantic/keyword retrieval, session conversation context, document summarization, source metadata, and an evaluation dashboard.

## Local models

- LLM: `qwen2.5:3b`
- Embeddings: `nomic-embed-text`
- Runtime: Ollama (`http://localhost:11434`)

Both models run locally. The app does not call a hosted LLM API.

## Requirements

- Windows 10/11, macOS or Linux
- Python 3.10+
- Ollama installed and running
- 8 GB RAM minimum; CPU inference can be slow
- Selectable-text PDFs (scanned image-only PDFs need OCR, which is not included)

## Windows PowerShell setup

Open PowerShell **inside the CampusAI project folder**, not `C:\Windows\System32`.

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Or avoid activation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501.

## Features

### 1. Multi-PDF indexing
Upload multiple PDFs. Each PDF is indexed separately using a SHA-256-derived document ID. You can search across all indexed documents or choose a subset, and remove individual documents.

### 2. Hybrid retrieval
- Nomic embeddings + cosine similarity for semantic retrieval.
- A lightweight BM25-style keyword scorer.
- Reciprocal Rank Fusion (RRF) to combine semantic and keyword rankings.

No additional embedding or reranker model is required, keeping the app suitable for an 8 GB laptop.

### 3. Conversation context
The app passes the latest six chat messages as conversational context to Qwen. History helps resolve follow-up questions, but the system prompt says conversation history is not evidence; factual answers must come from retrieved document passages. History is session-only and is cleared when the chat is cleared or the app session resets.

### 4. Document summaries
The summarizer processes passages in small batches and combines their summaries. It supports selecting documents and a page range. Review generated summaries, especially for long or complex PDFs.

### 5. Citations
Answers are instructed to cite `[Document: filename, Page N]`. The source panel also displays the exact retrieved document name, page, passage, semantic score, keyword score and fused score. Verify that each cited passage actually supports the answer.

### 6. Evaluation
`evaluation/questions.csv` contains 25 starter questions. Customize questions and expected keywords to match the PDF. `expected_pages` is optional; enter relevant page numbers separated by semicolons to calculate retrieval Precision@K and Recall@K.

The dashboard reports:
- Keyword coverage proxy (not verified answer accuracy).
- Absent-question refusal proxy (not a measured hallucination rate).
- Latency and process RAM snapshots.
- Retrieval precision/recall only when expected page labels are supplied.
- A `human_review_correct` column for manual correctness review.

Do not describe keyword coverage as actual accuracy. Review the generated answer against the PDF and fill the human-review field.

## Before/after experiment

1. Run a baseline with the current chunk settings in `.env`.
2. Save `evaluation/results.csv` as `evaluation/results_baseline.csv`.
3. Change `CHUNK_SIZE` and `CHUNK_OVERLAP` in `.env` (for example, 700/100 versus 450/80).
4. Stop and restart Streamlit, remove and re-index the same PDF, then run the same 25 questions.
5. Save the second results file separately and compare measured outcomes.

Do not claim an improvement unless the measurements support it.

## Data and privacy

Indexed document text and embeddings are stored locally under `storage/documents/`. Do not commit private PDFs or index JSON files to a public Git repository. The `.gitignore` excludes local index files and `.env`.

## Limitations

- Scanned PDFs are not OCR-processed.
- Tables and multi-column layouts may extract imperfectly.
- The local 3B model can make mistakes and may take tens of seconds per answer on CPU.
- Summary generation can take time for long documents.
- Citations are retrieval references, not a guarantee of factual support.
- Conversation context is limited to recent messages in the current session.
- Evaluation proxies require human review and ground-truth page labels for stronger claims.

## Submission checklist

- [ ] Use a public, selectable-text PDF of at least 40 pages.
- [ ] Verify the 25 questions and expected keywords against that PDF.
- [ ] Add `expected_pages` labels for retrieval evaluation.
- [ ] Review answers and mark `human_review_correct`.
- [ ] Save baseline and changed-configuration results.
- [ ] Complete the 25-university worksheet with source URLs and evidence.
- [ ] Record the 3-minute demonstration/pitch video.
