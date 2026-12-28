import csv, time
from pathlib import Path
import psutil
import pandas as pd
from rag import answer_question

BASE = Path(__file__).parent

def load_questions(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r.get("question", "").strip()]

def _page_set(value):
    return {int(x.strip()) for x in str(value or "").replace("|", ";").split(";") if x.strip().isdigit()}

def run_evaluation(questions, document_ids=None):
    rows = []
    for n, q in enumerate(questions, 1):
        process = psutil.Process()
        before = process.memory_info().rss / (1024 ** 2)
        start = time.perf_counter()
        result = answer_question(q["question"], document_ids=document_ids)
        elapsed = time.perf_counter() - start
        after = process.memory_info().rss / (1024 ** 2)
        answer = result["answer"].lower()
        expected = [x.strip().lower() for x in q.get("expected_keywords", "").split("|") if x.strip()]
        is_absent = q.get("question_type", "").strip().lower() == "absent"
        if is_absent:
            refused = any(p in answer for p in [
                "does not provide enough information", "do not provide enough information",
                "not mentioned", "not provided", "cannot find", "not available in the document"])
            coverage = 1.0 if refused else 0.0
            pass_proxy = refused
        else:
            coverage = (sum(1 for keyword in expected if keyword in answer) / len(expected)) if expected else float("nan")
            pass_proxy = bool(coverage >= 0.5) if expected else False
        expected_pages = _page_set(q.get("expected_pages", ""))
        retrieved_pages = {int(s["page"]) for s in result["sources"]}
        if expected_pages:
            precision = len(expected_pages & retrieved_pages) / max(len(retrieved_pages), 1)
            recall = len(expected_pages & retrieved_pages) / len(expected_pages)
        else:
            precision, recall = float("nan"), float("nan")
        rows.append({
            "id": q.get("id", n), "type": q.get("question_type", ""),
            "question": q["question"], "answer": result["answer"],
            "keyword_coverage_proxy": round(coverage, 3) if pd.notna(coverage) else None,
            "pass_proxy_not_verified_accuracy": bool(pass_proxy),
            "retrieval_precision_at_k": round(precision, 3) if pd.notna(precision) else None,
            "retrieval_recall_at_k": round(recall, 3) if pd.notna(recall) else None,
            "latency_seconds": round(elapsed, 2),
            "process_ram_before_mb": round(before, 1),
            "process_ram_after_mb": round(after, 1),
            "retrieved_sources": "; ".join(f"{s['document_name']} p.{s['page']}" for s in result["sources"]),
            "human_review_correct": ""
        })
    df = pd.DataFrame(rows)
    (BASE / "evaluation").mkdir(exist_ok=True)
    df.to_csv(BASE / "evaluation" / "results.csv", index=False)
    return df
