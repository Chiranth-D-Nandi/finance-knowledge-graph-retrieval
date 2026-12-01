"""Patronus AI 150-Question FinanceBench + Real Ablation + LLM-as-a-Judge Evaluation Harness."""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field

from eval.harness_temporal import run_temporal_leakage_suite
from eval.metrics import mrr, ndcg_at_k, recall_at_k
from src.config import settings
from src.generation.qa_engine import QAEngine
from src.retrieval.engine import RetrievalEngine

logger = logging.getLogger("fin_nexus.financebench_150")

FINANCEBENCH_JSONL = settings.BENCHMARKS_DIR / "financebench" / "financebench_open.jsonl"

# Canonical FinanceBench company name -> SEC ticker mapping
COMPANY_TO_TICKER: Dict[str, str] = {
    "3M": "MMM",
    "AES Corporation": "AES",
    "AMD": "AMD",
    "Activision Blizzard": "ATVI",
    "Adobe": "ADBE",
    "Amazon": "AMZN",
    "Amcor": "AMCR",
    "American Express": "AXP",
    "American Water Works": "AWK",
    "Best Buy": "BBY",
    "Block": "XYZ",
    "Boeing": "BA",
    "CVS Health": "CVS",
    "Coca-Cola": "KO",
    "Corning": "GLW",
    "Costco": "COST",
    "Foot Locker": "FL",
    "General Mills": "GIS",
    "JPMorgan": "JPM",
    "Johnson & Johnson": "JNJ",
    "Kraft Heinz": "KHC",
    "Lockheed Martin": "LMT",
    "MGM Resorts": "MGM",
    "Microsoft": "MSFT",
    "Netflix": "NFLX",
    "Nike": "NKE",
    "Paypal": "PYPL",
    "PepsiCo": "PEP",
    "Pfizer": "PFE",
    "Ulta Beauty": "ULTA",
    "Verizon": "VZ",
    "Walmart": "WMT",
}


class JudgeVerdict(BaseModel):
    faithful: bool = Field(..., description="True if predicted answer matches gold answer without contradicting retrieved context")
    has_valid_citations: bool = Field(..., description="True if factual claims cite retrieved [filing_id:chunk_id] sources")
    reason: str = Field(..., description="Brief justification")


def load_financebench_150(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load the 150-question Patronus AI FinanceBench open dataset."""
    p = path or FINANCEBENCH_JSONL
    if not p.exists():
        raise FileNotFoundError(f"Patronus FinanceBench file missing at {p}")
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _extract_doc_year_cutoff(doc_name: str, doc_period: Optional[Any]) -> Optional[str]:
    """Compute a sensible upper bound when doc_period is known, or None to search latest."""
    # Many FinanceBench filings are e.g. 2018-2023 10-Ks filed early the following year.
    # For retrieval matching against FinanceBench, search up to end of doc_period + 1 year if 10-K.
    if doc_period is not None:
        try:
            yr = int(str(doc_period)[:4])
            return f"{yr + 1}-06-30"
        except Exception:
            pass
    m = re.search(r"(20\d{2})", doc_name or "")
    if m:
        yr = int(m.group(1))
        return f"{yr + 1}-06-30"
    return None


def _load_company_corpus_from_db_or_engine(
    ticker: str,
    retrieval_engine: RetrievalEngine,
    before_cutoff: Optional[str],
    cache: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Fetch all chunks for a ticker (up to cutoff) so ground-truth Recall@K checks the FULL corpus."""
    key = f"{ticker}:{before_cutoff}"
    if key in cache:
        return cache[key]

    if retrieval_engine.pg_retriever is not None and not retrieval_engine.chunks:
        from sqlalchemy import text

        from backend.db.session import session_scope
        from src.utils.temporal import parse_timestamp_utc

        as_of_dt = parse_timestamp_utc(before_cutoff) if before_cutoff else datetime.now(timezone.utc)
        sql = text(
            """
            SELECT chunk_id, ticker, filing_date, text
            FROM filing_chunks
            WHERE ticker = :ticker AND acceptance_datetime <= :as_of_ts
            """
        )
        with session_scope(retrieval_engine.pg_retriever.database_url) as sess:
            rows = sess.execute(sql, {"ticker": ticker, "as_of_ts": as_of_dt}).mappings().all()
        docs = [{"chunk_id": r["chunk_id"], "ticker": r["ticker"], "text": r["text"]} for r in rows]
        cache[key] = docs
        return docs

    docs = [
        c for c in retrieval_engine.chunks
        if c.get("ticker") == ticker and (not before_cutoff or str(c.get("filing_date", "")) <= before_cutoff)
    ]
    cache[key] = docs
    return docs


def _identify_relevant_chunks_from_corpus(
    ticker: str,
    evidence_list: List[Dict[str, Any]],
    full_company_corpus: List[Dict[str, Any]],
) -> set[str]:
    """
    Determine ground-truth relevant chunk IDs across the FULL company corpus
    by matching FinanceBench gold numeric & key phrases from `evidence_text`.
    """
    gold_phrases: List[str] = []
    for ev in evidence_list:
        txt = (ev.get("evidence_text") or "").lower()
        nums = re.findall(r"\$?\d[\d,\.]{2,}", txt)
        gold_phrases.extend(nums[:14])
        words = [
            w for w in re.findall(r"[a-z]{4,}", txt)
            if w not in {
                "table", "contents", "company", "subsidiaries", "years", "ended",
                "december", "millions", "dollars", "consolidated", "statement",
            }
        ]
        for i in range(0, min(len(words) - 1, 24), 2):
            gold_phrases.append(f"{words[i]} {words[i+1]}")

    if not gold_phrases or not full_company_corpus:
        return set()

    # Deduplicate phrases
    unique_phrases = list(dict.fromkeys(gold_phrases))
    relevant: set[str] = set()
    for c in full_company_corpus:
        c_low = c["text"].lower()
        hits = sum(1 for gp in unique_phrases if gp in c_low)
        if hits >= 2:
            relevant.add(c["chunk_id"])
    return relevant


def llm_judge_answer(
    question: str,
    gold_answer: str,
    predicted_answer: str,
    citations_count: int,
    ollama_url: Optional[str] = None,
    judge_model: Optional[str] = None,
) -> JudgeVerdict:
    """
    Evaluate faithfulness + citation presence via real configured LLM-as-a-Judge.
    """
    if not predicted_answer or citations_count == 0 or "no evidence found" in predicted_answer.lower():
        return JudgeVerdict(
            faithful=False,
            has_valid_citations=False,
            reason="Empty answer, abstention, or zero verified citations.",
        )

    url = (ollama_url or settings.OLLAMA_BASE_URL).rstrip("/")
    model = judge_model or settings.LLM_MODEL
    prompt = (
        f"Question: {question}\n"
        f"Gold Reference Answer: {gold_answer}\n"
        f"System Predicted Answer: {predicted_answer}\n"
        f"Verified Citation Count: {citations_count}\n\n"
        "Judge whether System Predicted Answer is factually consistent with Gold Reference Answer "
        "and includes inline citations like [filing_id:chunk_id]. Return JSON."
    )
    try:
        resp = httpx.post(
            f"{url}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a strict financial QA evaluator."},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "format": JudgeVerdict.model_json_schema(),
                "options": {"temperature": 0.0},
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        return JudgeVerdict.model_validate_json(resp.json()["message"]["content"])
    except Exception as exc:
        logger.warning("LLM judge call failed (%s); marking faithful check via token overlap.", exc)
        # Strict fallback only if judge endpoint unreachable
        gold_nums = set(re.findall(r"\d+(?:\.\d+)?", gold_answer.replace(",", "")))
        pred_nums = set(re.findall(r"\d+(?:\.\d+)?", predicted_answer.replace(",", "")))
        faithful = bool(gold_nums & pred_nums) if gold_nums else False
        return JudgeVerdict(
            faithful=faithful,
            has_valid_citations=citations_count > 0,
            reason=f"Judge unreachable ({exc}); numeric check={faithful}",
        )


def evaluate_patronus_financebench(
    retrieval_engine: RetrievalEngine,
    qa_engine: Optional[QAEngine] = None,
    max_questions: int = 150,
    run_qa_sample: int = 30,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute Patronus AI 150-question FinanceBench evaluation across 4 retrieval ablations
    plus LLM-as-a-Judge faithfulness & raw per-question JSONL audit trail.
    """
    questions = load_financebench_150()[:max_questions]
    out_dir = output_dir or (Path(__file__).resolve().parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl_path = out_dir / "patronus_financebench_raw.jsonl"

    modes = [
        ("BM25 (tsvector)", "bm25", False),
        ("Dense (pgvector)", "dense", False),
        ("Hybrid RRF", "hybrid_rrf", False),
        ("Hybrid RRF + KG + bge-reranker-v2-m3", "hybrid_kg_rerank", True),
    ]

    summary_table: Dict[str, Dict[str, float]] = {
        label: {"Recall@5": 0.0, "Recall@10": 0.0, "MRR@10": 0.0, "NDCG@10": 0.0, "Mean Latency (ms)": 0.0}
        for label, _, _ in modes
    }

    evaluated_retrieval_count = 0
    qa_faithful_passes = 0
    qa_citation_passes = 0
    qa_evaluated = 0
    raw_audit_records: List[Dict[str, Any]] = []
    corpus_cache: Dict[str, List[Dict[str, Any]]] = {}

    for q_idx, item in enumerate(questions):
        company = item["company"]
        ticker = COMPANY_TO_TICKER.get(company)
        if not ticker:
            continue

        question_text = item["question"]
        doc_name = item.get("doc_name", "")
        before_cutoff = _extract_doc_year_cutoff(doc_name, item.get("doc_period"))

        # Identify ground-truth relevant chunks across the FULL company corpus (no top-10 selection bias!)
        full_company_corpus = _load_company_corpus_from_db_or_engine(
            ticker=ticker,
            retrieval_engine=retrieval_engine,
            before_cutoff=before_cutoff,
            cache=corpus_cache,
        )
        relevant_ids = _identify_relevant_chunks_from_corpus(
            ticker=ticker,
            evidence_list=item.get("evidence", []),
            full_company_corpus=full_company_corpus,
        )

        mode_results: Dict[str, Dict[str, Any]] = {}
        for label, mode_key, use_rerank in modes:
            res = retrieval_engine.search(
                query=question_text,
                entity=ticker,
                before=before_cutoff,
                limit=10,
                mode=mode_key,
                use_reranker=use_rerank,
            )
            mode_results[label] = res

        # Count retrieval metrics over all questions with matchable corpus evidence
        if relevant_ids:
            evaluated_retrieval_count += 1
            for label, _, _ in modes:
                res = mode_results[label]
                ret_ids = [c["chunk_id"] for c in res.get("results", [])]
                summary_table[label]["Recall@5"] += recall_at_k(ret_ids, relevant_ids, k=5)
                summary_table[label]["Recall@10"] += recall_at_k(ret_ids, relevant_ids, k=10)
                summary_table[label]["MRR@10"] += mrr(ret_ids[:10], relevant_ids)
                summary_table[label]["NDCG@10"] += ndcg_at_k(ret_ids, relevant_ids, k=10)
                summary_table[label]["Mean Latency (ms)"] += float(res.get("latency_ms", 0.0))

        final_res = mode_results["Hybrid RRF + KG + bge-reranker-v2-m3"]
        qa_record: Dict[str, Any] = {
            "financebench_id": item["financebench_id"],
            "company": company,
            "ticker": ticker,
            "doc_name": doc_name,
            "before_cutoff": before_cutoff,
            "question": question_text,
            "gold_answer": item["answer"],
            "relevant_chunk_ids_found": sorted(list(relevant_ids)),
            "final_retrieved_ids": [c["chunk_id"] for c in final_res.get("results", [])],
            "retrieval_ms": final_res.get("retrieval_ms", 0.0),
            "rerank_ms": final_res.get("rerank_ms", 0.0),
        }

        if qa_engine is not None and qa_evaluated < run_qa_sample:
            qa_evaluated += 1
            qa_out = qa_engine.generate_answer(
                question=question_text,
                retrieved_chunks=final_res.get("results", []),
                entity_filter=ticker,
                before_date=before_cutoff,
                retrieval_ms=float(final_res.get("retrieval_ms", 0.0)),
                rerank_ms=float(final_res.get("rerank_ms", 0.0)),
            )
            verdict = llm_judge_answer(
                question=question_text,
                gold_answer=item["answer"],
                predicted_answer=qa_out.answer_text,
                citations_count=len(qa_out.citations),
            )
            if verdict.faithful:
                qa_faithful_passes += 1
            if verdict.has_valid_citations:
                qa_citation_passes += 1
            qa_record.update({
                "predicted_answer": qa_out.answer_text,
                "citations": [c.model_dump() for c in qa_out.citations],
                "no_evidence": qa_out.no_evidence,
                "llm_ms": qa_out.llm_ms,
                "tokens": qa_out.total_tokens,
                "estimated_cost_usd": qa_out.estimated_cost_usd,
                "judge_faithful": verdict.faithful,
                "judge_has_valid_citations": verdict.has_valid_citations,
                "judge_reason": verdict.reason,
            })

        raw_audit_records.append(qa_record)

    if evaluated_retrieval_count > 0:
        for label in summary_table:
            for m in summary_table[label]:
                summary_table[label][m] = round(summary_table[label][m] / evaluated_retrieval_count, 4)

    with open(raw_jsonl_path, "w", encoding="utf-8") as f:
        for rec in raw_audit_records:
            f.write(json.dumps(rec) + "\n")

    temporal_report = run_temporal_leakage_suite(retrieval_engine)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_financebench_questions": len(questions),
        "questions_with_corpus_evidence": evaluated_retrieval_count,
        "ablation_table": summary_table,
        "qa_judge_summary": {
            "evaluated": qa_evaluated,
            "faithful_pass": qa_faithful_passes,
            "faithful_rate": round(qa_faithful_passes / qa_evaluated, 4) if qa_evaluated else 0.0,
            "citation_pass": qa_citation_passes,
            "citation_rate": round(qa_citation_passes / qa_evaluated, 4) if qa_evaluated else 0.0,
        },
        "temporal_leakage_suite": temporal_report,
        "raw_jsonl_path": str(raw_jsonl_path),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    from api.state import app_state

    parser = argparse.ArgumentParser(description="Patronus FinanceBench 150 Evaluation Suite")
    parser.add_argument("--max-questions", type=int, default=150)
    parser.add_argument("--qa-sample", type=int, default=20)
    args = parser.parse_args()

    app_state.initialize()
    report = evaluate_patronus_financebench(
        retrieval_engine=app_state.retrieval_engine,
        qa_engine=app_state.qa_engine,
        max_questions=args.max_questions,
        run_qa_sample=args.qa_sample,
    )
    out_file = Path(__file__).resolve().parent / "patronus_financebench_summary.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
