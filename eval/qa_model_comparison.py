"""Side-by-side Grounded QA Model Comparison on Identical Patronus FinanceBench Retrieved Chunks."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import text

from backend.db.session import session_scope
from eval.patronus_financebench_150 import JudgeVerdict, llm_judge_answer
from src.generation.qa_engine import QAEngine

logger = logging.getLogger("fin_nexus.qa_comparison")

RAW_JSONL = Path(__file__).resolve().parent / "patronus_financebench_raw.jsonl"
OUT_SUMMARY = Path(__file__).resolve().parent / "qa_model_comparison.json"
OUT_RAW = Path(__file__).resolve().parent / "qa_model_comparison.jsonl"


def _load_chunks_by_ids(chunk_ids: List[str]) -> List[Dict[str, Any]]:
    if not chunk_ids:
        return []
    sql = text(
        """
        SELECT
            chunk_id, filing_id, cik, ticker, form_type, filing_date,
            period_of_report, acceptance_datetime, section, text,
            source_url, sha256, entities, sentiment
        FROM filing_chunks
        WHERE chunk_id = ANY(:cids)
        """
    )
    with session_scope() as sess:
        rows = sess.execute(sql, {"cids": chunk_ids}).mappings().all()
    by_id = {
        str(r["chunk_id"]): {
            "chunk_id": str(r["chunk_id"]),
            "doc_id": str(r["filing_id"]),
            "filing_id": str(r["filing_id"]),
            "ticker": str(r["ticker"]),
            "cik": str(r["cik"]),
            "form": str(r["form_type"]),
            "filing_date": r["filing_date"].strftime("%Y-%m-%d") if hasattr(r["filing_date"], "strftime") else str(r["filing_date"]),
            "period_of_report": r["period_of_report"].strftime("%Y-%m-%d") if r["period_of_report"] else None,
            "acceptance_datetime": r["acceptance_datetime"].isoformat() if hasattr(r["acceptance_datetime"], "isoformat") else str(r["acceptance_datetime"]),
            "section": str(r["section"]),
            "text": str(r["text"]),
            "source_url": str(r["source_url"]),
            "sha256": str(r["sha256"]),
            "entities": list(r["entities"] or []),
            "sentiment": r["sentiment"],
        }
        for r in rows
    }
    return [by_id[cid] for cid in chunk_ids if cid in by_id]


def run_qa_comparison(
    candidate_model: str = "qwen2.5:7b",
    baseline_model: str = "llama3.2:latest",
    judge_model: str = "qwen2.5:7b",
    max_questions: int = 20,
) -> Dict[str, Any]:
    """Compare baseline and stronger LLM QA on exact same retrieved chunks."""
    if not RAW_JSONL.exists():
        raise FileNotFoundError(f"Missing {RAW_JSONL}; run patronus_financebench_150.py first.")

    rows: List[Dict[str, Any]] = []
    with open(RAW_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if "predicted_answer" in rec:
                    rows.append(rec)
            if len(rows) >= max_questions:
                break

    strong_qa = QAEngine(provider="ollama", llm_model=candidate_model)
    summary = {
        baseline_model: {"evaluated": 0, "faithful_pass": 0, "citation_pass": 0, "avg_llm_ms": 0.0, "non_abstention": 0},
        candidate_model: {"evaluated": 0, "faithful_pass": 0, "citation_pass": 0, "avg_llm_ms": 0.0, "non_abstention": 0},
    }
    raw_records: List[Dict[str, Any]] = []
    f_raw = open(OUT_RAW, "w", encoding="utf-8")

    try:
        for idx, rec in enumerate(rows, start=1):
            chunks = _load_chunks_by_ids(rec.get("final_retrieved_ids", []))

            # Baseline (from saved patronus_financebench_raw.jsonl, re-judged fairly under same judge_model)
            base_ans = str(rec.get("predicted_answer", ""))
            base_cits = len(rec.get("citations", []))
            base_verdict: JudgeVerdict = llm_judge_answer(
                question=rec["question"],
                gold_answer=rec["gold_answer"],
                predicted_answer=base_ans,
                citations_count=base_cits,
                judge_model=judge_model,
            )
            summary[baseline_model]["evaluated"] += 1
            summary[baseline_model]["faithful_pass"] += int(base_verdict.faithful)
            summary[baseline_model]["citation_pass"] += int(base_verdict.has_valid_citations)
            summary[baseline_model]["non_abstention"] += int(not rec.get("no_evidence", True))
            summary[baseline_model]["avg_llm_ms"] += float(rec.get("llm_ms", 0.0))

            # Candidate model on exact same retrieved chunks
            cand_out = strong_qa.generate_answer(
                question=rec["question"],
                retrieved_chunks=chunks,
                entity_filter=rec["ticker"],
                before_date=rec["before_cutoff"],
                retrieval_ms=float(rec.get("retrieval_ms", 0.0)),
                rerank_ms=float(rec.get("rerank_ms", 0.0)),
            )
            cand_verdict: JudgeVerdict = llm_judge_answer(
                question=rec["question"],
                gold_answer=rec["gold_answer"],
                predicted_answer=cand_out.answer_text,
                citations_count=len(cand_out.citations),
                judge_model=judge_model,
            )
            summary[candidate_model]["evaluated"] += 1
            summary[candidate_model]["faithful_pass"] += int(cand_verdict.faithful)
            summary[candidate_model]["citation_pass"] += int(cand_verdict.has_valid_citations)
            summary[candidate_model]["non_abstention"] += int(not cand_out.no_evidence)
            summary[candidate_model]["avg_llm_ms"] += float(cand_out.llm_ms)

            out_item = {
                "financebench_id": rec["financebench_id"],
                "ticker": rec["ticker"],
                "question": rec["question"],
                "gold_answer": rec["gold_answer"],
                "retrieved_count": len(chunks),
                baseline_model: {
                    "answer": base_ans,
                    "citations": base_cits,
                    "no_evidence": rec.get("no_evidence"),
                    "llm_ms": rec.get("llm_ms", 0.0),
                    "faithful": base_verdict.faithful,
                    "has_valid_citations": base_verdict.has_valid_citations,
                    "judge_reason": base_verdict.reason,
                },
                candidate_model: {
                    "answer": cand_out.answer_text,
                    "citations": len(cand_out.citations),
                    "no_evidence": cand_out.no_evidence,
                    "llm_ms": cand_out.llm_ms,
                    "tokens": cand_out.total_tokens,
                    "faithful": cand_verdict.faithful,
                    "has_valid_citations": cand_verdict.has_valid_citations,
                    "judge_reason": cand_verdict.reason,
                },
            }
            raw_records.append(out_item)
            f_raw.write(json.dumps(out_item) + "\n")
            f_raw.flush()
            logger.info("[%d/%d] %s | base_faith=%s cand_faith=%s cand_cit=%s", idx, len(rows), rec["financebench_id"], base_verdict.faithful, cand_verdict.faithful, cand_verdict.has_valid_citations)
    finally:
        f_raw.close()

    for m, stats in summary.items():
        n = max(1, stats["evaluated"])
        stats["faithful_rate"] = round(stats["faithful_pass"] / n, 4)
        stats["citation_rate"] = round(stats["citation_pass"] / n, 4)
        stats["avg_llm_ms"] = round(stats["avg_llm_ms"] / n, 2)

    result = {"judge_model": judge_model, "questions": len(rows), "models": summary}
    OUT_SUMMARY.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Compare QA models on identical retrieved chunks")
    parser.add_argument("--candidate", default="qwen2.5:7b")
    parser.add_argument("--baseline", default="llama3.2:latest")
    parser.add_argument("--judge", default="qwen2.5:7b")
    parser.add_argument("--max-questions", type=int, default=20)
    args = parser.parse_args()
    res = run_qa_comparison(
        candidate_model=args.candidate,
        baseline_model=args.baseline,
        judge_model=args.judge,
        max_questions=args.max_questions,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
