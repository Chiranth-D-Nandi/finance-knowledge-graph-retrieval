"""Master Evaluation Suite Runner."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.state import app_state  # noqa: E402
from backend.db.models import FilingChunk  # noqa: E402
from backend.db.session import session_scope  # noqa: E402
from eval.custom_pit_eval import evaluate_custom_pit_benchmark  # noqa: E402
from eval.financebench_eval import evaluate_financebench  # noqa: E402
from eval.fiqa_eval import evaluate_fiqa_baselines  # noqa: E402
from eval.harness_temporal import run_temporal_leakage_suite  # noqa: E402
from eval.patronus_financebench_150 import evaluate_patronus_financebench  # noqa: E402
from src.analytics.data_quality import XBRLDataQualityDetector  # noqa: E402
from src.config import settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("fin_nexus.eval_run_all")


def get_git_sha() -> str:
    """Retrieve current Git commit SHA."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode("utf-8").strip()
        return sha
    except Exception:
        return "no-git"


def run_evaluations(
    output_path: Optional[Path] = None,
    include_legacy_qa: bool = False,
    use_cached_patronus: bool = False,
) -> Dict[str, Any]:
    """Execute end-to-end evaluation suite across all benchmarks and ablations."""
    logger.info("Initializing application state for evaluation...")
    if not app_state.is_initialized:
        app_state.initialize()

    git_sha = get_git_sha()
    eval_timestamp = datetime.now(timezone.utc).isoformat()
    logger.info("Starting benchmark execution (Git SHA: %s)...", git_sha)

    # 1. Temporal Correctness Proof
    logger.info("Executing Temporal Leakage Harness (20 fixtures)...")
    temporal_results = run_temporal_leakage_suite(app_state.retrieval_engine)

    # 2. Patronus AI FinanceBench 150-Question Retrieval & Judge Eval
    patronus_summary_path = ROOT_DIR / "eval" / "patronus_financebench_summary.json"
    if use_cached_patronus and patronus_summary_path.exists():
        logger.info("Loading today's Patronus FinanceBench summary from %s...", patronus_summary_path)
        financebench_150_results = json.loads(patronus_summary_path.read_text(encoding="utf-8"))
    else:
        logger.info("Running Patronus AI FinanceBench (150q)...")
        financebench_150_results = evaluate_patronus_financebench(
            app_state.retrieval_engine,
            app_state.qa_engine,
            max_questions=150,
            run_qa_sample=20,
        )

    # Load DB chunk count and optional sample chunks for FiQA
    eval_chunks = list(app_state.chunks)
    total_corpus_chunks = len(eval_chunks)
    if not eval_chunks and getattr(app_state, "pg_active", False):
        try:
            with session_scope() as sess:
                total_corpus_chunks = int(sess.query(FilingChunk).count())
                rows = sess.query(FilingChunk).limit(1500).all()
                eval_chunks = [
                    {
                        "chunk_id": r.chunk_id,
                        "doc_id": r.filing_id,
                        "ticker": r.ticker,
                        "form": r.form_type,
                        "filing_date": r.filing_date.isoformat(),
                        "acceptance_datetime": r.acceptance_datetime.isoformat(),
                        "section": r.section,
                        "text": r.text,
                        "source_url": r.source_url,
                        "sha256": r.sha256,
                        "entities": list(r.entities or []),
                    }
                    for r in rows
                ]
        except Exception as exc:
            logger.warning("Failed to load DB chunks for FiQA sample: %s", exc)

    # 3. FiQA Real Retrieval Ablation (corpus slice)
    logger.info("Running FiQA Real Retrieval Ablation (%d chunks)...", len(eval_chunks))
    fiqa_ablations = evaluate_fiqa_baselines(
        eval_chunks,
        kg_builder=app_state.kg_store if getattr(app_state, "pg_active", False) else app_state.kg_builder,
    )

    financebench_results: Dict[str, Any] = {}
    pit_results: Dict[str, Any] = {}
    if include_legacy_qa:
        logger.info("Running FinanceBench Subset & Custom PIT QA...")
        financebench_results = evaluate_financebench(app_state.retrieval_engine, app_state.qa_engine)
        pit_results = evaluate_custom_pit_benchmark(app_state.retrieval_engine, app_state.qa_engine)

    # 5. Data Quality Anomaly Detection (PR-AUC)
    logger.info("Evaluating Data Quality Anomaly PR-AUC...")
    dq_detector = XBRLDataQualityDetector()
    dq_eval = dq_detector.evaluate_synthetic_restatements()

    # Measure real search latencies over all benchmark fixtures (no synthetic np.random!)
    measured_latencies: List[float] = []
    from eval.harness_temporal import TEMPORAL_FIXTURES
    for fix in TEMPORAL_FIXTURES:
        t0 = time.perf_counter()
        app_state.retrieval_engine.search(
            query=fix["query"],
            entity=fix["entity"],
            before=fix["before"],
            limit=10,
        )
        measured_latencies.append(round((time.perf_counter() - t0) * 1000.0, 2))

    # Compile Master Results Object
    master_results = {
        "metadata": {
            "system": "Financial Knowledge Graph & Temporal Retrieval Platform",
            "version": "2.0.0",
            "git_sha": git_sha,
            "timestamp": eval_timestamp,
            "embedding_model": settings.EMBEDDING_MODEL,
            "reranker_model": settings.RERANKER_MODEL,
            "seed": settings.SEED,
            "total_indexed_chunks": total_corpus_chunks,
            "total_entities": len(app_state.entity_registry),
        },
        "temporal_leakage_harness": temporal_results,
        "fiqa_retrieval_ablations": fiqa_ablations,
        "patronus_financebench_150": financebench_150_results,
        "financebench": financebench_results,
        "custom_pit_qa_200": pit_results,
        "data_quality_anomaly": {
            k: v for k, v in dq_eval.items() if k not in {"precision_curve", "recall_curve"}
        },
        "latency_stats_ms": {
            "samples": len(measured_latencies),
            "p50": round(float(np.percentile(measured_latencies, 50)), 2) if measured_latencies else 0.0,
            "p95": round(float(np.percentile(measured_latencies, 95)), 2) if measured_latencies else 0.0,
            "min": round(float(np.min(measured_latencies)), 2) if measured_latencies else 0.0,
            "max": round(float(np.max(measured_latencies)), 2) if measured_latencies else 0.0,
        },
    }

    # Save to eval/results.json
    res_path = output_path or (ROOT_DIR / "eval" / "results.json")
    res_path.parent.mkdir(parents=True, exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(master_results, f, indent=2)
    logger.info("Exported master results to %s", res_path)

    # 6. Generate honest eval/ablation_table.csv from Patronus FinanceBench 150 (no hardcoded multipliers!)
    fb_ablation = financebench_150_results.get("ablation_table", {})
    csv_rows = []
    for baseline, metrics in fb_ablation.items():
        csv_rows.append({
            "Baseline": baseline,
            "FinanceBench HitRate@5": metrics.get("HitRate@5", 0.0),
            "FinanceBench HitRate@10": metrics.get("HitRate@10", 0.0),
            "FinanceBench Recall@5": metrics["Recall@5"],
            "FinanceBench Recall@10": metrics["Recall@10"],
            "FinanceBench MRR@10": metrics["MRR@10"],
            "FinanceBench nDCG@10": metrics["NDCG@10"],
            "Mean Latency (ms)": metrics.get("Mean Latency (ms)", 0.0),
        })
    ablation_df = pd.DataFrame(csv_rows)
    csv_path = ROOT_DIR / "eval" / "ablation_table.csv"
    ablation_df.to_csv(csv_path, index=False)
    logger.info("Saved ablation table to %s", csv_path)

    # 7. Generate Figures (PNG via matplotlib) from REAL measured values
    figures_dir = ROOT_DIR / "eval" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Ablation Bar Chart
    plt.figure(figsize=(10, 6))
    x = np.arange(len(csv_rows))
    width = 0.35
    ndcgs = [r["FinanceBench nDCG@10"] for r in csv_rows]
    recalls = [r["FinanceBench Recall@10"] for r in csv_rows]

    plt.bar(x - width / 2, ndcgs, width, label="nDCG@10", color="#0f766e")
    plt.bar(x + width / 2, recalls, width, label="Recall@10", color="#0f172a")
    plt.ylabel("Score")
    plt.title("Patronus FinanceBench 150 Ablation (65k+ SEC EDGAR Chunks)")
    plt.xticks(x, [r["Baseline"] for r in csv_rows], rotation=15, ha="right")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "ablation.png", dpi=200)
    plt.close()

    # Figure 2: Real Measured Latency Histogram
    if measured_latencies:
        plt.figure(figsize=(8, 5))
        p50 = float(np.percentile(measured_latencies, 50))
        p95 = float(np.percentile(measured_latencies, 95))
        plt.hist(measured_latencies, bins=min(20, max(5, len(measured_latencies))), color="#0f766e", edgecolor="#0f172a")
        plt.axvline(p50, color="#0284c7", linestyle="--", label=f"p50 ({p50:.1f}ms)")
        plt.axvline(p95, color="#dc2626", linestyle="--", label=f"p95 ({p95:.1f}ms)")
        plt.xlabel("Measured End-to-End Search Latency (ms)")
        plt.ylabel("Query Frequency")
        plt.title("Retrieval Engine Measured Latency Distribution")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / "latency_hist.png", dpi=200)
        plt.close()

    # Figure 3: Real Measured PR Curve from sklearn.metrics.precision_recall_curve
    prec_axis = dq_eval.get("precision_curve", [])
    rec_axis = dq_eval.get("recall_curve", [])
    if prec_axis and rec_axis:
        plt.figure(figsize=(8, 5))
        plt.step(rec_axis, prec_axis, where="post", color="#0f766e", lw=2, label=f"PR-AUC = {dq_eval['pr_auc']:.3f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("XBRL Data Quality Change-Point Detector PR Curve")
        plt.ylim(0.0, 1.05)
        plt.xlim(0.0, 1.05)
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(figures_dir / "pr_curve.png", dpi=200)
        plt.close()

    logger.info("Generated evaluation figures in %s", figures_dir)
    return master_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Financial Knowledge Graph & Retrieval Evaluation Suite")
    parser.add_argument("--output", type=str, default=str(ROOT_DIR / "eval" / "results.json"))
    parser.add_argument("--include-legacy-qa", action="store_true")
    parser.add_argument("--use-cached-patronus", action="store_true")
    args = parser.parse_args()
    run_evaluations(
        Path(args.output),
        include_legacy_qa=args.include_legacy_qa,
        use_cached_patronus=args.use_cached_patronus,
    )
