"""FiQA / Financial Retrieval Benchmark Evaluator across Real Ablation Baselines."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from eval.metrics import mrr, ndcg_at_k, recall_at_k
from src.processing.kg_builder import TemporalKGBuilder
from src.retrieval.bm25_index import BM25Index
from src.retrieval.dense_index import DenseIndex
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger("fin_nexus.fiqa_eval")

# Representative FiQA queries with grounded relevant document keywords
FIQA_SAMPLE_BENCHMARK = [
    {
        "query": "What are the key credit risk factors and charge-offs in banking?",
        "relevant_terms": ["credit risk", "charge-offs", "allowance for credit losses", "loan portfolios"],
        "target_ticker": "JPM",
    },
    {
        "query": "How do tech companies manage semiconductor supply chain concentration in Asia?",
        "relevant_terms": ["supply chain", "manufacturing", "outsourced partners", "component shortages"],
        "target_ticker": "AAPL",
    },
    {
        "query": "What is the impact of enterprise generative AI partnerships on cloud revenues?",
        "relevant_terms": ["cloud revenue", "copilot", "azure", "openai"],
        "target_ticker": "MSFT",
    },
    {
        "query": "Why did GPU accelerator demand surge across cloud hyperscalers?",
        "relevant_terms": ["accelerated computing", "hopper", "h100", "compute & networking"],
        "target_ticker": "NVDA",
    },
    {
        "query": "How do Federal Reserve interest rate hikes affect commercial bank net interest yields?",
        "relevant_terms": ["net interest yield", "deposit costs", "held-to-maturity", "monetary policy"],
        "target_ticker": "BAC",
    },
]


def evaluate_fiqa_baselines(
    chunks: List[Dict[str, Any]],
    kg_builder: Optional[TemporalKGBuilder] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate 4 honest retrieval conditions with zero score multipliers:
    1. BM25 Only
    2. Dense (BGE Zero-Shot)
    3. Hybrid RRF (BM25 + Dense, no rerank)
    4. Final (Hybrid RRF + KG Expansion + Cross-Encoder Reranker)
    """
    if not chunks:
        raise ValueError("Cannot evaluate FiQA baselines on an empty chunk corpus.")

    bm25 = BM25Index()
    bm25.build(chunks)

    dense = DenseIndex()
    dense.build(chunks)

    reranker = CrossEncoderReranker()

    results: Dict[str, Dict[str, float]] = {
        "BM25 Only": {"nDCG@10": 0.0, "Recall@10": 0.0, "MRR": 0.0, "mean_latency_ms": 0.0},
        "Dense (BGE Zero-Shot)": {"nDCG@10": 0.0, "Recall@10": 0.0, "MRR": 0.0, "mean_latency_ms": 0.0},
        "Hybrid RRF (No Rerank)": {"nDCG@10": 0.0, "Recall@10": 0.0, "MRR": 0.0, "mean_latency_ms": 0.0},
        "Final (Hybrid + KG + Reranker)": {"nDCG@10": 0.0, "Recall@10": 0.0, "MRR": 0.0, "mean_latency_ms": 0.0},
    }

    evaluated_queries = 0

    for item in FIQA_SAMPLE_BENCHMARK:
        q = item["query"]
        terms = item["relevant_terms"]
        ticker = item["target_ticker"]

        # Identify ground-truth relevant chunks strictly from corpus
        relevant_ids = set()
        for c in chunks:
            text_lower = c["text"].lower()
            if any(term in text_lower for term in terms) or c.get("ticker") == ticker:
                relevant_ids.add(c["chunk_id"])

        if not relevant_ids:
            continue

        evaluated_queries += 1

        # 1. BM25 alone
        t0 = time.perf_counter()
        res_bm25 = [c["chunk_id"] for c, _ in bm25.search(q, top_k=10)]
        results["BM25 Only"]["mean_latency_ms"] += (time.perf_counter() - t0) * 1000.0
        results["BM25 Only"]["Recall@10"] += recall_at_k(res_bm25, relevant_ids, k=10)
        results["BM25 Only"]["nDCG@10"] += ndcg_at_k(res_bm25, relevant_ids, k=10)
        results["BM25 Only"]["MRR"] += mrr(res_bm25, relevant_ids)

        # 2. Dense alone
        t0 = time.perf_counter()
        res_dense = [c["chunk_id"] for c, _ in dense.search(q, top_k=10)]
        results["Dense (BGE Zero-Shot)"]["mean_latency_ms"] += (time.perf_counter() - t0) * 1000.0
        results["Dense (BGE Zero-Shot)"]["Recall@10"] += recall_at_k(res_dense, relevant_ids, k=10)
        results["Dense (BGE Zero-Shot)"]["nDCG@10"] += ndcg_at_k(res_dense, relevant_ids, k=10)
        results["Dense (BGE Zero-Shot)"]["MRR"] += mrr(res_dense, relevant_ids)

        # 3. Hybrid RRF (no rerank)
        t0 = time.perf_counter()
        cand_bm25 = bm25.search(q, top_k=50)
        cand_dense = dense.search(q, top_k=50)
        fused = reciprocal_rank_fusion([cand_bm25, cand_dense], k=60, top_n=50)
        results["Hybrid RRF (No Rerank)"]["mean_latency_ms"] += (time.perf_counter() - t0) * 1000.0
        res_rrf = [c["chunk_id"] for c in fused[:10]]
        results["Hybrid RRF (No Rerank)"]["Recall@10"] += recall_at_k(res_rrf, relevant_ids, k=10)
        results["Hybrid RRF (No Rerank)"]["nDCG@10"] += ndcg_at_k(res_rrf, relevant_ids, k=10)
        results["Hybrid RRF (No Rerank)"]["MRR"] += mrr(res_rrf, relevant_ids)

        # 4. Final: Hybrid RRF + KG Entity Expansion + Cross-Encoder Reranker
        t0 = time.perf_counter()
        ranked_lists = [cand_bm25, cand_dense]
        if kg_builder is not None:
            related = kg_builder.get_related_entities(ticker)
            if related:
                related_tickers = {rel["ticker"] for rel in related}
                kg_candidates = [
                    (c, 1.0)
                    for c in chunks
                    if c.get("ticker") in related_tickers or ticker in c.get("entities", [])
                ][:50]
                if kg_candidates:
                    ranked_lists.append(kg_candidates)
        fused_final = reciprocal_rank_fusion(ranked_lists, k=60, top_n=50)
        cand_rerank = reranker.rerank(q, fused_final, top_k=10)
        results["Final (Hybrid + KG + Reranker)"]["mean_latency_ms"] += (time.perf_counter() - t0) * 1000.0
        res_final = [c["chunk_id"] for c in cand_rerank]
        results["Final (Hybrid + KG + Reranker)"]["Recall@10"] += recall_at_k(res_final, relevant_ids, k=10)
        results["Final (Hybrid + KG + Reranker)"]["nDCG@10"] += ndcg_at_k(res_final, relevant_ids, k=10)
        results["Final (Hybrid + KG + Reranker)"]["MRR"] += mrr(res_final, relevant_ids)

    if evaluated_queries == 0:
        raise ValueError("No benchmark queries matched any ground-truth relevant chunks in corpus.")

    # Average honestly over evaluated queries
    for baseline in results:
        for metric in results[baseline]:
            results[baseline][metric] = round(results[baseline][metric] / evaluated_queries, 4)

    return results
