"""Retrieval evaluation metrics — MRR and NDCG.

Measures how well the search system ranks relevant results.
These are the standard metrics for evaluating RAG retrieval quality.
"""

from __future__ import annotations

import math

from .models import EvalMetrics, SearchResult


def evaluate_retrieval(
    results: list[SearchResult],
    relevant_ids: set[str],
    k: int = 5,
) -> EvalMetrics:
    """Evaluate retrieval quality against known relevant documents.

    Args:
        results: Ranked search results
        relevant_ids: Set of chunk IDs that are known to be relevant
        k: Cutoff for metrics
    """
    top_k = results[:k]

    mrr = compute_mrr(top_k, relevant_ids)
    ndcg = compute_ndcg(top_k, relevant_ids)
    precision = compute_precision_at_k(top_k, relevant_ids)
    recall = compute_recall_at_k(top_k, relevant_ids)

    return EvalMetrics(
        mrr=mrr,
        ndcg=ndcg,
        precision_at_k=precision,
        recall_at_k=recall,
        k=k,
    )


def compute_mrr(results: list[SearchResult], relevant_ids: set[str]) -> float:
    """Mean Reciprocal Rank — how high is the first relevant result?"""
    for i, result in enumerate(results):
        if result.chunk_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def compute_ndcg(results: list[SearchResult], relevant_ids: set[str]) -> float:
    """Normalized Discounted Cumulative Gain — rewards relevant results ranked higher."""
    dcg = 0.0
    for i, result in enumerate(results):
        rel = 1.0 if result.chunk_id in relevant_ids else 0.0
        dcg += rel / math.log2(i + 2)  # i+2 because log2(1) = 0

    # Ideal DCG: all relevant docs at the top
    ideal_count = min(len(relevant_ids), len(results))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_count))

    return dcg / idcg if idcg > 0 else 0.0


def compute_precision_at_k(results: list[SearchResult], relevant_ids: set[str]) -> float:
    """Precision@K — what fraction of top-K results are relevant?"""
    if not results:
        return 0.0
    relevant_in_top_k = sum(1 for r in results if r.chunk_id in relevant_ids)
    return relevant_in_top_k / len(results)


def compute_recall_at_k(results: list[SearchResult], relevant_ids: set[str]) -> float:
    """Recall@K — what fraction of all relevant docs appear in top-K?"""
    if not relevant_ids:
        return 0.0
    relevant_in_top_k = sum(1 for r in results if r.chunk_id in relevant_ids)
    return relevant_in_top_k / len(relevant_ids)
