"""
Advanced Search & Retrieval — Demo Script

Demonstrates optimized RAG search building on Article 4's infrastructure:
1. Chunking strategy comparison (fixed vs hierarchical vs semantic)
2. Embedding model benchmarking (Titan Embed V2)
3. Hybrid search (vector + keyword with configurable weighting)
4. Reranking with Bedrock Nova Micro
5. Query expansion and decomposition
6. Retrieval evaluation (MRR, NDCG, Precision@K, Recall@K)

Usage:
    python demo.py --region us-east-1
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from src.chunking_evaluator import evaluate_chunking, SemanticChunker
from src.embedding_evaluator import EmbeddingModel, cosine_similarity, benchmark_embedding_model
from src.hybrid_search import HybridSearch
from src.query_processor import QueryProcessor
from src.evaluator import evaluate_retrieval
from src.models import HybridSearchConfig, SearchResult
from src.test_queries import TEST_QUERIES, find_relevant_chunks


def load_samples() -> str:
    """Load all sample documents into a single text corpus."""
    samples_dir = os.path.join(os.path.dirname(__file__), "samples")
    texts = []
    for f in sorted(os.listdir(samples_dir)):
        if f.endswith(".txt"):
            with open(os.path.join(samples_dir, f)) as fh:
                texts.append(fh.read())
    return "\n\n".join(texts)


def main():
    parser = argparse.ArgumentParser(description="Advanced Search & Retrieval demo")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    print("=" * 60)
    print("🔍 ADVANCED SEARCH & RETRIEVAL — DEMO")
    print("=" * 60)
    print(f"   Region: {args.region}")

    corpus_text = load_samples()
    print(f"   Corpus: {len(corpus_text):,} chars from sample documents")

    # ── Phase 1: Chunking Comparison ──
    print(f"\n{'=' * 60}")
    print("📐 PHASE 1: CHUNKING STRATEGY COMPARISON")
    print(f"{'=' * 60}")

    results = evaluate_chunking(corpus_text)
    print(f"\n   {'Strategy':<20} {'Chunks':>8} {'Avg Size':>10} {'Min':>6} {'Max':>6}")
    print(f"   {'─' * 20} {'─' * 8} {'─' * 10} {'─' * 6} {'─' * 6}")
    for r in results:
        print(f"   {r.strategy:<20} {r.num_chunks:>8} {r.avg_chunk_size:>10.0f} {r.min_chunk_size:>6} {r.max_chunk_size:>6}")

    # ── Phase 2: Embedding Benchmark ──
    print(f"\n{'=' * 60}")
    print("🧮 PHASE 2: EMBEDDING MODEL BENCHMARK")
    print(f"{'=' * 60}")

    titan = EmbeddingModel("amazon.titan-embed-text-v2:0", region=args.region)
    sample_texts = [
        "Lambda cold starts occur when a new execution environment is created.",
        "S3 versioning keeps multiple variants of an object.",
        "Bedrock Knowledge Bases enable RAG with vector stores.",
    ]

    print(f"\n   Benchmarking Titan Embed V2 on {len(sample_texts)} texts...")
    bench = benchmark_embedding_model(titan, sample_texts)
    print(f"   Model:      {bench.model_id}")
    print(f"   Dimensions: {bench.dimensions}")
    print(f"   Avg latency: {bench.avg_latency_ms:.0f}ms")

    # Similarity demo
    print(f"\n   Similarity matrix:")
    embeddings = [titan.embed(t) for t in sample_texts]
    for i in range(len(sample_texts)):
        for j in range(i + 1, len(sample_texts)):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            t1 = sample_texts[i][:40]
            t2 = sample_texts[j][:40]
            print(f"   [{sim:.4f}] \"{t1}...\" ↔ \"{t2}...\"")

    # ── Phase 3: Hybrid Search ──
    print(f"\n{'=' * 60}")
    print("🔀 PHASE 3: HYBRID SEARCH (75% vector + 25% keyword)")
    print(f"{'=' * 60}")

    # Build corpus chunks
    chunker = SemanticChunker(max_chunk_size=800)
    chunks = chunker.chunk(corpus_text)
    corpus = [{"id": f"chunk-{i:03d}", "text": c.text, "metadata": {}} for i, c in enumerate(chunks)]

    print(f"\n   Corpus: {len(corpus)} chunks")

    config = HybridSearchConfig(vector_weight=0.75, keyword_weight=0.25, rerank=False, top_k=5)
    hybrid = HybridSearch(titan, config=config, region=args.region)

    query = "How do I deploy to production?"
    print(f"\n   Query: \"{query}\"")
    print(f"   Weights: vector={config.vector_weight}, keyword={config.keyword_weight}")

    results = hybrid.search(query, corpus)
    print(f"\n   Top {len(results)} results:")
    for i, r in enumerate(results):
        preview = r.text[:80].replace("\n", " ")
        print(f"   [{i+1}] (score: {r.score:.4f}) {preview}...")

    # ── Phase 4: Reranking ──
    print(f"\n{'=' * 60}")
    print("🏆 PHASE 4: RERANKING WITH BEDROCK")
    print(f"{'=' * 60}")

    config_rerank = HybridSearchConfig(vector_weight=0.75, keyword_weight=0.25, rerank=True, top_k=5)
    hybrid_rerank = HybridSearch(titan, config=config_rerank, region=args.region)

    print(f"\n   Query: \"{query}\"")
    print(f"   Reranking top results with Nova Micro...")

    reranked = hybrid_rerank.search(query, corpus)
    print(f"\n   Reranked results:")
    for i, r in enumerate(reranked):
        preview = r.text[:80].replace("\n", " ")
        print(f"   [{i+1}] (score: {r.score:.4f}) {preview}...")

    # ── Phase 5: Query Processing ──
    print(f"\n{'=' * 60}")
    print("🧠 PHASE 5: QUERY EXPANSION & DECOMPOSITION")
    print(f"{'=' * 60}")

    qp = QueryProcessor(region=args.region)

    simple_query = "deployment process"
    print(f"\n   Simple query: \"{simple_query}\"")
    print(f"   Complex: {qp.is_complex(simple_query)}")
    expanded = qp.expand(simple_query)
    print(f"   Expanded to {len(expanded)} queries:")
    for q in expanded:
        print(f"     → {q}")

    complex_query = "Compare our deployment process with our database backup strategy"
    print(f"\n   Complex query: \"{complex_query}\"")
    print(f"   Complex: {qp.is_complex(complex_query)}")
    decomposed = qp.decompose(complex_query)
    print(f"   Decomposed into {len(decomposed)} sub-queries:")
    for q in decomposed:
        print(f"     → {q}")

    # ── Phase 6: Evaluation ──
    print(f"\n{'=' * 60}")
    print("📊 PHASE 6: RETRIEVAL EVALUATION (MRR, NDCG)")
    print(f"{'=' * 60}")

    print(f"\n   Evaluating {len(TEST_QUERIES)} test queries...")
    print(f"\n   {'Query':<45} {'MRR':>6} {'NDCG':>6} {'P@5':>6} {'R@5':>6}")
    print(f"   {'─' * 45} {'─' * 6} {'─' * 6} {'─' * 6} {'─' * 6}")

    all_metrics = []
    for tq in TEST_QUERIES:
        relevant_ids = find_relevant_chunks(corpus, tq["relevant_keywords"])
        search_results = hybrid.search(tq["query"], corpus)
        metrics = evaluate_retrieval(search_results, relevant_ids, k=5)
        all_metrics.append(metrics)

        q_short = tq["query"][:43]
        print(f"   {q_short:<45} {metrics.mrr:>6.3f} {metrics.ndcg:>6.3f} "
              f"{metrics.precision_at_k:>6.3f} {metrics.recall_at_k:>6.3f}")

    # Averages
    avg_mrr = sum(m.mrr for m in all_metrics) / len(all_metrics)
    avg_ndcg = sum(m.ndcg for m in all_metrics) / len(all_metrics)
    avg_p = sum(m.precision_at_k for m in all_metrics) / len(all_metrics)
    avg_r = sum(m.recall_at_k for m in all_metrics) / len(all_metrics)
    print(f"   {'─' * 45} {'─' * 6} {'─' * 6} {'─' * 6} {'─' * 6}")
    print(f"   {'AVERAGE':<45} {avg_mrr:>6.3f} {avg_ndcg:>6.3f} {avg_p:>6.3f} {avg_r:>6.3f}")

    print(f"\n{'=' * 60}")
    print("✅ Demo complete.")


if __name__ == "__main__":
    main()
