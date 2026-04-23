"""Data models for Advanced Search & Retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SearchResult:
    """A single search result with score and metadata."""
    chunk_id: str
    text: str
    score: float
    source: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalMetrics:
    """Retrieval evaluation metrics."""
    mrr: float = 0.0          # Mean Reciprocal Rank
    ndcg: float = 0.0         # Normalized Discounted Cumulative Gain
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    k: int = 5

    def summary(self) -> str:
        return (
            f"MRR: {self.mrr:.4f} | NDCG@{self.k}: {self.ndcg:.4f} | "
            f"P@{self.k}: {self.precision_at_k:.4f} | R@{self.k}: {self.recall_at_k:.4f}"
        )


@dataclass
class ChunkingResult:
    """Result of a chunking strategy evaluation."""
    strategy: str
    num_chunks: int
    avg_chunk_size: float
    min_chunk_size: int
    max_chunk_size: int
    metrics: EvalMetrics = field(default_factory=EvalMetrics)


@dataclass
class EmbeddingBenchmark:
    """Result of an embedding model benchmark."""
    model_id: str
    dimensions: int
    avg_latency_ms: float
    metrics: EvalMetrics = field(default_factory=EvalMetrics)


@dataclass
class HybridSearchConfig:
    """Configuration for hybrid search weighting."""
    vector_weight: float = 0.75
    keyword_weight: float = 0.25
    rerank: bool = True
    top_k: int = 5
