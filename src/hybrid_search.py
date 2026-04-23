"""Hybrid search — combines vector similarity with keyword matching.

Article 4 used pure vector search. This module adds keyword search
and combines both with configurable weighting (default: 75% vector,
25% keyword). Reranking with Bedrock refines the final results.
"""

from __future__ import annotations

import json

import boto3

from .embedding_evaluator import EmbeddingModel, cosine_similarity
from .exceptions import RerankerError, SearchError
from .models import HybridSearchConfig, SearchResult


class HybridSearch:
    """Combines vector and keyword search with optional reranking."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        config: HybridSearchConfig | None = None,
        region: str = "us-east-1",
    ) -> None:
        self._embeddings = embedding_model
        self._config = config or HybridSearchConfig()
        self._region = region
        self._bedrock = boto3.client("bedrock-runtime", region_name=region)

    def search(
        self,
        query: str,
        corpus: list[dict],
    ) -> list[SearchResult]:
        """Hybrid search over an in-memory corpus.

        Each corpus item: {"id": str, "text": str, "metadata": dict}
        """
        # Vector search
        query_embedding = self._embeddings.embed(query)
        vector_scores = {}
        for item in corpus:
            if "embedding" not in item:
                item["embedding"] = self._embeddings.embed(item["text"])
            score = cosine_similarity(query_embedding, item["embedding"])
            vector_scores[item["id"]] = score

        # Keyword search
        keyword_scores = self._keyword_search(query, corpus)

        # Combine scores
        combined = {}
        all_ids = set(vector_scores.keys()) | set(keyword_scores.keys())
        for doc_id in all_ids:
            v_score = vector_scores.get(doc_id, 0.0)
            k_score = keyword_scores.get(doc_id, 0.0)
            combined[doc_id] = (
                self._config.vector_weight * v_score
                + self._config.keyword_weight * k_score
            )

        # Sort by combined score
        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        top_k = ranked[: self._config.top_k]

        # Build results
        corpus_map = {item["id"]: item for item in corpus}
        results = []
        for doc_id, score in top_k:
            item = corpus_map[doc_id]
            results.append(SearchResult(
                chunk_id=doc_id,
                text=item["text"],
                score=score,
                metadata=item.get("metadata", {}),
            ))

        # Rerank if enabled
        if self._config.rerank and results:
            results = self.rerank(query, results)

        return results

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        """Rerank results using Bedrock foundation model scoring."""
        if not results:
            return results

        # Use the model to score relevance of each result
        scored = []
        for result in results:
            prompt = (
                f"Rate the relevance of this passage to the query on a scale of 0-10.\n"
                f"Query: {query}\n"
                f"Passage: {result.text[:500]}\n"
                f"Return only the number."
            )
            try:
                response = self._bedrock.converse(
                    modelId="us.amazon.nova-micro-v1:0",
                    messages=[{"role": "user", "content": [{"text": prompt}]}],
                    inferenceConfig={"maxTokens": 10},
                )
                score_text = response["output"]["message"]["content"][0]["text"].strip()
                # Extract numeric score
                import re
                match = re.search(r"(\d+(?:\.\d+)?)", score_text)
                rerank_score = float(match.group(1)) / 10.0 if match else result.score
            except Exception:
                rerank_score = result.score

            scored.append((rerank_score, result))

        scored.sort(key=lambda x: x[0], reverse=True)
        reranked = []
        for score, result in scored:
            reranked.append(SearchResult(
                chunk_id=result.chunk_id,
                text=result.text,
                score=score,
                metadata=result.metadata,
            ))
        return reranked

    @staticmethod
    def _keyword_search(query: str, corpus: list[dict]) -> dict[str, float]:
        """Simple TF-based keyword scoring."""
        query_terms = set(query.lower().split())
        scores = {}
        for item in corpus:
            text_lower = item["text"].lower()
            matches = sum(1 for term in query_terms if term in text_lower)
            scores[item["id"]] = matches / len(query_terms) if query_terms else 0.0
        return scores
