"""Query expansion and decomposition using foundation models.

Simple queries work fine with vector search. Complex queries don't.
"Compare Lambda cold starts with ECS task startup times" needs to be
decomposed into sub-queries. Ambiguous queries need expansion.
This module handles both.
"""

from __future__ import annotations

import json
import re

import boto3

from .exceptions import QueryProcessingError


class QueryProcessor:
    """Expands and decomposes queries using Bedrock."""

    def __init__(self, region: str = "us-east-1", model_id: str = "us.amazon.nova-lite-v1:0") -> None:
        self._client = boto3.client("bedrock-runtime", region_name=region)
        self._model_id = model_id

    def expand(self, query: str) -> list[str]:
        """Expand a query into multiple related search queries.

        "Lambda cold starts" → [
            "Lambda cold starts",
            "Lambda execution environment initialization",
            "Lambda provisioned concurrency warm starts",
        ]
        """
        prompt = (
            "Generate 3 alternative search queries for the following question. "
            "Each should capture a different angle or use different terminology. "
            "Return only the queries, one per line, no numbering.\n\n"
            f"Original query: {query}"
        )

        try:
            response = self._client.converse(
                modelId=self._model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": 256},
            )
            text = response["output"]["message"]["content"][0]["text"]
            expanded = [q.strip() for q in text.strip().split("\n") if q.strip()]
            # Always include the original
            return [query] + expanded[:3]
        except Exception as exc:
            # Fallback: just return the original
            return [query]

    def decompose(self, query: str) -> list[str]:
        """Decompose a complex query into simpler sub-queries.

        "Compare Lambda and ECS startup times and costs" → [
            "What are Lambda cold start times?",
            "What are ECS task startup times?",
            "How do Lambda and ECS costs compare?",
        ]
        """
        prompt = (
            "Break this complex question into 2-3 simpler sub-questions that "
            "can each be answered independently. Return only the sub-questions, "
            "one per line, no numbering.\n\n"
            f"Complex question: {query}"
        )

        try:
            response = self._client.converse(
                modelId=self._model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": 256},
            )
            text = response["output"]["message"]["content"][0]["text"]
            sub_queries = [q.strip() for q in text.strip().split("\n") if q.strip()]
            return sub_queries[:4] if sub_queries else [query]
        except Exception:
            return [query]

    def is_complex(self, query: str) -> bool:
        """Heuristic: does this query need decomposition?"""
        complex_signals = ["compare", "difference between", "vs", "and also", "both", "versus"]
        query_lower = query.lower()
        return any(signal in query_lower for signal in complex_signals)

    def process(self, query: str) -> list[str]:
        """Auto-process a query: decompose if complex, expand if simple."""
        if self.is_complex(query):
            return self.decompose(query)
        return self.expand(query)
