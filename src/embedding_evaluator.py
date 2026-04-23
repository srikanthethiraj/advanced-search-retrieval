"""Embedding model comparison and evaluation.

Compares Amazon Titan Embed V2 against Cohere Embed on the same
corpus. Measures latency, vector quality (cosine similarity between
related passages), and retrieval accuracy.
"""

from __future__ import annotations

import json
import time

import boto3
from botocore.exceptions import ClientError

from .exceptions import EmbeddingError
from .models import EmbeddingBenchmark


class EmbeddingModel:
    """Wrapper for a Bedrock embedding model."""

    def __init__(self, model_id: str, region: str = "us-east-1") -> None:
        self.model_id = model_id
        self.region = region
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def embed(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        try:
            if "cohere" in self.model_id:
                body = json.dumps({
                    "texts": [text],
                    "input_type": "search_document",
                })
            else:
                body = json.dumps({"inputText": text})

            response = self._client.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=body,
            )
            result = json.loads(response["body"].read())

            if "cohere" in self.model_id:
                return result["embeddings"][0]
            return result["embedding"]

        except ClientError as exc:
            raise EmbeddingError(f"Embedding failed ({self.model_id}): {exc}") from exc

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        embeddings = []
        for text in texts:
            embeddings.append(self.embed(text))
            time.sleep(0.2)  # throttle
        return embeddings

    @property
    def dimensions(self) -> int:
        if "titan" in self.model_id.lower():
            return 1024
        if "cohere" in self.model_id.lower():
            return 1024
        return 1024  # default


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def benchmark_embedding_model(
    model: EmbeddingModel,
    texts: list[str],
) -> EmbeddingBenchmark:
    """Benchmark an embedding model on latency and dimensions."""
    latencies = []

    for text in texts:
        start = time.monotonic()
        model.embed(text)
        latencies.append((time.monotonic() - start) * 1000)
        time.sleep(0.3)

    return EmbeddingBenchmark(
        model_id=model.model_id,
        dimensions=model.dimensions,
        avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0,
    )
