"""Test queries with known relevant passages for evaluation.

Each query has a set of relevant chunk IDs that should appear in results.
Used to compute MRR, NDCG, Precision@K, and Recall@K.
"""

# Queries and the keywords that identify relevant chunks
TEST_QUERIES = [
    {
        "query": "How do I deploy to production?",
        "relevant_keywords": ["deploy", "canary", "rollout", "staging", "pipeline"],
    },
    {
        "query": "What database do we use and why?",
        "relevant_keywords": ["postgresql", "rds", "pgbouncer", "connection pool", "database"],
    },
    {
        "query": "What should I do when API latency spikes?",
        "relevant_keywords": ["latency", "connection pool", "cache hit rate", "pgbouncer", "dashboard"],
    },
    {
        "query": "How does our caching strategy work?",
        "relevant_keywords": ["redis", "elasticache", "cache", "ttl", "write-through"],
    },
    {
        "query": "How do I set up my local development environment?",
        "relevant_keywords": ["dev-setup", "docker", "clone", "monorepo", "local development"],
    },
]


def find_relevant_chunks(chunks: list[dict], keywords: list[str]) -> set[str]:
    """Find chunk IDs that contain any of the relevant keywords."""
    relevant = set()
    for chunk in chunks:
        text_lower = chunk["text"].lower()
        if any(kw.lower() in text_lower for kw in keywords):
            relevant.add(chunk["id"])
    return relevant
