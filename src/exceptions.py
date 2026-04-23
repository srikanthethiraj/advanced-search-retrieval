"""Custom exceptions for Advanced Search & Retrieval."""


class SearchError(Exception):
    """Base exception for search errors."""


class ChunkingError(SearchError):
    """Error during chunking evaluation."""


class EmbeddingError(SearchError):
    """Error during embedding generation or evaluation."""


class RerankerError(SearchError):
    """Error during reranking."""


class QueryProcessingError(SearchError):
    """Error during query expansion or decomposition."""
