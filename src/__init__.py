"""Advanced Search & Retrieval — Article 5.

Optimizing RAG search quality with chunking comparison,
embedding evaluation, hybrid search, reranking, and query processing.
"""

from .chunking_evaluator import evaluate_chunking
from .embedding_evaluator import EmbeddingModel, benchmark_embedding_model, cosine_similarity
from .evaluator import evaluate_retrieval
from .hybrid_search import HybridSearch
from .query_processor import QueryProcessor
