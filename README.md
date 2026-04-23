# Advanced Search & Retrieval

Optimized RAG search with chunking comparison, embedding evaluation, hybrid search, reranking, and intelligent query processing — building on the infrastructure from Part 4.

This is **Part 5** of a hands-on series on building AI applications with AWS.

## Hey, I'm Srikanth 👋

I'm a cloud engineer at AWS based in Austin, Texas. In Part 4, we built a RAG knowledge base with vector stores, embeddings, and document processing. It works — ask a question, get an answer grounded in your documents.

But "works" and "works well" are different things.

Part 4's pure vector search has a blind spot. It's great at semantic similarity — "cold starts" matches "execution environment initialization." But it misses exact terms. Search for "t3.small.search" and vector search returns results about instance types in general, not the specific one you asked about.

This project makes the search smarter. Hybrid retrieval that combines vectors with keywords. Reranking that puts the best results first. Query expansion that finds what you meant, not just what you typed. And evaluation metrics that tell you exactly how good your search is.

Let's build it.

> Follow along on my blog: [blog.srikanthethiraj.com](https://blog.srikanthethiraj.com/)
> Connect with me: [LinkedIn](https://www.linkedin.com/in/srikanthethiraj/)

---

## Why This Matters — Before vs After

| | Part 4 (Knowledge Base) | With This System (Part 5) |
|---|---|---|
| **Search** | Pure vector (cosine similarity) | Hybrid: 75% vector + 25% keyword |
| **Ranking** | Single-pass similarity score | Two-pass: similarity then reranking with Nova Micro |
| **Query handling** | Direct embedding | Expansion for simple queries, decomposition for complex ones |
| **Chunking** | Semantic only | Three strategies compared with metrics |
| **Evaluation** | None — "it looks right" | MRR, NDCG, Precision@K, Recall@K |

### The Pattern You're Learning

> **Expand → Embed → Search (vector + keyword) → Rerank → Generate → Evaluate**

Part 4 was: embed → search → generate. This project adds query intelligence on the front end, hybrid search and reranking in the middle, and quality measurement on the back end.

## What You'll Learn

- Comparing three chunking strategies (fixed-size, hierarchical, semantic)
- Benchmarking embedding models (Titan Embed V2)
- Hybrid search combining vector similarity with keyword matching
- Reranking with Bedrock Nova Micro for relevance scoring
- Query expansion for simple queries (find different phrasings)
- Query decomposition for complex multi-part questions
- Evaluation metrics: MRR, NDCG, Precision@K, Recall@K

## Architecture

```
❓ User Query
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│                    Search Pipeline                         │
│                                                            │
│  Expand/Decompose ──► Titan Embed V2                       │
│                            │                               │
│                     ┌──────┴──────┐                        │
│                     ▼             ▼                        │
│               Vector Search  Keyword Search                │
│                     │             │                        │
│                     └──────┬──────┘                        │
│                            ▼                               │
│                    Nova Micro Reranker                      │
│                            │                               │
│                            ▼                               │
│                       Nova Lite ──► Answer                  │
└──────────────────────────────────────────────────────────┘
```

## How It Works — Six Phases

Each phase adds a layer of intelligence to the basic vector search from Part 4.

### Phase 1: Chunking Comparison

Three strategies side by side on the same corpus. The differences matter for retrieval quality.

**Fixed-size (512 chars with overlap):** Simple and predictable. Cuts through sentences and separates headings from content. Produces many small fragments.

**Hierarchical (section-aware):** Splits by section titles first, then by paragraphs within large sections. Each chunk includes its section title for context.

**Semantic (paragraph-aware):** Respects natural document structure — paragraph boundaries, section breaks, sentence endings. Produces fewer, more coherent chunks.

**What you get:** Data to make an informed choice about chunking strategy instead of guessing.

```
Strategy               Chunks   Avg Size    Min    Max
fixed-512                  69        162      1    512
hierarchical               26        345    192    614
semantic                   14        643    240    796
```

### Phase 2: Embedding Benchmark

Amazon Titan Embed V2 converts text to 1024-dimensional vectors. We measure latency and verify that semantically related texts produce similar vectors while unrelated texts don't.

**What you get:** Confidence that the embedding model understands your domain, plus latency numbers for capacity planning.

```
Model:      amazon.titan-embed-text-v2:0
Dimensions: 1024
Avg latency: 244ms

Similarity: Lambda ↔ S3 content: 0.04 (unrelated)
Similarity: S3 ↔ Bedrock content: 0.16 (both AWS topics)
```

### Phase 3: Hybrid Search

The core upgrade from Part 4. Instead of pure vector search, we combine 75% vector similarity with 25% keyword matching. The keyword component catches exact terms that vector search might miss.

**What you get:** Better results for queries that mix semantic intent with specific terms.

```
Query: "How do Lambda cold starts work?"
[1] (0.6942) When Lambda runs your function, it creates an execution environment...
[2] (0.2908) Lambda automatically scales your function...
[3] (0.2851) AWS Lambda is a serverless compute service...
```

### Phase 4: Reranking

Hybrid search gets the right documents into the top-K. Reranking puts them in the right order. Nova Micro scores each result's relevance to the query on a 0-10 scale.

**What you get:** Better ordering. The cold starts passage scores 0.80 while unrelated S3 content drops to 0.00.

```
Reranked:
[1] (0.80) When Lambda runs your function, it creates an execution environment...
[2] (0.50) Lambda automatically scales your function...
[3] (0.30) AWS Lambda is a serverless compute service...
[4] (0.00) S3 lifecycle policies... (irrelevant — pushed to bottom)
```

### Phase 5: Query Processing

Simple queries get expanded into related searches. Complex queries get decomposed into sub-questions.

**What you get:** Better recall. Expansion catches different phrasings. Decomposition breaks multi-part questions into answerable pieces.

```
Simple: "Lambda cold starts"
→ "How to reduce Lambda function cold start latency"
→ "Strategies for minimizing AWS Lambda initialization delays"

Complex: "Compare Lambda cold starts with ECS task startup times"
→ "What are Lambda cold start times?"
→ "What are ECS task startup times?"
→ "How do they compare in performance?"
```

### Phase 6: Evaluation

Five test queries with known relevant passages, scored on four metrics.

**What you get:** Objective measurement of search quality instead of "it looks right."

```
Query                                            MRR   NDCG    P@5    R@5
How do Lambda cold starts work?                1.000  1.000  0.600  1.000
What vector stores does Bedrock KB support?    1.000  0.956  0.800  1.000
How does S3 versioning protect data?           1.000  1.000  0.200  1.000
What embedding models are available?           1.000  0.920  0.400  1.000
How do I set up Lambda event triggers?         1.000  0.854  0.800  0.500
AVERAGE                                        1.000  0.946  0.560  0.900
```

MRR of 1.0 means the most relevant result is always ranked first. NDCG of 0.946 means overall ranking quality is excellent. Recall of 0.90 means we're finding 90% of all relevant passages in the top 5.

---

## Prerequisites

Before you start, you'll need:

1. **Python 3.10+** installed on your machine
2. **An AWS account** with access to Amazon Bedrock
3. **AWS CLI** installed and configured

If you completed Parts 1-4, you already have all of this set up.

### Enable Bedrock Model Access

You need three models enabled:
1. **Amazon Titan Embed Text V2** — for embedding generation
2. **Amazon Nova Lite** — for query expansion/decomposition and answer generation
3. **Amazon Nova Micro** — for reranking

Go to AWS Console → Amazon Bedrock → Model access → Enable all three.

---

## Step-by-Step Setup Guide

### Step 1: Clone and Install

```bash
git clone https://github.com/srikanthethiraj/advanced-search-retrieval.git
cd advanced-search-retrieval
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Run the Demo

```bash
python demo.py --region us-east-1
```

You'll see all six phases — chunking comparison, embedding benchmark, hybrid search, reranking, query processing, and evaluation metrics.

No infrastructure to deploy — this project runs entirely against Bedrock APIs with in-memory search.

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ValidationException` on Bedrock | Use inference profile IDs (e.g., `us.amazon.nova-lite-v1:0`) not bare model IDs |
| `AccessDeniedException` on Bedrock | Enable model access in the Bedrock console for all three models |
| `ThrottlingException` | You're hitting Bedrock rate limits — the demo includes throttle pauses, but heavy usage may need backoff |
| `ModuleNotFoundError` | Activate your venv and run `pip install -r requirements.txt` |

## Tear Down

No infrastructure to tear down. This project runs entirely against Bedrock APIs with in-memory search. No OpenSearch domain, no DynamoDB table, no CloudFormation stack.

## Project Structure

```
advanced-search-retrieval/
├── demo.py                        # Full 6-phase demo
├── requirements.txt
├── README.md
├── samples/
│   ├── onboarding-guide.txt
│   ├── architecture-decisions.txt
│   └── ops-runbook.txt
├── src/
│   ├── __init__.py
│   ├── models.py                  # Data models (SearchResult, EvalMetrics, etc.)
│   ├── exceptions.py              # Custom exceptions
│   ├── chunking_evaluator.py      # Fixed, hierarchical, semantic chunking
│   ├── embedding_evaluator.py     # Titan Embed V2 benchmarking
│   ├── hybrid_search.py           # Vector + keyword search with reranking
│   ├── query_processor.py         # Query expansion and decomposition
│   ├── evaluator.py               # MRR, NDCG, Precision@K, Recall@K
│   └── test_queries.py            # Test queries with known relevant passages
└── tests/
    ├── unit/
    ├── integration/
    └── property/
```

## Connection to Part 4

| Concept | Part 4 (Knowledge Base) | Part 5 (This Project) |
|---|---|---|
| **Search** | Pure vector search | Hybrid vector + keyword |
| **Ranking** | Cosine similarity only | Cosine + reranking with Nova Micro |
| **Query** | Direct embedding | Expansion and decomposition |
| **Chunking** | Semantic only | Three strategies compared |
| **Evaluation** | Manual inspection | MRR, NDCG, P@K, R@K |

## What's Next in the Series

| Part | Project | What You'll Build | Skills You'll Gain |
|---|---|---|---|
| **1** | **[Insurance Claim Processor](https://github.com/srikanthethiraj/insurance-claim-processor)** | AI-powered document extraction and summarization | Bedrock basics, prompt templates, simple RAG, model comparison |
| **2** | **[Financial Services AI Assistant](https://github.com/srikanthethiraj/financial-ai-assistant)** | Customer service assistant with dynamic model selection | Model benchmarking, circuit breakers, cross-region resilience |
| **3** | **[Customer Feedback Pipeline](https://github.com/srikanthethiraj/customer-feedback-pipeline)** | Multimodal data processing | Comprehend, Textract, Transcribe, data formatting |
| **4** | **[RAG Knowledge Base](https://github.com/srikanthethiraj/rag-knowledge-base)** | Full RAG system with vector stores and embeddings | OpenSearch, DynamoDB, document chunking, embedding pipelines |
| **5** | **Advanced Search & Retrieval** (this project) | Optimized search with hybrid strategies and reranking | Chunking comparison, hybrid search, query expansion, evaluation metrics |
| **6** | **AI Support Assistant with Governance** | Production AI assistant with safety controls | Bedrock Guardrails, Prompt Management, Prompt Flows |

## License

MIT
