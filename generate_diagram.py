"""Generate Article 5 diagrams — Search Pipeline + Evaluation, IMAGE_GUIDE.md style.

Rules: LR, white bg, Helvetica, #232F3E edges at 2.0,
dashed for AI/model calls, solid for data flow,
group related pipeline nodes in single clusters.
"""

import os
os.chdir("/tmp")

from diagrams import Diagram, Cluster, Edge
from diagrams.aws.ml import Bedrock
from diagrams.aws.analytics import AmazonOpensearchService
from diagrams.aws.compute import Lambda
from diagrams.aws.general import User

STYLE = {
    "graph_attr": {"bgcolor": "white", "fontname": "Helvetica", "pad": "0.5"},
    "node_attr": {"fontname": "Helvetica"},
    "edge_attr": {"color": "#232F3E", "penwidth": "2.0"},
}

# Diagram 1: Search Pipeline
with Diagram("", show=False, direction="LR", filename="article-5-search", **STYLE):

    user = User("User Query")

    with Cluster("Search Pipeline"):
        expand = Lambda("Expand / Decompose")
        embed = Bedrock("Titan Embed V2")
        vector = AmazonOpensearchService("Vector Search")
        keyword = AmazonOpensearchService("Keyword Search")
        rerank = Bedrock("Nova Micro Reranker")
        generate = Bedrock("Nova Lite")

    user >> expand >> embed
    embed >> vector
    embed >> keyword
    vector >> Edge(style="dashed") >> rerank
    keyword >> Edge(style="dashed") >> rerank
    rerank >> Edge(style="dashed") >> generate


# Diagram 2: Evaluation Framework — linear LR flow
with Diagram("", show=False, direction="LR", filename="article-5-eval", **STYLE):

    queries = User("Test Queries")

    with Cluster("Evaluation Pipeline"):
        strategies = Lambda("Vector / Hybrid /\nHybrid + Rerank")
        metrics = AmazonOpensearchService("MRR / NDCG\nP@K / R@K")

    queries >> strategies >> metrics
