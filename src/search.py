import sys
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

es = Elasticsearch("http://localhost:9200")
INDEX_NAME = "tickets"

model = SentenceTransformer(
    "microsoft/harrier-oss-v1-0.6b",
    model_kwargs={"torch_dtype": "bfloat16"}
)


def embed_query(query: str) -> list[float]:
    instructed_query = (
        "Instruct: Given a search query in Catalan or Spanish for the institution's ticket system,"
        "retrieve relevant IT department tickets describing the same issue.\n"
        f"Query: {query}"
    )
    vec = model.encode(instructed_query, normalize_embeddings=True)
    return vec.tolist()


def hybrid_search_tickets(
    query: str,
    top_k: int = 10,
    candidate_pool: int = 40,
    rrf_k: int = 60,
    lexical_weight: float = 0.8,
    dense_weight: float = 1.2,
    min_cosine_similarity: float = 0.65,
):
    query_vector = embed_query(query)

    lexical_query = {
        "size": candidate_pool,
        "_source": ["number", "subject", "creation_date", "url"],
        "query": {
            "multi_match": {
                "query": query,
                "fields": [
                    "subject.ca", # Subjects aren't given more weight since they
                    "subject.es", # tend to be rather vague
                    "text.ca",
                    "text.es",
                ],
                "type": "best_fields",
                # "minimum_should_match": "60%",
            }
        },
    }

    dense_query = {
        "size": candidate_pool,
        "_source": ["number", "subject", "creation_date", "url"],
        "knn": {
            "field": "chunks.embedding",
            "query_vector": query_vector,
            "k": candidate_pool,
            "num_candidates": candidate_pool * 4,
            "similarity": min_cosine_similarity,
            "inner_hits": {
                "size": 1,
                "_source": ["chunks.text", "chunks.chunk_index"],
            },
        },
    }

    response = es.msearch(
        searches=[
            {"index": INDEX_NAME}, lexical_query,
            {"index": INDEX_NAME}, dense_query,
        ]
    )

    lexical_hits = response["responses"][0]["hits"]["hits"]
    dense_hits = response["responses"][1]["hits"]["hits"]

    fused_scores = {}
    docs_by_id = {}
    debug_info = {}

    for rank, hit in enumerate(lexical_hits, start=1):
        doc_id = hit["_id"]
        docs_by_id[doc_id] = hit["_source"]
        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + lexical_weight * (1.0 / (rrf_k + rank))
        debug_info.setdefault(doc_id, {})["lex"] = f"#{rank} ({hit['_score']:.2f})"

    for rank, hit in enumerate(dense_hits, start=1):
        doc_id = hit["_id"]
        docs_by_id.setdefault(doc_id, hit["_source"])
        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + dense_weight * (1.0 / (rrf_k + rank))
        debug_info.setdefault(doc_id, {})["dense"] = f"#{rank} (cos={hit['_score']:.3f})"

        inner = hit.get("inner_hits", {}).get("chunks", {}).get("hits", {}).get("hits", [])
        if inner:
            docs_by_id[doc_id]["matched_chunk"] = inner[0]["_source"]["text"]

    ranked_ids = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)[:top_k]

    return [
        {
            "id": doc_id,
            "rrf_score": round(fused_scores[doc_id], 5),
            "debug": debug_info[doc_id],
            **docs_by_id[doc_id],
        }
        for doc_id in ranked_ids
    ]


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or input("Search tickets: ")
    results = hybrid_search_tickets(query)

    for r in results:
        lex_str = r["debug"].get("lex", "-")
        dense_str = r["debug"].get("dense", "-")
        print(f"[{r['rrf_score']}] #{r['number']} - {r['subject']}  | lex: {lex_str} | dense: {dense_str}")
