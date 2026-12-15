from typing import Callable

from src.config import AppConfig
from src.es.client import TicketElasticsearchClient
from src.models.embedder import TextEmbedder
from src.models.reranker import TicketReranker
from src.models.summarizer import TicketSummarizer

SOURCE_FIELDS = ["number", "subject", "solicitant", "creation_date", "url", "text"]


class TicketSearchEngine:
    def __init__(self, config: AppConfig):
        self.cfg = config
        self.es = TicketElasticsearchClient(config.elasticsearch)
        if not self.es.ping():
            self.es.close()
            raise ConnectionError(
                f"Could not connect to Elasticsearch at {config.elasticsearch.url}"
            )

        self.embedder = TextEmbedder(
            config.embedding_model,
            config.prompts.query_instruction,
        )
        self.reranker = TicketReranker(config.reranker_model)
        self.summarizer = TicketSummarizer(config.summary_model, config.prompts)

    def close(self) -> None:
        self.es.close()

    def _build_lexical_query(self, query: str) -> dict:
        return {
            "size": self.cfg.search.candidate_pool,
            "_source": SOURCE_FIELDS,
            "query": {
                "bool": {
                    "should": [
                        {
                            "term": {
                                "number": {
                                    "value": query.strip().lstrip("#"),
                                    "boost": 5.0,
                                }
                            }
                        },
                        {
                            "multi_match": {
                                "query": query,
                                "fields": [
                                    "solicitant^1.5",
                                    "subject^1.2",
                                    "text",
                                    "subject.ca",
                                    "subject.es",
                                    "text.ca",
                                    "text.es",
                                ],
                                "type": "cross_fields",
                                "operator": "or",
                            }
                        },
                    ]
                }
            },
            "highlight": {
                "fields": {
                    "text": {"fragment_size": 140, "number_of_fragments": 1},
                    "text.ca": {"fragment_size": 140, "number_of_fragments": 1},
                    "text.es": {"fragment_size": 140, "number_of_fragments": 1},
                }
            },
        }

    def _build_dense_query(
        self, query_vector: list[float], min_dense_score: float | None = None
    ) -> dict:
        pool = self.cfg.search.candidate_pool
        knn_clause: dict = {
            "field": "chunks.embedding",
            "query_vector": query_vector,
            "k": pool,
            "num_candidates": pool * 4,
            "inner_hits": {
                "size": 1,
                "_source": ["chunks.text", "chunks.chunk_index"],
            },
        }
        if min_dense_score is not None:
            knn_clause["similarity"] = min_dense_score

        return {
            "size": pool,
            "_source": SOURCE_FIELDS,
            "knn": knn_clause,
        }

    def _format_passage(self, doc: dict) -> str:
        if "matched_chunk" in doc:
            return doc["matched_chunk"]

        subject = (doc.get("subject") or "").strip()
        solicitant = (doc.get("solicitant") or "").strip()
        body = (doc.get("text") or "").strip()[: self.cfg.search.max_rerank_body_chars]

        header = "\n".join(
            part
            for part in (
                f"Assumpte: {subject}" if subject else "",
                f"Sol·licitant: {solicitant}" if solicitant else "",
            )
            if part
        )
        return f"{header}\n{body}" if header else body

    def search(
        self,
        query: str,
        on_status: Callable[[str], None] | None = None,
        min_dense_score: float | None = None,
    ) -> list[dict]:
        search_cfg = self.cfg.search
        index_name = self.cfg.elasticsearch.index_name

        if on_status:
            on_status("[bold cyan]Embedding query & searching Elasticsearch...[/]")

        query_vector = self.embedder.embed_query(query)
        response = self.es.msearch(
            searches=[
                {"index": index_name},
                self._build_lexical_query(query),
                {"index": index_name},
                self._build_dense_query(query_vector, min_dense_score),
            ]
        )

        lexical_hits = response["responses"][0]["hits"]["hits"]
        dense_hits = response["responses"][1]["hits"]["hits"]

        fused_scores: dict[str, float] = {}
        docs_by_id: dict[str, dict] = {}
        debug_info: dict[str, dict] = {}

        for rank, hit in enumerate(lexical_hits, start=1):
            doc_id = hit["_id"]
            docs_by_id[doc_id] = hit["_source"]
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (
                search_cfg.lexical_weight / (search_cfg.rrf_k + rank)
            )
            debug_info.setdefault(doc_id, {})["lex_rank"] = f"#{rank}"
            debug_info[doc_id]["lex_score"] = f"{hit['_score']:.2f}"

            highlights = hit.get("highlight", {})
            for field in ("text", "text.ca", "text.es"):
                if field in highlights:
                    docs_by_id[doc_id]["snippet"] = highlights[field][0].replace(
                        "\n", " "
                    )
                    break

        for rank, hit in enumerate(dense_hits, start=1):
            doc_id = hit["_id"]
            docs_by_id.setdefault(doc_id, hit["_source"])
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (
                search_cfg.dense_weight / (search_cfg.rrf_k + rank)
            )
            debug_info.setdefault(doc_id, {})["dense_rank"] = f"#{rank}"
            debug_info[doc_id]["dense_score"] = f"{hit['_score']:.3f}"

            inner = (
                hit.get("inner_hits", {})
                .get("chunks", {})
                .get("hits", {})
                .get("hits", [])
            )
            if inner:
                chunk_text = inner[0]["_source"]["text"]
                docs_by_id[doc_id]["matched_chunk"] = chunk_text
                docs_by_id[doc_id].setdefault(
                    "snippet", chunk_text.replace("\n", " ")[:160]
                )

        shortlist_ids = sorted(
            fused_scores.keys(), key=lambda doc_id: fused_scores[doc_id], reverse=True
        )[: search_cfg.rerank_candidates]

        if not shortlist_ids:
            return []

        if on_status:
            on_status(f"[bold cyan]Reranking top {len(shortlist_ids)} candidates...[/]")

        pairs = []
        for rrf_rank, doc_id in enumerate(shortlist_ids, start=1):
            debug_info[doc_id]["rrf"] = f"#{rrf_rank} ({fused_scores[doc_id]:.4f})"
            pairs.append((query, self._format_passage(docs_by_id[doc_id])))

        rerank_scores = self.reranker.score_pairs(pairs)
        reranked = sorted(
            zip(shortlist_ids, rerank_scores),
            key=lambda item: item[1],
            reverse=True,
        )[: search_cfg.top_k]

        results = []
        total = len(reranked)
        for idx, (doc_id, score) in enumerate(reranked, start=1):
            if on_status:
                on_status(
                    f"[bold cyan]Summarizing top {total} tickets ({idx}/{total})...[/]"
                )

            doc = docs_by_id[doc_id].copy()
            content = doc.get("matched_chunk") or doc.get("text") or ""
            summary = self.summarizer.summarize(
                subject=doc.get("subject") or "",
                content=content,
            )
            doc.pop("text", None)

            results.append(
                {
                    "id": doc_id,
                    "rerank_score": round(score, 4),
                    "rrf_score": round(fused_scores[doc_id], 5),
                    "debug": debug_info[doc_id],
                    "ai_summary": summary,
                    **doc,
                }
            )

        return results
