import argparse
import json
import math
import random
import sys
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from src.config import AppConfig, get_config
from src.es.client import TicketElasticsearchClient
from src.models.embedder import TextEmbedder
from src.models.reranker import TicketReranker

SOURCE_FIELDS = ["number", "subject", "solicitant", "creation_date", "url", "text"]


class RetrievalEvaluator:
    """Runs lexical + dense + RRF + reranking identical to TicketSearchEngine, without the LLM summarizer."""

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

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_dense_score: float | None = None,
    ) -> list[dict]:
        search_cfg = self.cfg.search
        index_name = self.cfg.elasticsearch.index_name
        cutoff = top_k if top_k is not None else search_cfg.top_k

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
        stage_ranks: dict[str, dict[str, int | None]] = {}

        for rank, hit in enumerate(lexical_hits, start=1):
            doc_id = hit["_id"]
            docs_by_id[doc_id] = hit["_source"]
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (
                search_cfg.lexical_weight / (search_cfg.rrf_k + rank)
            )
            stage_ranks.setdefault(doc_id, {"lex": None, "dense": None})["lex"] = rank

        for rank, hit in enumerate(dense_hits, start=1):
            doc_id = hit["_id"]
            docs_by_id.setdefault(doc_id, hit["_source"])
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (
                search_cfg.dense_weight / (search_cfg.rrf_k + rank)
            )
            stage_ranks.setdefault(doc_id, {"lex": None, "dense": None})["dense"] = rank

            inner = (
                hit.get("inner_hits", {})
                .get("chunks", {})
                .get("hits", {})
                .get("hits", [])
            )
            if inner:
                docs_by_id[doc_id]["matched_chunk"] = inner[0]["_source"]["text"]

        shortlist_ids = sorted(
            fused_scores.keys(), key=lambda doc_id: fused_scores[doc_id], reverse=True
        )[: search_cfg.rerank_candidates]

        if not shortlist_ids:
            return []

        pairs = [
            (query, self._format_passage(docs_by_id[doc_id]))
            for doc_id in shortlist_ids
        ]
        rerank_scores = self.reranker.score_pairs(pairs)

        reranked = sorted(
            zip(shortlist_ids, rerank_scores),
            key=lambda item: item[1],
            reverse=True,
        )[:cutoff]

        results = []
        for rank, (doc_id, score) in enumerate(reranked, start=1):
            doc = docs_by_id[doc_id]
            results.append(
                {
                    "rank": rank,
                    "es_id": doc_id,
                    "number": str(doc.get("number") or "").strip(),
                    "subject": doc.get("subject") or "",
                    "rerank_score": score,
                    "lex_rank": stage_ranks[doc_id]["lex"],
                    "dense_rank": stage_ranks[doc_id]["dense"],
                }
            )
        return results


def normalize_id(ticket_id: str | int) -> str:
    return str(ticket_id).strip().lstrip("#")


def compute_ndcg_at_k(
    results: list[dict],
    relevant_ids: set[str],
    k: int,
) -> tuple[float, list[tuple[str, int]]]:
    """Compute binary nDCG@k and return (ndcg_score, [(matched_id, rank), ...])."""
    if not relevant_ids or k <= 0:
        return 0.0, []

    dcg = 0.0
    matched_hits: list[tuple[str, int]] = []
    seen_relevant: set[str] = set()

    for res in results[:k]:
        rank = res["rank"]
        num_id = normalize_id(res["number"])
        es_id = normalize_id(res["es_id"])

        matched_target: str | None = None
        if num_id in relevant_ids:
            matched_target = num_id
        elif es_id in relevant_ids:
            matched_target = es_id

        if matched_target is not None and matched_target not in seen_relevant:
            seen_relevant.add(matched_target)
            dcg += 1.0 / math.log2(rank + 1)
            matched_hits.append((matched_target, rank))

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))

    ndcg = dcg / idcg if idcg > 0 else 0.0
    return ndcg, matched_hits


def evaluate_dataset(
    evaluator: RetrievalEvaluator,
    dataset: list[dict],
    top_k: int,
    console: Console,
) -> None:
    ndcg_scores: list[float] = []
    recalls_at_k: list[float] = []
    precisions_at_k: list[float] = []
    queries_with_at_least_one_hit = 0

    table = Table(title=f"nDCG@{top_k} Evaluation")
    table.add_column("Query", style="cyan", max_width=42)
    table.add_column("Relevant", justify="right", style="dim")
    table.add_column(f"Hits@{top_k}", justify="right")
    table.add_column(f"nDCG@{top_k}", justify="right")
    table.add_column("Matched (ID@Rank)", style="yellow")

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )

    with progress:
        for item in progress.track(dataset, description="Evaluating queries..."):
            query = item["query"]
            raw_relevant = item.get("relevant tickets", [])
            relevant_ids = {normalize_id(tid) for tid in raw_relevant}

            results = evaluator.retrieve(query, top_k=top_k)
            ndcg, matched_hits = compute_ndcg_at_k(results, relevant_ids, k=top_k)

            ndcg_scores.append(ndcg)
            num_hits = len(matched_hits)
            num_rel = len(relevant_ids)

            if num_hits > 0:
                queries_with_at_least_one_hit += 1

            recalls_at_k.append(num_hits / num_rel if num_rel > 0 else 0.0)
            precisions_at_k.append(num_hits / top_k if top_k > 0 else 0.0)

            if ndcg >= 0.7:
                score_style = "bold green"
            elif ndcg > 0.0:
                score_style = "yellow"
            else:
                score_style = "bold red"

            matched_str = (
                ", ".join(f"{tid} (#{rank})" for tid, rank in matched_hits)
                if matched_hits
                else "[dim]—[/]"
            )

            table.add_row(
                query,
                str(num_rel),
                f"{num_hits}/{min(num_rel, top_k)}",
                f"[{score_style}]{ndcg:.4f}[/]",
                matched_str,
            )

    console.print(table)

    total = len(dataset)
    mean_ndcg = sum(ndcg_scores) / total if total else 0.0
    mean_recall = sum(recalls_at_k) / total if total else 0.0
    mean_precision = sum(precisions_at_k) / total if total else 0.0

    console.print()
    console.print(f"[bold]Total Queries:[/]      {total}")
    console.print(f"[bold green]Mean nDCG@{top_k}:[/]       {mean_ndcg:.4f}")
    console.print(f"[bold]Mean Recall@{top_k}:[/]     {mean_recall:.4f}")
    console.print(f"[bold]Mean Precision@{top_k}:[/]  {mean_precision:.4f}")
    console.print(
        f"[bold]Hit Rate@{top_k}:[/]        {queries_with_at_least_one_hit}/{total} "
        f"({queries_with_at_least_one_hit / total:.1%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate nDCG@K of the ticket retrieval & reranking pipeline."
    )
    parser.add_argument(
        "eval_file",
        type=Path,
        help="Path to the JSON file containing [{'query': '...', 'relevant tickets': [...]}, ...]",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Cutoff rank K for nDCG@K (defaults to 5).",
    )
    parser.add_argument(
        "--test-with",
        type=int,
        default=None,
        metavar="N",
        help="Randomly sample N queries from the evaluation file instead of running all of them.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for --test-with to get a reproducible subset.",
    )
    args = parser.parse_args()

    console = Console()

    if args.top_k <= 0:
        console.print("[bold red]--top-k must be a positive integer.[/]")
        sys.exit(1)

    if not args.eval_file.exists():
        console.print(f"[bold red]File not found:[/] {args.eval_file}")
        sys.exit(1)

    with args.eval_file.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    if not dataset:
        console.print("[yellow]Evaluation file is empty.[/]")
        sys.exit(0)

    if args.test_with is not None:
        if args.test_with <= 0:
            console.print("[bold red]--test-with must be a positive integer.[/]")
            sys.exit(1)
        if args.test_with < len(dataset):
            rng = random.Random(args.seed)
            dataset = rng.sample(dataset, args.test_with)
            console.print(
                f"[dim]Sampled {len(dataset)} random queries"
                f"{f' (seed={args.seed})' if args.seed is not None else ''}.[/]"
            )

    cfg = get_config()

    try:
        with console.status(
            "[bold cyan]Connecting to Elasticsearch & loading embedding/reranker models...[/]"
        ):
            evaluator = RetrievalEvaluator(cfg)
    except ConnectionError as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        sys.exit(1)

    try:
        evaluate_dataset(evaluator, dataset, top_k=args.top_k, console=console)
    finally:
        evaluator.close()


if __name__ == "__main__":
    main()
