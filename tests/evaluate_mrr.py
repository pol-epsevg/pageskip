import argparse
import json
import random
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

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


def evaluate_dataset(
    evaluator: RetrievalEvaluator,
    dataset: list[dict],
    top_k: int,
    console: Console,
) -> None:
    reciprocal_ranks: list[float] = []
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    hits_at_k = 0

    table = Table(title=f"MRR Evaluation (cutoff @{top_k})")
    table.add_column("Target ID", style="bold yellow")
    table.add_column("Query", style="cyan", max_width=40)
    table.add_column("Final Rank", justify="right")
    table.add_column("RR", justify="right")
    table.add_column("Lex / Dense", justify="center", style="dim")
    table.add_column("Rerank Score", justify="right")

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
            target_id = normalize_id(item["id"])
            query = item["query"]

            results = evaluator.retrieve(query, top_k=top_k)

            found_rank: int | None = None
            matched_res: dict | None = None
            for res in results:
                if (
                    normalize_id(res["number"]) == target_id
                    or normalize_id(res["es_id"]) == target_id
                ):
                    found_rank = res["rank"]
                    matched_res = res
                    break

            if found_rank is not None and matched_res is not None:
                rr = 1.0 / found_rank
                reciprocal_ranks.append(rr)
                if found_rank == 1:
                    hits_at_1 += 1
                if found_rank <= 3:
                    hits_at_3 += 1
                if found_rank <= 5:
                    hits_at_5 += 1
                hits_at_k += 1

                rank_style = "bold green" if found_rank == 1 else "yellow"
                lex_str = (
                    f"#{matched_res['lex_rank']}" if matched_res["lex_rank"] else "—"
                )
                dense_str = (
                    f"#{matched_res['dense_rank']}"
                    if matched_res["dense_rank"]
                    else "—"
                )
                table.add_row(
                    target_id,
                    query,
                    f"[{rank_style}]#{found_rank}[/]",
                    f"{rr:.4f}",
                    f"{lex_str} / {dense_str}",
                    f"{matched_res['rerank_score']:.3f}",
                )
            else:
                reciprocal_ranks.append(0.0)
                table.add_row(
                    target_id,
                    query,
                    "[bold red]MISS[/]",
                    "0.0000",
                    "—",
                    "—",
                )

    console.print(table)

    total = len(dataset)
    mrr = sum(reciprocal_ranks) / total if total else 0.0

    console.print()
    console.print(f"[bold]Total Queries:[/] {total}")
    console.print(f"[bold green]MRR@{top_k}:[/]      {mrr:.4f}")
    console.print(
        f"[bold]Recall@1:[/]      {hits_at_1}/{total} ({hits_at_1 / total:.1%})"
    )
    console.print(
        f"[bold]Recall@3:[/]      {hits_at_3}/{total} ({hits_at_3 / total:.1%})"
    )
    console.print(
        f"[bold]Recall@5:[/]      {hits_at_5}/{total} ({hits_at_5 / total:.1%})"
    )
    console.print(
        f"[bold]Recall@{top_k}:[/]     {hits_at_k}/{total} ({hits_at_k / total:.1%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MRR of the ticket retrieval & reranking pipeline."
    )
    parser.add_argument(
        "eval_file",
        type=Path,
        help="Path to the JSON file containing [{'id': '...', 'query': '...'}, ...]",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Cutoff rank K for MRR@K (defaults to config.search.top_k).",
    )
    parser.add_argument(
        "--full-rerank",
        action="store_true",
        help="Evaluate across the entire rerank_candidates pool instead of truncating to top_k.",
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
    if args.full_rerank:
        top_k = cfg.search.rerank_candidates
    elif args.top_k is not None:
        top_k = args.top_k
    else:
        top_k = cfg.search.top_k

    try:
        with console.status(
            "[bold cyan]Connecting to Elasticsearch & loading embedding/reranker models...[/]"
        ):
            evaluator = RetrievalEvaluator(cfg)
    except ConnectionError as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        sys.exit(1)

    try:
        evaluate_dataset(evaluator, dataset, top_k=top_k, console=console)
    finally:
        evaluator.close()


if __name__ == "__main__":
    main()
