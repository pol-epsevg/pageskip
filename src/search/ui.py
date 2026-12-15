import re

from rich.console import Console, Group
from rich.padding import Padding
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text


class SearchConsoleUI:
    def __init__(self):
        self.console = Console()

    def prompt_query(self) -> str:
        self.console.print()
        return Prompt.ask("[bold bright_blue]Cerca  [/]", console=self.console).strip()

    @staticmethod
    def _style_rerank_score(score: float) -> Text:
        formatted = f"{score:.3f}"
        if score >= 0.75:
            return Text(formatted, style="bold green")
        if score >= 0.40:
            return Text(formatted, style="yellow")
        return Text(formatted, style="red")

    @staticmethod
    def _highlight_query_terms(text: str, query: str) -> Text:
        styled = Text(text, style="white")
        tokens = [re.escape(t) for t in query.split() if len(t) > 2]
        if not tokens:
            return styled

        pattern = re.compile(r"\b(" + "|".join(tokens) + r")\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            styled.stylize("bold bright_white", match.start(), match.end())
        return styled

    @staticmethod
    def _format_metric(debug: dict, rank_key: str, score_key: str) -> str:
        rank = debug.get(rank_key)
        score = debug.get(score_key)
        if rank and score:
            return f"{rank} ({score})"
        return rank or score or "—"

    def render_results(self, query: str, results: list[dict]) -> None:
        if not results:
            self.console.print(
                f"[yellow]No tickets found matching:[/] [italic]{query}[/]\n"
            )
            return

        self.console.print()
        self.console.print(
            f"[dim]Showing top {len(results)} results for[/] [bold cyan]{query}[/]"
        )
        self.console.print(Rule(style="dim"))

        for r in results:
            ticket_num = f"#{r.get('number', 'N/A')}"
            subject = (r.get("subject") or "(No subject)").strip()
            solicitant = (r.get("solicitant") or "—").strip()
            url = r.get("url")
            summary = r.get("ai_summary") or r.get("snippet") or ""

            title_line = Text()
            title_line.append(ticket_num, style="bold yellow")
            title_line.append(" | ", style="dim")
            subject_style = (
                f"bold bright_blue underline link {url}" if url else "bold bright_blue"
            )
            title_line.append(subject, style=subject_style)

            indent = " " * (len(ticket_num) + 3)
            author_line = Text(indent)
            author_line.append(solicitant, style="green")

            summary_text = self._highlight_query_terms(summary, query)
            summary_block = Padding(summary_text, (0, 2, 0, 3))

            lex_val = self._format_metric(r["debug"], "lex_rank", "lex_score")
            dense_val = self._format_metric(r["debug"], "dense_rank", "dense_score")
            rerank_text = self._style_rerank_score(r["rerank_score"])

            metrics = Table.grid(padding=(0, 2))
            metrics.add_column(justify="left")
            metrics.add_column(justify="left")
            metrics.add_column(justify="left")
            metrics.add_row(
                Text("lexic", style="dim"),
                Text("dense", style="dim"),
                Text("rerank", style="dim"),
            )
            metrics.add_row(
                Text(lex_val, style="magenta"),
                Text(dense_val, style="blue"),
                rerank_text,
            )

            result_card = Group(
                title_line,
                author_line,
                summary_block,
                Padding(metrics, (1, 0, 0, 0)),
            )

            self.console.print(Padding(result_card, (1, 0, 1, 0)))
            self.console.print(Rule(style="dim grey23"))
