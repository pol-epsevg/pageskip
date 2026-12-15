import sys

from src.config import get_config
from src.search.engine import TicketSearchEngine
from src.search.ui import SearchConsoleUI


def main() -> None:
    ui = SearchConsoleUI()
    cfg = get_config()

    try:
        with ui.console.status(
            "[bold cyan]Connecting to Elasticsearch & loading models...[/]"
        ):
            engine = TicketSearchEngine(cfg)
    except ConnectionError as exc:
        ui.console.print(f"[bold red]Error:[/] {exc}")
        sys.exit(1)

    try:
        while True:
            query = ui.prompt_query()
            if not query:
                continue
            if query.lower() in {"exit", "quit", "q"}:
                break

            with ui.console.status("[bold cyan]Starting search...[/]") as status:
                results = engine.search(query, on_status=status.update)

            ui.render_results(query, results)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        engine.close()
        sys.exit(0)


if __name__ == "__main__":
    main()
