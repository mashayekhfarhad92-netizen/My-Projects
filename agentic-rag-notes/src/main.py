from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt

from src.graph import app


console = Console()


def run_cli() -> None:
    chat_history = []

    console.print(
        Panel.fit(
            "[bold cyan]Agentic RAG Notes Assistant[/bold cyan]\n"
            "Type [bold red]'exit'[/bold red] or [bold red]'quit'[/bold red] to quit.",
            border_style="cyan",
        )
    )

    while True:
        question = Prompt.ask("[bold green]You[/bold green]").strip()

        if question.lower() in ["exit", "quit"]:
            console.print("[bold yellow]Goodbye![/bold yellow]")
            break

        if not question:
            continue

        state = {
            "question": question,
            "original_question": question,
            "answer": "",
            "documents": [],
            "attempts": 0,
            "rewritten_question": None,
            "route": None,
            "evaluation": None,
            "sources": [],
            "chat_history": chat_history,
        }

        with console.status("[bold cyan]Thinking...[/bold cyan]"):
            result = app.invoke(state)

        chat_history = result["chat_history"]

        console.print("\n[bold cyan]Assistant:[/bold cyan]")
        console.print(Panel(Markdown(result["answer"]), border_style="blue"))

        if result.get("sources"):
            console.print("[bold magenta]Sources:[/bold magenta]")
            for source in result["sources"]:
                console.print(f"- {source}")

        console.print(f"[dim]Route used: {result['route']}[/dim]\n")


if __name__ == "__main__":
    run_cli()