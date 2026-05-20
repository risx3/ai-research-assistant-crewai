from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from research_assistant.config import ensure_dirs, settings

app = typer.Typer(
    name="research",
    add_completion=False,
    help="AI Research Assistant — multi-agent RAG pipeline powered by CrewAI + Ollama",
)
console = Console()


@app.command()
def research(
    query: str = typer.Argument(..., help="Research query to investigate"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Ollama model to use"),
    no_save: bool = typer.Option(False, "--no-save", help="Skip saving JSON output file"),
    no_web: bool = typer.Option(False, "--no-web", help="Disable DuckDuckGo web search"),
) -> None:
    """Run a research query through the 4-agent pipeline."""
    from research_assistant.crew.research_crew import ResearchCrew

    console.print(Panel(f"[bold blue]Research Query:[/bold blue] {query}", expand=False))

    crew = ResearchCrew(model=model, web_search_enabled=not no_web)

    with console.status("[bold green]Running research agents...[/bold green]", spinner="dots"):
        output = crew.run(query)

    console.print()
    console.print(Panel(output.summary, title="[bold]Executive Summary[/bold]", expand=False))

    for note in output.notes:
        body = "\n".join(f"  • {p}" for p in note.key_points)
        body += f"\n\n[dim]Confidence: {note.confidence:.0%}[/dim]"
        console.print(Panel(body, title=f"[bold cyan]{note.topic}[/bold cyan]", expand=False))

    all_citations = [c for note in output.notes for c in note.citations]
    if all_citations:
        table = Table(title="Citations", show_header=True, header_style="bold")
        table.add_column("Source", style="cyan", no_wrap=True)
        table.add_column("URL", style="blue")
        table.add_column("Relevance", justify="right")
        for c in all_citations:
            table.add_row(c.source, c.url or "N/A", f"{c.relevance_score:.2f}")
        console.print(table)

    crit = output.critique
    crit_body = (
        "[bold green]Strengths:[/bold green]\n"
        + "\n".join(f"  • {s}" for s in crit.strengths)
        + "\n\n[bold red]Weaknesses:[/bold red]\n"
        + "\n".join(f"  • {w}" for w in crit.weaknesses)
        + "\n\n[bold yellow]Missing aspects:[/bold yellow]\n"
        + "\n".join(f"  • {m}" for m in crit.missing_aspects)
        + f"\n\n[bold]Recommendation:[/bold] {crit.recommendation}"
        + f"\n\n[dim]Overall confidence: {crit.confidence_score:.0%}[/dim]"
    )
    console.print(Panel(crit_body, title="[bold]Research Critique[/bold]", expand=False))

    if not no_save:
        path = crew.save_output(output, query)
        console.print(f"\n[dim]Saved → {path}[/dim]")


@app.command()
def index(
    directory: Optional[str] = typer.Option(
        None, "--dir", "-d", help="Directory of documents to index"
    ),
) -> None:
    """Index local PDF, TXT, or MD documents into the vector store."""
    ensure_dirs()
    from research_assistant.tools.document_indexer import index_documents
    index_documents(directory)


@app.command()
def config() -> None:
    """Show the active configuration."""
    console.print(Panel(
        "\n".join([
            f"[cyan]Ollama Model:[/cyan]       {settings.ollama_model}",
            f"[cyan]Embedding Model:[/cyan]    {settings.embedding_model}",
            f"[cyan]Ollama URL:[/cyan]         {settings.ollama_base_url}",
            f"[cyan]Web Search:[/cyan]         {settings.web_search_enabled}",
            f"[cyan]Max Retrieval Docs:[/cyan] {settings.max_retrieval_docs}",
            f"[cyan]Chunk Size:[/cyan]         {settings.chunk_size} words",
            f"[cyan]Chunk Overlap:[/cyan]      {settings.chunk_overlap} words",
            f"[cyan]Web Results:[/cyan]        {settings.web_search_max_results}",
            f"[cyan]ChromaDB Dir:[/cyan]       {settings.chroma_persist_dir}",
            f"[cyan]Output Dir:[/cyan]         {settings.output_dir}",
            f"[cyan]Documents Dir:[/cyan]      {settings.documents_dir}",
        ]),
        title="[bold]Active Configuration[/bold]",
        expand=False,
    ))


if __name__ == "__main__":
    app()
