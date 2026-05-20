import tempfile
from pathlib import Path

from rich.console import Console
from rich.progress import track

from research_assistant.config import settings
from research_assistant.utils.vector_store import vector_store

console = Console()

_SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def index_documents(directory: str | None = None) -> int:
    docs_dir = Path(directory or settings.documents_dir)
    if not docs_dir.exists():
        console.print(f"[yellow]Directory not found: {docs_dir}[/yellow]")
        return 0

    files = [f for f in docs_dir.rglob("*") if f.suffix.lower() in _SUPPORTED_EXTENSIONS]
    if not files:
        console.print(f"[yellow]No supported files (PDF, TXT, MD) found in {docs_dir}[/yellow]")
        return 0

    total = 0
    for f in track(files, description="Indexing documents..."):
        count = vector_store.index_file(f)
        console.print(f"  [green]✓[/green] {f.name} → {count} chunks")
        total += count

    console.print(f"\n[bold green]Indexed {total} chunks from {len(files)} file(s)[/bold green]")
    return total


def index_uploaded_file(content: bytes, filename: str) -> int:
    suffix = Path(filename).suffix.lower()
    if suffix not in _SUPPORTED_EXTENSIONS:
        return 0

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        return vector_store.index_file(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
