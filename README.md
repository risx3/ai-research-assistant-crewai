# AI Research Assistant (CrewAI)

A multi-agent RAG pipeline that produces structured research notes, citations, and summaries — powered by local LLMs via Ollama, orchestrated with CrewAI.

## Architecture

```
User Query
    │
    ▼
┌──────────────────────────┐
│      CrewAI Crew         │
│   (Sequential Process)   │
│                          │
│  ┌──────────────────┐   │
│  │  QueryPlanner    │   │  Decomposes query into sub-queries + search keywords
│  └────────┬─────────┘   │
│           │              │
│  ┌────────▼─────────┐   │
│  │    Retriever     │   │  Searches ChromaDB (vector store) + DuckDuckGo web
│  └────────┬─────────┘   │
│           │              │
│  ┌────────▼─────────┐   │
│  │   Summarizer     │   │  Synthesizes retrieved chunks → structured notes
│  └────────┬─────────┘   │
│           │              │
│  ┌────────▼─────────┐   │
│  │     Critic       │   │  Evaluates completeness, gaps, confidence
│  └────────┬─────────┘   │
└───────────┼──────────────┘
            │
     Research Report
     ├── Executive Summary
     ├── Research Notes (with key points)
     ├── Citations (source + URL + relevance score)
     └── Critique (strengths, gaps, recommendations)
```

Each agent is powered by an Ollama LLM. Retrieved content comes from a persistent ChromaDB vector store (local documents) and DuckDuckGo web search. Results are saved as JSON files in `output/`.

## Interfaces

| Interface | Command | Best for |
|-----------|---------|----------|
| Web UI (Streamlit) | `uv run research-ui` | Interactive use, document upload, history browsing |
| CLI | `uv run research research "..."` | Scripting, quick queries |

## Requirements

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) package manager
- [Ollama](https://ollama.com) running locally

## Setup

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Install Ollama & pull models

```bash
# Install Ollama: https://ollama.com/download

# Start the server
ollama serve

# Pull the LLM (default: llama3.2)
ollama pull llama3.2

# Pull the embedding model
ollama pull nomic-embed-text
```

### 3. Install dependencies

```bash
uv sync
```

### 4. (Optional) Configure via .env

```bash
cp .env.example .env
# Edit .env to change models, enable/disable web search, etc.
```

## Usage

### Web UI

```bash
uv run research-ui
# Opens http://localhost:8501
```

The sidebar lets you switch Ollama models, toggle web search, upload documents to index, and browse past reports.

### CLI

```bash
# Run a research query
uv run research research "What are the key differences between RAG and fine-tuning for LLMs?"

# Skip saving the JSON output file
uv run research research "..." --no-save

# Disable web search
uv run research research "..." --no-web

# Use a specific Ollama model
uv run research research "..." --model llama3.1:8b

# Index local documents before researching
uv run research index --dir ./data/documents

# Show active configuration
uv run research config
```

### Index local documents

Drop PDF, TXT, or MD files into `data/documents/`, then:

```bash
uv run research index
```

The Retriever agent will search your indexed documents alongside web results on every subsequent query.

## Configuration

All settings can be overridden via environment variables or a `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `llama3.2` | LLM used for all agents |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model for vector search |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `WEB_SEARCH_ENABLED` | `true` | Enable DuckDuckGo web search |
| `MAX_RETRIEVAL_DOCS` | `5` | Max vector store results per query |
| `CHUNK_SIZE` | `512` | Words per document chunk |
| `CHUNK_OVERLAP` | `64` | Overlapping words between chunks |
| `WEB_SEARCH_MAX_RESULTS` | `5` | Max web results per search |

## Output

Each research run produces:

- **Web UI** — interactive report with tabs for Summary, Notes, Citations, Critique, and raw JSON download
- **Console output (CLI)** — Rich-formatted panels and a citations table
- **JSON file** — saved to `output/<query>_<timestamp>.json`

### Output schema

```json
{
  "query": "...",
  "query_plan": {
    "sub_queries": ["...", "..."],
    "search_keywords": ["...", "..."],
    "reasoning": "..."
  },
  "notes": [
    {
      "topic": "...",
      "content": "...",
      "key_points": ["...", "..."],
      "confidence": 0.82,
      "citations": [
        { "source": "...", "url": "...", "excerpt": "...", "relevance_score": 0.91 }
      ]
    }
  ],
  "summary": "...",
  "critique": {
    "strengths": ["..."],
    "weaknesses": ["..."],
    "missing_aspects": ["..."],
    "confidence_score": 0.75,
    "recommendation": "..."
  },
  "generated_at": "2026-04-28T23:15:00"
}
```

## Project Structure

```
ai-research-assistant-crewai/
├── app.py                              # Streamlit web UI
├── src/research_assistant/
│   ├── agents/
│   │   ├── query_planner.py           # Agent: decomposes query into sub-queries
│   │   ├── retriever.py               # Agent: fetches from ChromaDB + DuckDuckGo
│   │   ├── summarizer.py              # Agent: synthesizes notes per sub-query
│   │   └── critic.py                  # Agent: evaluates research quality
│   ├── tasks/
│   │   └── research_tasks.py          # Task definitions with prompts + context wiring
│   ├── crew/
│   │   └── research_crew.py           # CrewAI Crew + output parsing + JSON saving
│   ├── models/
│   │   └── research_output.py         # Pydantic models for all output types
│   ├── tools/
│   │   ├── vector_store_tool.py       # CrewAI tool: ChromaDB search
│   │   ├── web_search_tool.py         # CrewAI tool: DuckDuckGo search
│   │   └── document_indexer.py        # Utility: index local files into ChromaDB
│   ├── utils/
│   │   └── vector_store.py            # ChromaDB wrapper with chunking
│   ├── config.py                      # Settings via pydantic-settings + .env
│   ├── main.py                        # CLI entry point (Typer)
│   └── ui_launcher.py                 # Launches Streamlit via uv script
├── data/
│   ├── chroma/                        # ChromaDB persistence
│   └── documents/                     # Drop PDFs / TXTs / MDs here to index
├── output/                            # JSON research outputs
├── pyproject.toml
└── .env.example
```

## LangGraph vs CrewAI

| Aspect | LangGraph version | CrewAI version |
|--------|-------------------|----------------|
| Orchestration | StateGraph with TypedDict state | Sequential Crew with task context |
| Execution | Deterministic node functions | LLM-driven autonomous agents |
| Persistence | SQLite checkpointer (resumable threads) | JSON file outputs |
| Retrieval | Explicit calls in node code | Agents decide when/how to use tools |

## Development

```bash
# Lint
uv run ruff check src/ app.py

# Auto-fix lint issues
uv run ruff check --fix src/ app.py
```
