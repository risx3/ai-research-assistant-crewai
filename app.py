import io
import json
import re
import sys
import threading
from datetime import datetime
from pathlib import Path

import streamlit as st

from research_assistant.config import ensure_dirs, settings
from research_assistant.models.research_output import ResearchOutput
from research_assistant.utils.vector_store import vector_store

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
)

ensure_dirs()

# ── ANSI escape code stripper (CrewAI uses colored terminal output) ───────────
_ANSI = re.compile(r"\x1b\[[0-9;]*[mGKHFJA-Za-z]")

# ── Agent metadata (same order as the sequential crew) ───────────────────────
_AGENTS = [
    ("🗺️", "QueryPlanner", "decomposing your query into sub-queries and keywords"),
    ("🔍", "Retriever", "searching local documents and the web"),
    ("📝", "Summarizer", "synthesizing retrieved content into structured notes"),
    ("🔎", "Critic", "evaluating research quality and identifying gaps"),
]


_MAIN_THREAD = threading.main_thread()


class _StdoutTee:
    """Tees sys.stdout to the original stream AND a Streamlit placeholder.

    CrewAI's event bus runs some handlers in a background thread
    (CrewAISyncHandler_0). Calling Streamlit from that thread raises a
    ScriptRunContext exception which propagates back into the crew executor and
    causes a crew failure. Guard: only push to the Streamlit placeholder when
    we are on the main thread; background-thread writes still go to the real
    stdout so the terminal stays intact.
    """

    def __init__(self, orig, placeholder, max_lines: int = 120):
        self._orig = orig
        self._ph = placeholder
        self._lock = threading.Lock()
        self._lines: list[str] = []
        self._max = max_lines

    def write(self, text: str) -> int:
        self._orig.write(text)  # always forward — never suppress
        clean = _ANSI.sub("", text)
        if not clean.strip():
            return len(text)
        with self._lock:
            for raw_line in clean.splitlines():
                line = raw_line.rstrip()
                if line:
                    self._lines.append(line)
            if len(self._lines) > self._max:
                self._lines = self._lines[-self._max :]
            snapshot = self._lines[-60:]
        # Streamlit calls are only safe from the main thread
        if threading.current_thread() is _MAIN_THREAD:
            try:
                self._ph.code("\n".join(snapshot), language=None)
            except Exception:
                pass
        return len(text)

    def refresh(self) -> None:
        """Force-push the current buffer to the placeholder (call from main thread)."""
        with self._lock:
            snapshot = list(self._lines[-60:])
        try:
            self._ph.code("\n".join(snapshot), language=None)
        except Exception:
            pass

    def flush(self) -> None:
        self._orig.flush()

    def fileno(self) -> int:
        return self._orig.fileno()

    def isatty(self) -> bool:
        return False


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 Research Assistant")
    st.caption("CrewAI · Ollama · ChromaDB · DuckDuckGo")

    st.subheader("Model Settings")
    ollama_model = st.text_input("Ollama Model", value=settings.ollama_model)
    web_search = st.toggle("Enable Web Search", value=settings.web_search_enabled)

    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Index Documents", type="secondary"):
        from research_assistant.tools.document_indexer import index_uploaded_file

        total_chunks = 0
        with st.spinner("Indexing..."):
            for uf in uploaded_files:
                total_chunks += index_uploaded_file(uf.read(), uf.name)
        st.success(f"Indexed {total_chunks} chunks from {len(uploaded_files)} file(s)")

    doc_count = vector_store.count()
    st.caption(f"Vector store: **{doc_count}** chunks indexed")

    st.subheader("History")
    output_dir = Path(settings.output_dir)
    history_files = sorted(
        output_dir.glob("*.json"),
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )

    selected_history_path: Path | None = None
    if history_files:
        history_options = {f.stem: f for f in history_files[:20]}
        selected_key = st.selectbox(
            "Past reports",
            ["— New research —"] + list(history_options.keys()),
        )
        if selected_key != "— New research —":
            selected_history_path = history_options[selected_key]
    else:
        st.caption("No past reports yet.")

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("AI Research Assistant")
st.caption("Multi-agent RAG pipeline · 4 agents: Planner → Retriever → Synthesizer → Critic")

output: ResearchOutput | None = None

if selected_history_path is not None:
    raw = json.loads(selected_history_path.read_text(encoding="utf-8"))
    output = ResearchOutput(**raw)
    st.info(f"Viewing past report: **{output.query}**")

else:
    query_input = st.text_area(
        "Research Query",
        placeholder="What are the key differences between RAG and fine-tuning for LLMs?",
        height=100,
    )

    run_clicked = st.button(
        "Run Research",
        type="primary",
        disabled=not (query_input or "").strip(),
    )

    if run_clicked and query_input.strip():
        from crewai.agents.parser import AgentAction, AgentFinish

        from research_assistant.crew.research_crew import ResearchCrew

        # ── shared mutable state ──────────────────────────────────────────
        done = [0]       # number of completed tasks (0–4)
        log_lines: list[str] = []

        with st.status("Running 4-agent research pipeline...", expanded=True) as run_status:

            # ── task progress tracker ─────────────────────────────────────
            tracker_ph = st.empty()

            st.markdown("---")
            st.caption("Agent Activity Log")
            log_ph = st.empty()

            def _render_tracker() -> None:
                rows = []
                for i, (icon, name, desc) in enumerate(_AGENTS):
                    if i < done[0]:
                        rows.append(f"✅ **{name}**")
                    elif i == done[0]:
                        rows.append(f"{icon} **{name}** — {desc}…")
                    else:
                        rows.append(f"⬜ {name}")
                tracker_ph.markdown("  \n".join(rows))

            _render_tracker()

            # ── stdout tee — install before defining callbacks ────────────
            orig_stdout = sys.stdout
            tee = _StdoutTee(orig_stdout, log_ph)
            sys.stdout = tee

            # ── callbacks (always wrapped in try/except so an exception here
            #    never propagates into CrewAI's executor and fails the crew) ──
            def _on_step(step_output) -> None:
                """Fires after each agent reasoning step (main thread)."""
                try:
                    agent_name = _AGENTS[min(done[0], 3)][1]
                    if isinstance(step_output, AgentAction):
                        tool_input = str(step_output.tool_input)[:100]
                        line = f"[{agent_name}] 🔧 {step_output.tool}({tool_input})"
                    elif isinstance(step_output, AgentFinish):
                        line = f"[{agent_name}] ✅ step complete"
                    else:
                        line = f"[{agent_name}] {str(step_output)[:120]}"
                    with tee._lock:
                        tee._lines.append(line)
                    tee.refresh()   # safe: step_callback runs on main thread
                except Exception:
                    pass

            def _on_task_done(task_output) -> None:
                """Fires after each task completes (main thread)."""
                try:
                    done[0] = min(done[0] + 1, 4)
                    _render_tracker()
                    tee.refresh()
                except Exception:
                    pass

            try:
                crew_inst = ResearchCrew(
                    model=ollama_model,
                    web_search_enabled=web_search,
                )
                result = crew_inst.run(
                    query_input.strip(),
                    step_callback=_on_step,
                    task_callback=_on_task_done,
                )
                done[0] = 4
                _render_tracker()
                run_status.update(label="✅ Research complete!", state="complete")
                st.session_state["last_output"] = result
                output = result

            except Exception as exc:
                run_status.update(label="❌ Research failed", state="error")
                st.error(f"**Error:** {exc}")
                import traceback
                with st.expander("Full traceback"):
                    st.code(traceback.format_exc(), language=None)

            finally:
                sys.stdout = orig_stdout  # always restore

    elif "last_output" in st.session_state:
        output = st.session_state["last_output"]

# ── Report tabs ───────────────────────────────────────────────────────────────
if output is not None:
    st.divider()

    tab_summary, tab_notes, tab_citations, tab_critique, tab_json = st.tabs([
        "📋 Summary",
        "📝 Research Notes",
        "🔗 Citations",
        "🔍 Critique",
        "{ } Raw JSON",
    ])

    with tab_summary:
        st.subheader(output.query)
        st.write(output.summary)

        with st.expander("Query Plan"):
            st.write(f"**Reasoning:** {output.query_plan.reasoning}")
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Sub-queries**")
                for q in output.query_plan.sub_queries:
                    st.write(f"- {q}")
            with c2:
                st.write("**Search keywords**")
                for k in output.query_plan.search_keywords:
                    st.write(f"- {k}")

    with tab_notes:
        if output.notes:
            for note in output.notes:
                with st.expander(
                    f"**{note.topic}** — confidence {note.confidence:.0%}", expanded=True
                ):
                    st.write(note.content)
                    st.write("**Key Points**")
                    for pt in note.key_points:
                        st.write(f"- {pt}")
        else:
            st.info("No research notes generated.")

    with tab_citations:
        all_citations = [c for note in output.notes for c in note.citations]
        if all_citations:
            import pandas as pd

            df = pd.DataFrame([c.model_dump() for c in all_citations])
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No citations available.")

    with tab_critique:
        crit = output.critique
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Strengths**")
            for s in crit.strengths:
                st.success(s, icon="✅")
            st.write("**Missing Aspects**")
            for m in crit.missing_aspects:
                st.warning(m, icon="⚠️")
        with c2:
            st.write("**Weaknesses**")
            for w in crit.weaknesses:
                st.error(w, icon="❌")
            st.metric("Overall Confidence", f"{crit.confidence_score:.0%}")
        st.info(f"**Recommendation:** {crit.recommendation}")

    with tab_json:
        json_str = output.model_dump_json(indent=2)
        st.download_button(
            label="⬇️ Download JSON",
            data=json_str,
            file_name=f"research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )
        st.code(json_str, language="json")
