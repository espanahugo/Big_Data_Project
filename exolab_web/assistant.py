"""Session-scoped chat with the project's Gemma and LangChain research agent."""

import json
import logging
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import requests
import streamlit as st

from exolab_web.transit_data import ANALYSIS_LOCK, MAST_DOWNLOAD_LOCK
from exolab_web.ui import page_intro
from ollama_settings import DEFAULT_OLLAMA_HOST, EMBEDDING_MODEL, GEMMA_MODEL, ollama_headers

PROJECT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
HISTORY_KEY = "exolab_research_turns"

TOOL_LABELS = {
    "inspect_nasa_catalog": "Inspect NASA catalog",
    "get_planet_by_name": "Look up planet",
    "calculate_planet_density": "Calculate mean density",
    "rank_planets_by_density": "Compare mean densities",
    "search_nasa_documentation": "Search scientific documentation",
    "download_nasa_light_curve": "Retrieve NASA photometry",
    "analyze_transits_bls": "Fit a BLS transit candidate",
    "validate_transit_predictions": "Test held-out observations",
}
QUESTIONS = (
    ("Look up Kepler-10 b", "What radius and orbital period does the NASA catalog give for Kepler-10 b?"),
    ("Explain transit photometry", "How does transit photometry work, and what are its main limitations?"),
    ("Calculate a planet’s density", "Use catalog measurements to estimate the density of 55 Cnc e. Explain the mass provenance."),
)
NASA_TOOL_FAILURES = {
    "download_nasa_light_curve": "NASA photometry could not be retrieved. Check the target, mission, observing segment, and MAST availability.",
    "analyze_transits_bls": "The BLS fit failed. Check that the selected observation is cached and the period range is valid.",
    "validate_transit_predictions": "Held-out validation failed. Check that the observation is cached and the training subset spans the search period.",
}
NASA_PATH_FIELDS = {
    "diagnostic_plot", "input_parquet", "metadata_file", "parquet_file", "plot_file", "results_json", "source_parquet",
}
SOURCE_URL = re.compile(r"https?://[^\s<>\"'()\[\]\\]+", re.IGNORECASE)
MARKDOWN_LINK = re.compile(r"!?\[([^\]\n]*)\]\((https?://[^\s)]+)\)", re.IGNORECASE)


@st.cache_data(ttl=15, show_spinner=False)
def _health(base_url: str) -> tuple[str, ...]:
    try:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return ("Set `OLLAMA_HOST` to a reachable HTTP or HTTPS Ollama address.",)
        response = requests.get(
            f"{base_url.rstrip('/')}/api/tags", headers=ollama_headers(), timeout=(1.5, 2), allow_redirects=False
        )
        response.raise_for_status()
        models = {
            str(entry.get("model") or entry.get("name")).casefold()
            for entry in response.json()["models"]
        }
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        return ("Ollama is unreachable. Start Ollama or configure `OLLAMA_HOST` for the server running it.",)

    issues = []
    if GEMMA_MODEL.casefold() not in models:
        issues.append(f"Install the Gemma model with `ollama pull {GEMMA_MODEL}` on the Ollama server.")
    if not {EMBEDDING_MODEL, f"{EMBEDDING_MODEL}:latest"} & models:
        issues.append(f"Install the embedding model with `ollama pull {EMBEDDING_MODEL}` on the Ollama server.")
    return tuple(issues)


def _protect_nasa_tool_output(request, handler):
    """Keep the scientific results and remove server paths before Gemma sees them."""
    name = request.tool_call["name"]
    failure = NASA_TOOL_FAILURES.get(name)
    if not failure:
        return handler(request)
    lock = MAST_DOWNLOAD_LOCK if name == "download_nasa_light_curve" else ANALYSIS_LOCK
    with lock:
        result = handler(request)
    if getattr(result, "type", None) != "tool":
        return result
    try:
        data = json.loads(result.content)
        public_content = json.dumps({key: value for key, value in data.items() if key not in NASA_PATH_FIELDS})
    except (json.JSONDecodeError, AttributeError, TypeError):
        public_content = failure
    return result.model_copy(update={"content": public_content})


class EmptyDocumentIndex(Exception):
    pass


@st.cache_resource(show_spinner=False)
def _load_agent():
    from langchain.agents.middleware import wrap_tool_call

    from database import get_catalog_summary
    from exolab_agent import create_research_agent, vector_db

    if not vector_db.get(limit=1, include=[])["ids"]:
        raise EmptyDocumentIndex
    get_catalog_summary()
    return create_research_agent(web=True, middleware=[wrap_tool_call(_protect_nasa_tool_output)])


def _agent_status():
    if os.getenv("EXOLAB_ENABLE_ASSISTANT", "1").strip().casefold() in {"0", "false", "no", "off"}:
        return None, ("The research assistant is disabled on this server.",)

    issues = []
    if not all((PROJECT / "data" / file).is_file() for file in ("nasa_planets.csv", "exolab.duckdb")):
        issues.append("Prepare the NASA catalog and DuckDB database with `python setup_exolab.py --skip-rag`.")
    if not (PROJECT / "chroma_db" / "chroma.sqlite3").is_file():
        issues.append("Build the scientific-document index with `python build_rag.py` after starting Ollama.")
    issues.extend(_health(os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST))
    if issues:
        return None, issues

    try:
        return _load_agent(), ()
    except EmptyDocumentIndex:
        return None, ("The scientific-document index is empty. Run `python build_rag.py`.",)
    except Exception:
        LOGGER.exception("Research assistant initialization failed")
        return None, ("The research agent could not initialize. Check the DuckDB version, the Chroma index, and the server logs.",)


def _trace(messages) -> tuple[list[str], list[str]]:
    tools = []
    urls = []
    for message in messages:
        if message.type != "tool":
            continue
        tools.append(message.name)
        if message.name == "search_nasa_documentation" and isinstance(message.artifact, list):
            urls.extend(
                url for url in message.artifact
                if isinstance(url, str) and SOURCE_URL.fullmatch(url)
            )
    return tools, list(dict.fromkeys(urls))


def _reply_text(message) -> str:
    if isinstance(message.content, str):
        return message.content.strip()
    return "\n".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in message.content
        if isinstance(block, str) or block.get("type") == "text"
    ).strip()


def _remove_unverified_links(text: str, retrieved: list[str]) -> str:
    known = set(retrieved)

    def retain_link(match):
        if match[2] in known and not match[0].startswith("!"):
            return match[0]
        return match[1]

    text = MARKDOWN_LINK.sub(retain_link, text)

    def retain_url(match):
        url = match[0].rstrip(".,;:!?")
        return match[0] if url in known else "[unverified URL]"

    return SOURCE_URL.sub(retain_url, text)


def _context(turns: list[dict], question: str) -> list[dict]:
    history = []
    # Keep the entire display in session state while bounding Gemma's 4096-token context.
    for turn in [turn for turn in turns if turn["answer"]][-3:]:
        history.append({"role": "user", "content": turn["question"][:400]})
        history.append({"role": "assistant", "content": turn["answer"][:650]})
    return history + [{"role": "user", "content": question}]


def _run_turn(agent, turns: list[dict], question: str) -> dict:
    messages = []
    answer = ""
    try:
        for state in agent.stream(
            {"messages": _context(turns, question)},
            config={"recursion_limit": 16},
            stream_mode="values",
        ):
            messages = state["messages"]
        if messages and messages[-1].type == "ai" and not messages[-1].tool_calls:
            answer = _reply_text(messages[-1])
    except Exception:
        LOGGER.exception("Research assistant turn failed")
    tools, sources = _trace(messages)
    return {
        "question": question,
        "answer": _remove_unverified_links(answer, sources),
        "tools": tools,
        "sources": sources,
    }


def _render_reply(turn: dict):
    if turn["answer"]:
        st.markdown(turn["answer"])
    else:
        st.error("Gemma did not complete this reply. Check Ollama and its models, then try the question again.")
    if turn["tools"]:
        names = [TOOL_LABELS.get(name, name) for name in turn["tools"] if name]
        st.caption("Tools executed · " + " → ".join(names))
    elif turn["answer"]:
        st.caption("No scientific tools were executed for this reply.")
    if turn["sources"]:
        with st.expander("Retrieved sources"):
            st.markdown("\n".join(f"- <{url}>" for url in turn["sources"]))
            st.caption("These URLs came from the retrieved passages. Check whether each passage supports the corresponding claim.")


def render():
    page_intro(
        "AI RESEARCH ASSISTANT",
        "Ask ExoLab AI",
        "Query the NASA catalog, explore the scientific literature, or ask Gemma to interpret transit measurements.",
    )
    turns = st.session_state.setdefault(HISTORY_KEY, [])
    agent, issues = _agent_status()
    if issues:
        st.warning("Research assistant unavailable\n\n" + "\n".join(f"- {issue}" for issue in issues))
    else:
        st.caption(f"Gemma 4 ready via Ollama · `{GEMMA_MODEL}`")

    with st.expander("Scientific limitations"):
        st.markdown(
            "Gemma can misread catalog units or overstate results. Verify units and measurements against the "
            "catalog and original sources. Periodic dimming can come from several physical or instrumental effects. "
            "Use the Transit Laboratory to analyze uploaded observations."
        )
    if turns and st.button("Clear conversation", key="assistant-clear"):
        st.session_state[HISTORY_KEY] = []
        st.rerun()
    for turn in turns:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            _render_reply(turn)

    suggested = None
    if not turns:
        for column, (label, question) in zip(st.columns(len(QUESTIONS)), QUESTIONS):
            if column.button(label, help=question, disabled=bool(issues), key=f"assistant-question-{label}"):
                suggested = question

    typed = st.chat_input("Ask about an exoplanet or a scientific method", max_chars=800, disabled=bool(issues))
    question = (typed or suggested or "").strip()
    if question and agent is not None:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Gemma is working on your question…", show_time=True):
            turns.append(_run_turn(agent, turns, question))
        st.rerun()
