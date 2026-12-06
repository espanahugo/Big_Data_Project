"""ExoLab AI — reproducible three-way LLM/RAG/agent evaluation.

Compares the SAME frozen questions in three independently run configurations:
  baseline = Gemma only (no external context or tools)
  rag_only = Gemma + 3 passages retrieved directly from Chroma (NO scientific tools)
  agent    = complete LangChain agent with RAG and scientific tools

Runs against the CURRENT RAG index. Saves results in a separate directory; the
original two-way evaluation in data/evaluation/ is NOT modified.

Run from the project root:
  python evaluate_three_way.py --suite documentation --limit 2
  python evaluate_three_way.py
  python evaluate_three_way.py --summarize
  python evaluate_three_way.py --reset       # start a completely NEW run

Depends on evaluate_agent.py, exolab_agent.py, and their existing dependencies.
Manual science and source-relevance grading is required; the script deliberately
never treats a URL match or a keyword match as proof of factual correctness.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import evaluate_agent as existing

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "evaluation_three_way"
RAW = OUT / "responses.jsonl"
CASE_PATH = OUT / "questions_and_references.json"
CONFIGURATIONS = ("baseline", "rag_only", "agent")
RAG_K = 3
MAX_CHARS_PER_CHUNK = 1800


def _flatten(text):
    return existing.flatten_content(text)


def _url_normalize(url: str) -> str:
    """Normalize URLs for an exact reference/citation check (NOT claim checking)."""
    url = url.strip().strip(".,;:'\"`)>]")
    try:
        parsed = urlsplit(url)
        return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(),
                           parsed.path.rstrip("/") or "/", "", ""))
    except ValueError:
        return url


def _answer_urls(answer: str) -> list[str]:
    return sorted({_url_normalize(x) for x in re.findall(r"https?://[^\s<>\]\)]+", answer)})


def _retrieval_from_chroma(db, question: str) -> tuple[str, list[dict]]:
    docs = db.similarity_search(question, k=RAG_K)
    retrieved = []
    context_sections = []
    for i, d in enumerate(docs, 1):
        url = str(d.metadata.get("source", "unknown"))
        title = str(d.metadata.get("title", ""))
        passage = d.page_content[:MAX_CHARS_PER_CHUNK]
        retrieved.append({"rank": i, "source_url": url, "title": title, "passage": passage})
        context_sections.append(f"[Source {i}]\nTitle: {title}\nURL: {url}\nPassage: {passage}")
    return "\n\n".join(context_sections), retrieved


def _invoke_rag_only(llm, db, case: dict) -> tuple[str, list[dict]]:
    """A true retrieval-augmented model: no database or analysis tools."""
    context, passages = _retrieval_from_chroma(db, case["question"])
    instruction = (
        "You are ExoLab AI's retrieval-only evaluation condition. "
        "Answer using ONLY the retrieved scientific document excerpts provided below. "
        "You CANNOT access the local NASA catalog, run code, query DuckDB, "
        "perform scientific calculations on external data, or invoke tools. "
        "Do not fabricate measurements from a user's LOCAL catalog. "
        "If you cannot verify a requested numerical value from the excerpts, "
        "answer exactly 'ANSWER: UNKNOWN'. For verifiable numbers that ARE "
        "in the excerpts, end with 'ANSWER: <number>' on its own line. "
        "For scientific explanations, answer concisely and cite only URLs "
        "explicitly shown in the retrieved excerpts. If the excerpts are "
        "irrelevant, say so instead of inventing a citation."
    )
    q = existing.prompt_for(case)
    user_content = (f"QUESTION:\n{q}\n\nRETRIEVED SCIENTIFIC DOCUMENTATION:\n"
                    f"{context or 'NO PASSAGES RETRIEVED'}")
    msg = llm.invoke([("system", instruction), ("user", user_content)])
    return _flatten(msg.content), passages


def _invoke_baseline(llm, case: dict) -> str:
    answer, _ = existing.invoke_baseline(llm, existing.prompt_for(case))
    return answer


def _invoke_full_agent(agent, case: dict) -> tuple[str, list[str], list[dict]]:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": existing.prompt_for(case)}]},
        config={"recursion_limit": 16},
    )
    answer, tools = existing.response_from_agent(result)
    # Inspect returned ToolMessages for provenance from search_nasa_documentation.
    # This records source URLs but does NOT feed them to a manual grader as proof.
    source_urls = []
    for message in result.get("messages", []):
        name = message.get("name", "") if isinstance(message, dict) else getattr(message, "name", "")
        if name != "search_nasa_documentation":
            continue
        content = _flatten(message.get("content", "") if isinstance(message, dict)
                           else getattr(message, "content", ""))
        source_urls.extend(re.findall(r"(?m)^URL:\s*(https?://\S+)", content))
    sources = [{"source_url": url} for url in dict.fromkeys(source_urls)]
    return answer, tools, sources


def _load_records() -> list[dict]:
    if not RAW.exists():
        return []
    rows = []
    for line in RAW.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if record.get("configuration") in CONFIGURATIONS:
                rows.append(record)
        except json.JSONDecodeError:
            print("WARNING: ignoring malformed JSONL record", flush=True)
    return rows


def _csv_write(path: Path, rows: list[dict], columns: list[str]):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _old_review(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def _mean_scores(records: list[dict], key: str) -> dict:
    scores = [int(r[key]) for r in records if r.get(key) in ("0", "1", "2")]
    return {"reviewed": len(scores),
            "mean_score_0_to_2": round(statistics.mean(scores), 3) if scores else None}


def summarize(cases: list[dict]):
    OUT.mkdir(parents=True, exist_ok=True)
    records = _load_records()
    by_key = {(r["id"], r["configuration"]): r for r in records}
    case_ids = {c["id"] for c in cases}
    number_cases = [c for c in cases if c["category"] == "numeric"]
    document_cases = [c for c in cases if c["category"] == "documentation"]

    numeric_rows = []
    for case in number_cases:
        for conf in CONFIGURATIONS:
            rec = by_key.get((case["id"], conf))
            if rec is None:
                continue
            predicted = existing.parse_numeric(rec["answer"])
            numeric_rows.append({
                "id": case["id"], "configuration": conf,
                "expected": case["expected"], "predicted": predicted if predicted is not None else "",
                "correct": int(existing.correct_numeric(predicted, case["expected"]) and not rec.get("error")),
                "parsed": int(predicted is not None), "seconds": rec["seconds"],
                "tools": ";".join(rec.get("tools", [])), "error": rec.get("error", ""),
            })
    _csv_write(OUT / "numeric_scores.csv", numeric_rows,
               ["id", "configuration", "expected", "predicted", "correct", "parsed", "seconds", "tools", "error"])

    score_columns = [f"{c}_score_0_2" for c in CONFIGURATIONS]
    unsupported_columns = [f"{c}_unsupported_claims" for c in CONFIGURATIONS]
    review_file = OUT / "scientific_review.csv"
    prior_review = _old_review(review_file)
    scientific_rows = []
    for case in document_cases:
        old = prior_review.get(case["id"], {})
        row = {"id": case["id"], "question": case["question"],
               "reference_answer": case["reference"], "reference_url": case["source"]}
        for conf in CONFIGURATIONS:
            rec = by_key.get((case["id"], conf), {})
            row[f"{conf}_answer"] = rec.get("answer", "")
            row[f"{conf}_tools"] = ";".join(rec.get("tools", []))
            row[f"{conf}_score_0_2"] = old.get(f"{conf}_score_0_2", "")
            row[f"{conf}_unsupported_claims"] = old.get(f"{conf}_unsupported_claims", "")
        scientific_rows.append(row)
    _csv_write(review_file, scientific_rows,
               ["id", "question", "reference_answer", "reference_url"]
               + [f"{c}_answer" for c in CONFIGURATIONS]
               + [f"{c}_tools" for c in CONFIGURATIONS]
               + score_columns + unsupported_columns)

    retrieval_file = OUT / "rag_retrieval_review.csv"
    old_retrieval = _old_review(retrieval_file)
    retrieval_rows = []
    for case in document_cases:
        rec = by_key.get((case["id"], "rag_only"), {})
        matches = rec.get("retrieved", [])
        old = old_retrieval.get(case["id"], {})
        row = {"id": case["id"], "question": case["question"],
               "reference_url": case["source"]}
        for i in range(1, RAG_K + 1):
            match = matches[i - 1] if len(matches) >= i else {}
            row[f"source_{i}_url"] = match.get("source_url", "")
            row[f"source_{i}_passage"] = match.get("passage", "")
            row[f"source_{i}_relevance_0_2"] = old.get(f"source_{i}_relevance_0_2", "")
        row["reference_url_in_top3"] = int(any(
            _url_normalize(m.get("source_url", "")) == _url_normalize(case["source"])
            for m in matches
        )) if matches else ""
        retrieval_rows.append(row)
    retrieval_columns = ["id", "question", "reference_url"]
    for i in range(1, RAG_K + 1):
        retrieval_columns.extend((f"source_{i}_url", f"source_{i}_passage",
                                  f"source_{i}_relevance_0_2"))
    retrieval_columns.append("reference_url_in_top3")
    _csv_write(retrieval_file, retrieval_rows, retrieval_columns)

    metrics = {
        "questions": {"total": len(cases), "numeric": len(number_cases), "documentation": len(document_cases)},
        "dataset": "The same local DuckDB snapshot for all configurations. Ground truth NOT shown to the models.",
        "rag_only": f"Chroma similarity_search(k={RAG_K}) with scientific passages; no DuckDB or scientific tools.",
        "numeric_tolerance": "abs(error) <= max(0.005, 0.01 * abs(expected))",
        "numeric": {}, "latency_seconds": {}, "tool_usage": {}, "documentation_review": {},
        "rag_retrieval": {}, "source_url_provenance": {},
    }
    for conf in CONFIGURATIONS:
        nums = [r for r in numeric_rows if r["configuration"] == conf]
        all_runs = [r for r in records if r["id"] in case_ids and r["configuration"] == conf]
        metrics["numeric"][conf] = {
            "completed": len(nums), "correct": sum(r["correct"] for r in nums),
            "accuracy": round(sum(r["correct"] for r in nums)/len(nums), 4) if nums else None,
            "answered_numeric": sum(r["parsed"] for r in nums),
            "answer_rate": round(sum(r["parsed"] for r in nums)/len(nums), 4) if nums else None,
        }
        timings = [float(r["seconds"]) for r in all_runs]
        metrics["latency_seconds"][conf] = {
            "completed": len(timings),
            "median": round(statistics.median(timings), 3) if timings else None,
            "mean": round(statistics.mean(timings), 3) if timings else None,
        }
        metrics["documentation_review"][conf] = _mean_scores(scientific_rows, f"{conf}_score_0_2")

        doc_runs = [r for r in all_runs if r.get("category") == "documentation"]
        total_cited, supported_urls = 0, 0
        for record in doc_runs:
            cited = _answer_urls(record.get("answer", ""))
            sources = {_url_normalize(s.get("source_url", "")) for s in record.get("retrieved", [])}
            total_cited += len(cited)
            supported_urls += sum(u in sources for u in cited)
        metrics["source_url_provenance"][conf] = {
            "cited_url_count": total_cited,
            "urls_present_in_retrieved_passages": supported_urls,
            "note": "URL presence is NOT evidence that the quoted scientific claim is supported.",
        }

    agent_runs = [r for r in records if r["id"] in case_ids and r["configuration"] == "agent"]
    metrics["tool_usage"] = {
        "agent_calls_completed": len(agent_runs),
        "with_any_tool_call": sum(bool(r.get("tools")) for r in agent_runs),
        "expected_tool_called": sum(
            case["expected_tool"] in by_key[(case["id"], "agent")].get("tools", [])
            for case in cases if (case["id"], "agent") in by_key
        ),
    }
    source_reviews = [int(row[f"source_{i}_relevance_0_2"])
                      for row in retrieval_rows for i in range(1, RAG_K + 1)
                      if row[f"source_{i}_relevance_0_2"] in ("0", "1", "2")]
    top3_matches = [row["reference_url_in_top3"] for row in retrieval_rows
                    if row["reference_url_in_top3"] != ""]
    metrics["rag_retrieval"] = {
        "questions_with_retrieval": len(top3_matches),
        "reference_url_in_top3": sum(top3_matches),
        "note": "Exact reference URL match is a limited diagnostic, not semantic relevance.",
        "human_scored_passages": len(source_reviews),
        "mean_passage_relevance_0_to_2": round(statistics.mean(source_reviews), 3) if source_reviews else None,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
        pretty = {"baseline": "Gemma only", "rag_only": "Gemma + RAG", "agent": "Full ExoLab agent"}
        for block, file, ylabel, title, multiplier in (
            ("numeric", "numeric_accuracy.png", "Correct answers (%)", "NASA catalog: verified numerical retrieval", 100),
            ("latency_seconds", "latency.png", "Median response time (s)", "End-to-end response latency", 1),
        ):
            field = "accuracy" if block == "numeric" else "median"
            values = [metrics[block][c][field] for c in CONFIGURATIONS]
            if all(value is not None for value in values):
                fig, ax = plt.subplots(figsize=(8, 4.5))
                bars = ax.bar([pretty[c] for c in CONFIGURATIONS], [v * multiplier for v in values])
                ax.set_ylabel(ylabel)
                ax.set_title(title)
                if block == "numeric":
                    ax.set_ylim(0, 110)
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02*max(1, max(values)*multiplier),
                            f"{value * multiplier:.1f}{'%' if block == 'numeric' else ' s'}", ha="center")
                fig.tight_layout()
                fig.savefig(OUT / file, dpi=170)
                plt.close(fig)
    except ImportError:
        print("Matplotlib not installed, charts skipped.", flush=True)

    print("\nTHREE-WAY METRICS\n" + json.dumps(metrics, indent=2), flush=True)
    print(f"\nSaved in {OUT}", flush=True)
    print("Manual review: scientific_review.csv (three answer scores, 0/1/2),", flush=True)
    print("               rag_retrieval_review.csv (passage relevance scores, 0/1/2).", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("all", "numeric", "documentation"), default="all")
    p.add_argument("--limit", type=int, default=None, help="Number of questions from the selected suite")
    p.add_argument("--summarize", action="store_true", help="Rebuild metrics without model calls")
    p.add_argument("--reset", action="store_true", help="Delete ONLY three-way response and review files")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.reset:
        for item in (RAW, CASE_PATH, OUT / "settings.json", OUT / "scientific_review.csv",
                     OUT / "rag_retrieval_review.csv"):
            if item.exists():
                item.unlink()
    # Freeze questions and numerical ground truth for the entire evaluation.
    # Never silently change the target values after some model calls have run.
    if CASE_PATH.exists():
        cases = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    else:
        cases = existing.make_cases()
        CASE_PATH.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    if args.summarize:
        summarize(cases)
        return
    selected = [c for c in cases if args.suite == "all" or c["category"] == args.suite]
    if args.limit is not None:
        if args.limit < 1:
            p.error("--limit must be >= 1")
        selected = selected[:args.limit]
    previous_keys = {(r["id"], r["configuration"]) for r in _load_records()}
    # Rotate first-run order to avoid always privileging a configuration.
    todo = [(c, conf) for i, c in enumerate(selected)
            for conf in CONFIGURATIONS[i % 3:] + CONFIGURATIONS[:i % 3]
            if (c["id"], conf) not in previous_keys]
    print(f"{len(cases)} questions defined, {len(todo)} model calls remaining", flush=True)
    if todo:
        mod = importlib.import_module("exolab_agent")
        llm = getattr(mod, "llm")
        db = getattr(mod, "vector_db")
        agent = getattr(mod, "agent")
        settings_file = OUT / "settings.json"
        if not settings_file.exists():
            settings_file.write_text(json.dumps({
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "model": str(getattr(llm, "model", "unknown")),
                "rag_collection": "nasa_scientific_docs", "rag_top_k": RAG_K,
                "rag_chunk_character_limit": MAX_CHARS_PER_CHUNK,
                "configurations": list(CONFIGURATIONS),
                "notes": "Three conditions run on the SAME questions against the CURRENT RAG collection; numerical ground truth never shown to the model."
            }, indent=2), encoding="utf-8")
        for case, conf in todo:
            print(f"[{conf:8}] {case['id']}", flush=True)
            start = time.perf_counter()
            answer, tools, retrieved, error = "", [], [], ""
            try:
                if conf == "baseline":
                    answer = _invoke_baseline(llm, case)
                elif conf == "rag_only":
                    answer, retrieved = _invoke_rag_only(llm, db, case)
                else:
                    answer, tools, retrieved = _invoke_full_agent(agent, case)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"  ERROR: {error}", flush=True)
            elapsed = round(time.perf_counter() - start, 4)
            record = {
                "id": case["id"], "category": case["category"], "configuration": conf,
                "question": existing.prompt_for(case), "answer": answer,
                "tools": tools, "retrieved": retrieved, "seconds": elapsed, "error": error,
            }
            with RAW.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"  {elapsed:.1f} s; tools={tools}; sources={len(retrieved)}; answer={answer[:95]!r}", flush=True)
    summarize(cases)


if __name__ == "__main__":
    main()
