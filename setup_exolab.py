"""Prepare ExoLab AI for a fresh checkout.

Usage from repository root:
  python setup_exolab.py
  python setup_exolab.py --with-kepler
  python setup_exolab.py --skip-rag

Requires `python -m pip install -r requirements.txt`.
The NASA catalog and scientific documents require internet access.
RAG indexing additionally requires the Ollama service and 'all-minilm' model.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from ollama_settings import DEFAULT_OLLAMA_HOST, EMBEDDING_MODEL, GEMMA_MODEL, ollama_headers

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CATALOG = DATA / "nasa_planets.csv"
DB = DATA / "exolab.duckdb"
VECTOR = ROOT / "chroma_db"


def run_script(file_name: str) -> None:
    print(f"\n=== {file_name} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / file_name)], cwd=ROOT, check=True)


def check_ollama() -> bool:
    try:
        import requests
        response = requests.get(
            (os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).rstrip("/") + "/api/tags",
            headers=ollama_headers(),
            allow_redirects=False,
            timeout=5,
        )
        response.raise_for_status()
        installed = [str(x.get("name", "")) for x in response.json().get("models", [])]
        print("Ollama is reachable. Installed models:", installed, flush=True)
        if not any(n.split(":")[0] == EMBEDDING_MODEL for n in installed):
            print(f"Embedding model missing. Run: ollama pull {EMBEDDING_MODEL}")
            return False
        return True
    except Exception as exc:
        print(f"Ollama not reachable: {type(exc).__name__}: {exc}")
        print("Start Ollama, then run: ollama pull all-minilm")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-kepler", action="store_true", help="Download Kepler-10 Quarter 2 from NASA MAST")
    parser.add_argument("--skip-rag", action="store_true", help="Prepare catalog only; do not download RAG sources")
    parser.add_argument("--force", action="store_true", help="Recreate existing catalog and DuckDB table")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)

    if args.force or not CATALOG.is_file():
        run_script("download_catalog.py")
    else:
        print(f"NASA catalog exists: {CATALOG}")

    if args.force or not DB.is_file():
        run_script("database.py")
    else:
        print(f"DuckDB exists: {DB}")

    if args.skip_rag:
        print("RAG indexing skipped as requested.")
    elif VECTOR.is_dir() and not args.force:
        print(f"Chroma directory exists: {VECTOR}")
        print("To rebuild/reindex it, run: python build_rag.py")
    elif check_ollama():
        run_script("build_rag.py")
    else:
        print("RAG was NOT built. Set up Ollama, then run: python build_rag.py")

    if args.with_kepler:
        from lightcurves import retrieve_light_curve
        print("\nDownloading Kepler-10, Quarter 2 (NASA MAST)...", flush=True)
        result = retrieve_light_curve(target="Kepler-10", mission="Kepler", segment=2)
        print(result)
    else:
        print("Kepler-10 download is optional: python setup_exolab.py --with-kepler")

    print("\nSetup finished. To use the full agent, also install the LLM:")
    print(f"  ollama pull {GEMMA_MODEL}")
    print(f"  ollama pull {EMBEDDING_MODEL}")
    print("Run: python exolab_agent.py")
    print("Or open: ExoLab_demo.ipynb")
    if not VECTOR.is_dir():
        print("NOTE: the full agent requires a populated chroma_db; run python build_rag.py")


if __name__ == "__main__":
    main()
