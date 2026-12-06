# ExoLab AI

**Group 14 — Big Data Group Project**  
**An LLM-powered platform for exoplanet data exploration and transit analysis**

ExoLab AI is a local scientific assistant combining **Gemma 4 (Ollama)**, a **LangChain tool-calling agent**, **NASA catalog queries in DuckDB**, **scientific-document RAG in ChromaDB**, and **physical light-curve analysis using Lightkurve and Astropy's Box Least Squares (BLS)**.

The software can answer natural-language questions about confirmed catalog planets, retrieve NASA science documentation, download selected Kepler/TESS observations, search for periodic transits, validate predictions on held-out observations, and analyze user-provided light curves from stars not present in the NASA catalog. A transit-like signal is **not** a confirmed exoplanet.

> **Reviewers:** You can inspect the code and saved notebook outputs on GitHub without running a local model. To **execute** the scientific and agent demonstrations, follow the installation instructions below. The interactive notebook is a research/demo interface, not a publicly hosted service.

## Run the web app (Windows / Conda)

In PowerShell or Anaconda Prompt, open the repository root and activate your Python 3.11 `exolab` environment.

```powershell
conda activate exolab
python -m pip install -r requirements-web.txt
python setup_exolab.py --skip-rag
python -m streamlit run app.py
```

Open `http://localhost:8501`. The setup command creates the local NASA catalog if it is missing. For an offline first look, you can start Streamlit before running setup and open **Research Results** or analyze a bundled synthetic light curve in **Transit Laboratory**.

To enable **AI Research Assistant**, start Ollama, then run these commands from the repository root. Once setup completes, open or refresh the Assistant page.

```powershell
ollama pull all-minilm
ollama pull gemma4:e4b-it-q4_K_M
python setup_exolab.py
```

See the [deployment and operation guide](docs/web-app.md) for private-repository hosting and separate Ollama setup. The [verification report](docs/web-verification.md) records the tests, live-data checks, and screenshots.

## Quick start (Windows / Conda)

Requirements: Python 3.11, internet access for initial NASA/RAG downloads, and [Ollama](https://ollama.com/) for the retrieval embeddings and local Gemma agent. The model requires sufficient local RAM/compute. Other platforms can use their equivalent terminal commands.

```powershell
git clone https://github.com/espanahugo/Big_Data_Project.git
cd Big_Data_Project
conda create -n exolab python=3.11 -y
conda activate exolab
python -m pip install -r requirements.txt
```

Install Ollama separately and ensure its server is running. Then pull the exact configured models:

```powershell
ollama pull all-minilm
ollama pull gemma4:e4b-it-q4_K_M
```

Check the exact tags on your local Ollama installation with `ollama list`. This repo's model name is set in `exolab_agent.py`; a differently named model must be configured there.

Prepare the data and vector index:

```powershell
python setup_exolab.py
```

This runs `download_catalog.py` (NASA Planetary Systems CSV), `database.py` (DuckDB) and `build_rag.py` (fetches scientific webpages, chunks them and builds Chroma) when their outputs are missing. Chroma indexing requires Ollama and `all-minilm`. If Ollama is unavailable, the setup script reports that RAG has not been built; run `python build_rag.py` after starting Ollama.

Then run the application:

```powershell
python exolab_agent.py
```

Example questions:
- `How many planets in our local NASA catalog are missing mass measurements?`
- `What is the density of 55 Cnc e? State the mass and radius units.`
- `Explain how the transit method detects exoplanets using retrieved NASA documentation.`
- `Analyze synthetic_star_2.csv for evidence of a transiting planet. The star has radius and mass 0.78 solar units.`

For the final example, first copy `examples/synthetic_star_2.csv` into `data/user_observations/` (see below).

### Professor-facing interactive notebook

```powershell
python -m ipykernel install --user --name exolab --display-name "Python (exolab)"
python -m jupyter notebook
```

Open `ExoLab_demo.ipynb` and select **Python (exolab)**. The kernel name is illustrative; any kernel with the installed dependencies works.

The notebook contains self-contained positive/negative synthetic controls, interactive widgets, catalog analysis, document retrieval, Kepler transit analysis, and benchmark summaries. By default, long/network-dependent operations and live agent invocation are **opt-in**. Configure the notebook controls `DOWNLOAD_KEPLER_IF_MISSING` and `RUN_AGENT` to enable those steps. The notebook runs scientific modules directly to show their computations; `exolab_agent.py` is the actual LLM application. GitHub renders saved notebook outputs statically, but does not execute widget buttons.

### Testing a synthetic star without NASA observations

The committed examples require no catalog lookup for transit characterization.

```powershell
New-Item -ItemType Directory -Force data/user_observations
Copy-Item examples/synthetic_star_2.csv data/user_observations/
python candidate_characterization.py --file synthetic_star_2.csv --stellar-radius-solar 0.78 --stellar-mass-solar 0.78
```

Results appear in `data/candidate_results/` (JSON and PNG). This direct Python test does **not** need the Gemma model or RAG. With the full agent running, ask the natural-language question above to exercise autonomous tool selection.

## Reproducing the real Kepler-10 analysis

NASA MAST network access is required for the initial download. To download **Kepler-10 Quarter 2** (not a different quarter):

```powershell
python lightcurves.py --target Kepler-10 --mission Kepler --segment 2
python transit_analysis.py --target Kepler-10 --mission Kepler --segment 2
python transit_validation.py --target Kepler-10 --mission Kepler --segment 2
```

The downloader creates Parquet photometry and metadata in `data/lightcurves/`; BLS and held-out diagnostic plots/JSON are generated in `data/bls_results/` and `data/validation_results/`. The raw outputs in `data/` are generated and intentionally not committed; selected diagnostic plots are committed under [`results/figures/`](results/figures/).

## Reproducing the evaluations

```powershell
python benchmark_scalability.py
python evaluate_three_way.py
```

The scalability benchmark compares Pandas CSV workflows against persistent-table DuckDB queries at increasing row counts using **synthetic replications of NASA catalog rows**. This measures a useful single-machine performance difference but is **not** a real million-planet catalog or distributed throughput test. DuckDB database construction time is measured separately from warm query execution.

`evaluate_three_way.py` evaluates **Gemma only**, **Gemma + retrieved documentation**, and **Gemma + RAG + scientific tools** on the same questions. The system stores numerical scores, raw model responses, source passages and latency metrics under `data/evaluation_three_way/`. Human scientific-answer and retrieved-passage relevance scores must be entered/reviewed manually; rerun `python evaluate_three_way.py --summarize` afterward. The evaluation results depend on the catalog snapshot, models and Chroma documents present when executed; record these details when comparing runs.

## Published results and figures

The checked-in [results directory](results/) provides the experimental evidence **without requiring a local Ollama installation**. Raw local data, downloaded observations, and model files remain excluded from Git; these are selected evaluation artifacts and figures from one recorded run.

| Measure | Gemma only | Gemma + RAG | Full ExoLab AI |
| --- | ---: | ---: | ---: |
| NASA catalog numeric correctness (15 questions) | 1/15 (6.7%) | 0/15 (0%) | 14/15 (93.3%) |
| Documentation quality, manually reviewed (5 questions; 0–2 each) | 10/10 | 8/10 | 10/10 |
| Median latency across 20 questions | 4.776 s | 5.777 s | 5.306 s |

For retrieval, 15 passages were manually scored, averaging **1.467/2** relevance. The expected reference URL was among the first three retrieved sources on 3 of 5 documentation questions. This URL-match proxy does **not** establish semantic relevance or claim-level citation support. These are small, project-specific test suites, not general model benchmarks.

**Reviewable files:** [Full metrics](results/evaluation/metrics.json), [numeric question-level scores](results/evaluation/numeric_scores.csv), [scientific answer reviews](results/evaluation/scientific_review.csv), [retrieval relevance reviews](results/evaluation/rag_retrieval_review.csv), [questions and references](results/evaluation/questions_and_references.json), [raw model responses](results/evaluation/responses.jsonl), and [scalability benchmark data](results/benchmark/results.csv).

**Figures:** [numeric accuracy](results/figures/evaluation/numeric_accuracy.png), [response latency](results/figures/evaluation/latency.png), [Pandas vs DuckDB performance](results/figures/benchmark/performance.png), [peak memory](results/figures/benchmark/memory.png), [Kepler-10 BLS](results/figures/bls/Kepler-10_Kepler_Kepler_Quarter_02_bls.png), [Kepler-10 held-out validation](results/figures/validation/Kepler-10_Kepler_Kepler_Quarter_02_heldout_validation.png), and [candidate characterization plots](results/figures/candidates/).

The synthetic experiments include transit-positive and noise-only controls. None of the candidate plots should be interpreted as observational confirmation of a new planet.

## Troubleshooting: DuckDB storage versions

If a Jupyter or agent run reports **"database file with version number 69 ... can only read versions between 64 and 68"**, the database was created using DuckDB 2.x but the active Python environment contains DuckDB 1.x. This repo now requires DuckDB 2.x. Activate the **same environment used as the notebook kernel**, run `python -m pip install -r requirements.txt`, and **restart the Jupyter kernel**. Check with `python -c "import duckdb; print(duckdb.__version__)"`. Do not delete the database merely to silence a version mismatch.

## Architecture and data provenance

```text
User question
    |
Quantized Gemma 4 via Ollama
    |
LangChain agent / tool selection
    +-- NASA Planetary Systems -> DuckDB -> catalog statistics, lookup, density
    +-- NASA / astronomy webpages -> all-minilm -> Chroma -> RAG passages + URLs
    +-- NASA MAST -> Lightkurve -> Parquet -> BLS + held-out prediction
    +-- Local telescope CSV/Parquet/FITS -> BLS -> candidate vetting + estimates
```

Core files: `exolab_agent.py` (agent + tools), `database.py` (SQL access), `build_rag.py` (source collection and embeddings), `lightcurves.py` (MAST), `transit_analysis.py` and `transit_validation.py` (Kepler/TESS), `candidate_characterization.py` (unknown-star inputs), `evaluate_three_way.py`, `benchmark_scalability.py` and `ExoLab_demo.ipynb` (evaluation and demonstration).

The source corpus includes NASA science, NASA Exoplanet Archive documentation, and Lightkurve tutorials. Downloaded pages can change, so rebuilding the RAG index later may yield different chunks or responses. Catalog totals are likewise snapshot-dependent.

**Why DuckDB instead of proposed Dask?** The submitted proposal envisioned partitioned Dask processing. The final implementation uses DuckDB for embedded structured SQL, Parquet for light-curve storage and Chroma for vector search, with a reproducible Pandas-vs-DuckDB benchmark. We do **not** claim a distributed Dask benchmark.

## Important limitations

- BLS always chooses a best-fitting signal, even from noise. Candidate labels rely on preliminary SNR and event checks; they are **not calibrated false-alarm probabilities**. Eclipsing binaries, stellar variability, dilution, sampling aliases and systematics can produce transit-like signals.
- Transit depth yields a simplified planet-to-star radius ratio. Absolute planet radius assumes a known stellar radius; approximate orbital distance assumes a stellar mass. Transit photometry alone does **not** measure planetary mass or confirm a planet.
- Inferred estimates lack full propagated stellar and photometric uncertainties. Automated baseline detrending is a heuristic and requires broader observational validation.
- NASA detections and catalog measurements are incomplete and selection-biased. Retrieved text can be irrelevant; retrieved URLs do not guarantee that generated scientific claims are supported. LLM responses can misinterpret units even after correct tool calls.
- The positive/negative synthetic examples demonstrate basic functionality; they do not establish clinical/professional-style detection reliability. This is an experimental scientific prototype.

## Repository hygiene and reproducibility

Generated `data/`, `chroma_db/` and downloaded `documents/` are ignored by Git. Small synthetic examples are versioned in `examples/`. To create an exact environment manifest for a particular validated run:

```powershell
python -m pip freeze > environment-frozen.txt
```

The published `requirements.txt` contains compatible package families, not a byte-for-byte lockfile. Do not commit credentials, private telescope observations, the entire local model cache or machine-specific paths.

**Authors:** Group 14 — Hugo España Ventura and Samuel Cerqueda de Oliveira.  
**Original data:** NASA Exoplanet Archive, NASA MAST and credited external scientific documentation.
