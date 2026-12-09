# ExoLab AI

**Group 14 — Big Data Group Project**  
**An LLM-powered platform for exoplanet data exploration and transit analysis**

ExoLab AI is a local scientific assistant combining **Gemma 4 (Ollama)**, a **LangChain tool-calling agent**, **NASA catalog queries in DuckDB**, **scientific-document RAG in ChromaDB**, and **physical light-curve analysis using Lightkurve and Astropy's Box Least Squares (BLS)**.

The software can answer natural-language questions about confirmed catalog planets, retrieve NASA science documentation, download selected Kepler/TESS observations, search for periodic transits, validate predictions on held-out observations, and analyze user-provided light curves from stars not present in the NASA catalog. A transit-like signal is **not** a confirmed exoplanet.

## Choose how to use ExoLab AI

| Option | What you need | What you can do |
| --- | --- | --- |
| **A — Read and inspect the project** | Web browser and access to this repository | View the guided notebook, saved outputs, figures, source code and evaluation results. No installation required. |
| **B — Reproduce the experiments locally** | Git, Miniconda, Ollama, internet access and sufficient disk space/RAM | Rebuild the datasets and RAG index, run Gemma, analyze observations and repeat the evaluations. |

### Option A — Read the project without installing anything

1. Open the [interactive demonstration notebook](ExoLab_demo.ipynb) on GitHub and read Sections 1–7 in order. GitHub displays the saved outputs and embedded plots; it does not execute the notebook.
2. Explore the [published results](results/) and [evaluation metrics](results/evaluation/metrics.json) for the numerical evidence.
3. Inspect the linked Python source files and the architecture below for implementation details.

No Python, Git, Conda or Ollama installation is needed for this option. If the repository is private, sign in to a GitHub account that has been granted access.

### Option B — Reproduce the project locally (Windows or macOS)

The instructions below start from a computer without Python or any project dependencies. Follow Step 0 for your operating system, then use the common Steps 1–5. On Windows, use **Anaconda Prompt / Miniconda Prompt (cmd)**; on macOS, use **Terminal**.

#### Step 0 — Install prerequisites

##### Windows

Install the following applications if they are not already present:

1. **Git:** Download [Git for Windows](https://git-scm.com/download/win) and run the installer. Keep Git available from the command line.
2. **Miniconda:** Download the appropriate Windows installer from [Anaconda's download page](https://www.anaconda.com/download). Run the installer (a per-user installation is sufficient on a typical personal computer). Conda will install Python 3.11 in the dedicated environment in Step 1; a separate Python installation is unnecessary.
3. **Ollama:** Open the [official Windows download page](https://ollama.com/download/windows), choose the manual download for Windows, run `OllamaSetup.exe` and complete the installation. Ollama normally starts its local server automatically. Open Ollama from the Windows Start menu if it is not running. See the [official Windows installation and requirements guide](https://docs.ollama.com/windows) for details.

Close any previously opened terminals. Open **Anaconda Prompt** or **Miniconda Prompt** from the Start menu and verify:

```bat
git --version
conda --version
ollama --version
ollama list
```

If `ollama list` cannot connect to the server, launch Ollama from the Start menu. Alternatively, only if no Ollama server is already running, open a separate terminal and run `ollama serve`; leave that terminal open while using ExoLab. The default local API is `http://localhost:11434`. If a command is not recognized, reopen the prompt after installation and check that the corresponding application is installed and on PATH.

##### macOS (MacBook / Mac)

1. **Check your Mac:** Open Apple menu → About This Mac. Note the macOS version and whether the processor is Apple Silicon (M series, `arm64`) or Intel (`x86_64`). Ollama requires macOS 14 (Sonoma) or newer. Apple Silicon supports GPU acceleration; Intel Macs run Ollama on the CPU and may be slower.
2. **Git:** Open Terminal (Applications → Utilities → Terminal) and run `git --version`. If Git is missing, run the command below and complete Apple's command-line tools installation:

   ```bash
   xcode-select --install
   ```

3. **Miniconda:** Follow the [official Miniconda installation guide](https://www.anaconda.com/docs/getting-started/miniconda/install). Download the macOS installer for your processor from the [official installer directory](https://repo.anaconda.com/miniconda/): `MacOSX-arm64` for Apple Silicon, or `MacOSX-x86_64` for Intel (Intel installers are archived/older). Run the `.pkg` installer, or follow the guide for the shell installer. Allow Conda to initialize your shell if prompted. Close and reopen Terminal. If `conda` is not recognized, use the installer’s shell-initialization instructions (`conda init zsh` for the default macOS shell, using the installed Conda executable if needed), then restart Terminal. Python 3.11 will be installed in Step 1.
4. **Ollama:** Download the Mac installer from [ollama.com/download/mac](https://ollama.com/download/mac). Open the downloaded disk image, move Ollama into Applications, and launch the app. Allow the application to install its command-line link if prompted. See the [official macOS guide](https://docs.ollama.com/macos). Keep Ollama running during setup and inference.

Open a fresh Terminal window and check:

```bash
git --version
conda --version
ollama --version
ollama list
```

If `ollama` is not recognized, reopen the app and Terminal; for an installation in Applications, the CLI can also be added to the current shell with `export PATH="/Applications/Ollama.app/Contents/Resources:$PATH"`. If the CLI cannot connect, launch Ollama from Applications, or use `ollama serve` in a separate Terminal window if a server is not already running. Do not start a second server on the same port.

Once these commands succeed, continue with Steps 1–5 below in Terminal. No separate Python or Jupyter installation is necessary. The macOS instructions have been reviewed but the full pipeline has not been independently executed on a Mac; older Intel systems may have additional dependency or performance limitations.

**Hardware and network:** Allow sufficient free disk space for the application, model downloads, Python packages and astronomy data. Local model inference requires adequate RAM and may be slow on CPU-only machines. A compatible GPU can accelerate inference but is not mandatory if sufficient CPU memory is available. The first setup requires internet access to download packages, models and NASA data. No paid LLM API key is required. If institutional policies prevent installing or running software, use Option A.

#### Step 1 — Clone the repository and create the Python environment (both platforms)

Run the following in Anaconda Prompt / Miniconda Prompt (Windows) or Terminal (macOS). These commands are identical on both systems:

```bash
git clone https://github.com/espanahugo/Big_Data_Project.git
cd Big_Data_Project
conda create -n exolab python=3.11 -y
conda activate exolab
python --version
python -m pip install -r requirements.txt
python -m pip check
```

If the repository is private, authenticate with a GitHub account that has access. Follow any Conda channel terms prompts according to your institution's policy. All subsequent commands should run from the cloned repository with the `exolab` environment active.

#### Step 2 — Download the exact local models

With Ollama running, execute:

```bash
ollama pull all-minilm
ollama pull gemma4:e4b-it-q4_K_M
ollama list
```

Confirm that both models appear in the list. The first is used for embeddings; the second is the quantized LLM used by the agent. Downloads may take time depending on the connection. The model name is configured in `exolab_agent.py`; do not substitute another tag when reproducing the reported evaluation.

#### Step 3 — Prepare the catalog, vector index and telescope data

```bash
python setup_exolab.py --with-kepler
```

This downloads the NASA Planetary Systems catalog, builds DuckDB, downloads scientific documentation, builds the Chroma vector index, and retrieves Kepler-10 Quarter 2 observations. Verify that setup reports successful RAG indexing; if Ollama was unavailable, start it and run `python build_rag.py`. For a smaller initial setup without telescope observations, use `python setup_exolab.py` instead.

#### Step 4 — Launch the application

```bash
python exolab_agent.py
```

Example questions:
- `How many planets in our local NASA catalog are missing mass measurements?`
- `What is the density of 55 Cnc e? State the mass and radius units.`
- `Explain how the transit method detects exoplanets using retrieved NASA documentation.`
- `Analyze synthetic_star_2.csv for evidence of a transiting planet. The star has radius and mass 0.78 solar units.`

For the final example, first copy `examples/synthetic_star_2.csv` into `data/user_observations/` (see below).

#### Step 5 — Run the professor-facing interactive notebook

```bash
python -m ipykernel install --user --name exolab --display-name "Python (exolab)"
python -m jupyter notebook
```

Open `ExoLab_demo.ipynb` in the browser window launched by Jupyter and select **Python (exolab)** as the kernel. Use **Kernel → Restart Kernel and Run All Cells** (or the equivalent Run All command). The kernel name is illustrative; any kernel with the installed dependencies works. Keep Ollama running. If you have not downloaded Kepler-10 in Step 3, enable `DOWNLOAD_KEPLER_IF_MISSING` in the notebook to execute the real-observation analysis rather than display its saved figure.

The notebook is a **short guided story for non-astronomers**: database → tool-using Gemma agent → RAG → real Kepler observations → held-out prediction → **synthetic unknown-star transit tests** → quantitative LLM and DuckDB results. It embeds previously published figures for offline review and includes executable tests. The fixed-seed synthetic positive and noise-only controls are generated by [`demo_controls.py`](demo_controls.py), while `examples/` contains three additional synthetic stars for the independent [`candidate_characterization.py`](candidate_characterization.py) pipeline. The optional second agent call can demonstrate autonomous characterization of Synthetic Star 2.

Set `RUN_AGENT=False` and `RUN_RAG=False` if Ollama is unavailable; the current guided notebook enables the main live agent example by default for local demonstrations. MAST downloads remain opt-in (`DOWNLOAD_KEPLER_IF_MISSING`). Individual numerical analysis steps use existing Python modules, and all detailed experiments and benchmarks remain in versioned scripts. GitHub shows static notebook text and saved outputs without executing the model.

### Testing a synthetic star without NASA observations

The committed examples require no catalog lookup for transit characterization.

**Windows (Anaconda Prompt):**

```bat
if not exist data\user_observations mkdir data\user_observations
copy examples\synthetic_star_2.csv data\user_observations\
python candidate_characterization.py --file synthetic_star_2.csv --stellar-radius-solar 0.78 --stellar-mass-solar 0.78
```

**macOS (Terminal):**

```bash
mkdir -p data/user_observations
cp examples/synthetic_star_2.csv data/user_observations/
python candidate_characterization.py --file synthetic_star_2.csv --stellar-radius-solar 0.78 --stellar-mass-solar 0.78
```

Results appear in `data/candidate_results/` (JSON and PNG). This direct Python test does **not** need the Gemma model or RAG. With the full agent running, ask the natural-language question above to exercise autonomous tool selection.

## Reproducing the real Kepler-10 analysis

NASA MAST network access is required for the initial download. To download **Kepler-10 Quarter 2** (not a different quarter):

```bash
python lightcurves.py --target Kepler-10 --mission Kepler --segment 2
python transit_analysis.py --target Kepler-10 --mission Kepler --segment 2
python transit_validation.py --target Kepler-10 --mission Kepler --segment 2
```

The downloader creates Parquet photometry and metadata in `data/lightcurves/`; BLS and held-out diagnostic plots/JSON are generated in `data/bls_results/` and `data/validation_results/`. The raw outputs in `data/` are generated and intentionally not committed; selected diagnostic plots are committed under [`results/figures/`](results/figures/).

## Reproducing the evaluations

```bash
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

```bash
python -m pip freeze > environment-frozen.txt
```

The published `requirements.txt` contains compatible package families, not a byte-for-byte lockfile. Do not commit credentials, private telescope observations, the entire local model cache or machine-specific paths.

**Authors:** Group 14 — Hugo España Ventura and Samuel Cerqueda de Oliveira.  
**Original data:** NASA Exoplanet Archive, NASA MAST and credited external scientific documentation.
