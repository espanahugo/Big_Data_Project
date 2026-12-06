# ExoLab AI web app

Start the application from the repository root with `python -m streamlit run app.py` after completing the [Windows and Conda setup](../README.md#run-the-web-app-windows--conda). The web app runs alongside the CLI, notebook, and analysis scripts. To start from a fresh machine, create the Python 3.11 environment using the [project quick start](../README.md#quick-start-windows--conda).

## Data and compute

| Feature | Input and computation | Setup |
| --- | --- | --- |
| Mission Control and Exoplanet Explorer | Read-only queries against the local NASA Planetary Systems snapshot in DuckDB. Plots and summaries use the snapshot available on the server. | `python setup_exolab.py --skip-rag` |
| Transit Laboratory, NASA observations | Uses cached Parquet photometry when available, or downloads observations through NASA MAST and Lightkurve. Astropy BLS fits a transit candidate; held-out scoring uses later observations. | Internet for first download. `python setup_exolab.py --skip-rag --with-kepler` primes Kepler-10 Quarter 2. |
| Transit Laboratory, uploads and examples | Processes CSV, Parquet, and compatible FITS light curves on the app server through the project’s candidate characterization pipeline. The examples in `examples/` are simulated. | No Ollama or NASA downloads needed. Use your own trusted local instance for unpublished observations. |
| Research Results | Displays the checked-in evaluation tables and diagnostic figures from the recorded experiments in `results/`. | No generated data needed. |
| AI Research Assistant | Invokes the existing LangChain agent with Gemma 4, local DuckDB, and Chroma retrieval. Ollama serves both inference and embeddings. Retrieved URLs identify the passages returned by the tool. | Both Ollama models, the local NASA snapshot, and a populated Chroma index from `python setup_exolab.py`. |

The app loads data and optional services on demand. A session holds the chat and current analysis while the browser is connected. Download any analysis you want to keep. The web assistant uses the Transit Laboratory for visitor uploads; the CLI still supports files staged in `data/user_observations/`.

### Reproducing analyses

Follow the [Kepler-10 reproduction commands](../README.md#reproducing-the-real-kepler-10-analysis) for the observation used in the published diagnostics. The [evaluation commands](../README.md#reproducing-the-evaluations) rerun the model and database tests and explain where to enter the manual scientific-answer and retrieval scores. The [notebook](../ExoLab_demo.ipynb) includes fixed-seed, transit-positive and noise-only controls. Keep the input catalog snapshot, model tags, corpus versions, and dependency versions with each run you intend to compare.

The fitted period and depth describe a candidate light-curve pattern. Sampling aliases, stellar variability, and eclipsing binaries can yield similar signals. Radius estimates use a simplified transit geometry and an independently supplied stellar radius. Approximate orbital distances use an independently supplied stellar mass. Neither the signal strength nor the held-out improvement is a calibrated probability. See the [project limitations](../README.md#important-limitations) for assumptions and selection effects.

## Public portfolio deployment without Ollama

Render is a practical free trial for the catalog, research results, and small synthetic light curves. Its Web Service can build from a private GitHub repository and serve the app at a public HTTPS URL with the repository retaining its private visibility. It supports WebSockets, which Streamlit uses for sessions. [Render Web Services](https://render.com/docs/web-services)

1. In Render, create a **Web Service**, link GitHub, and grant the hosting provider access to `espanahugo/Big_Data_Project`. Select `feature/exolab-web-app` for a branch preview or the branch that contains the merged app. Leave **Root Directory** empty and choose **Python**.
2. Select the **Free** instance type. Set `PYTHON_VERSION` to a supported `3.11` patch version, such as `3.11.18`, and `EXOLAB_ENABLE_ASSISTANT` to `0`. [Render Python versions](https://render.com/docs/python-version)
3. Use this **Build Command** to install the application and generate the server’s NASA snapshot. The build downloads the catalog from the NASA Exoplanet Archive.

   ```bash
   python -m pip install -r requirements-web.txt && python setup_exolab.py --skip-rag
   ```

4. Use this **Start Command** and, optionally, set **Health Check Path** to `/_stcore/health`.

   ```bash
   python -m streamlit run app.py --server.headless true --server.address 0.0.0.0 --server.port "$PORT"
   ```

5. After deployment, open the hosted URL and check Home and Explorer for the NASA snapshot, Research Results for saved experiments, and Transit Laboratory with a bundled sample. The Assistant page should report that inference is disabled on this server.

Render’s free service currently has 512 MB of RAM and sleeps after 15 minutes without traffic. Runtime-created caches disappear on a restart, sleep, or redeploy. The catalog is generated during the build so the deployed copy starts with its own snapshot. Live MAST queries and large or concurrent analyses may exceed free-tier limits. Leave the workspace without a payment method if you want usage limits to suspend service or builds when its included quotas are exhausted. [Render free plan limits](https://render.com/docs/free), [Render pricing](https://render.com/pricing)

Streamlit Community Cloud also supports public apps sourced from private GitHub repositories. This checkout uses a separate `requirements-web.txt` and a catalog build command. Community Cloud auto-detects dependency files and starts Streamlit from the repository root, so a deployment there would need an entry point with a recognized dependency file and a way to provision the catalog. [Community Cloud dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [Community Cloud sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

## Ollama on a separate server

The Streamlit process calls Ollama on the server side. `OLLAMA_HOST` defaults to `http://127.0.0.1:11434`, so on a hosted instance that default addresses the hosting instance itself. Use a separate inference host with enough RAM and compute for `gemma4:e4b-it-q4_K_M` and `all-minilm`; install both tags there. Choose a trusted private network between the web and model hosts and restrict the Ollama port to the web server. The local Ollama API uses network access as its boundary. If a trusted HTTPS inference gateway requires a Bearer token, set `OLLAMA_API_KEY` through the web host’s secret settings. [Ollama server configuration](https://docs.ollama.com/faq#how-can-i-expose-ollama-on-my-network), [Ollama API authentication](https://docs.ollama.com/api/authentication)

On the **web host**, with its working directory at the app checkout, configure the endpoint and build the Chroma index using the same embeddings model that will serve queries. Replace `ollama.internal` with your private service address:

```bash
export OLLAMA_HOST=http://ollama.internal:11434
unset EXOLAB_ENABLE_ASSISTANT
python setup_exolab.py
python -m streamlit run app.py --server.headless true
```

Store the application’s DuckDB snapshot, Chroma index, and MAST cache on persistent storage for an inference-enabled deployment. In a self-hosted setup, terminate public HTTPS at a reverse proxy or load balancer that forwards WebSockets. Start with access limited to your team so you can measure inference latency and resource usage before offering shared public access. [Streamlit HTTPS support](https://docs.streamlit.io/develop/concepts/configuration/https-support), [Streamlit client/server architecture](https://docs.streamlit.io/develop/concepts/architecture/architecture)

## Troubleshooting

- **Missing catalog:** Run `python setup_exolab.py --skip-rag` from the repository root with internet access. If the CSV is already present, `python database.py` builds just the DuckDB file. For storage version 69, use the [DuckDB 2.x guidance](../README.md#troubleshooting-duckdb-storage-versions).
- **Assistant unavailable:** Check `ollama list` for the two exact model tags. Check that the Streamlit process can reach the configured Ollama URL and has a populated local `chroma_db/`. After starting Ollama, run `python build_rag.py` if the collection still needs to be built. The rest of the app can be used while inference is unavailable.
- **No available NASA observations:** Check the target against the selected mission and retry after restoring network access. The bundled light curves and precomputed Kepler-10 figures can be used offline.
