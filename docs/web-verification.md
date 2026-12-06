# Web app verification

The verification environment used Linux, Python 3.11.18, Streamlit 1.68.0, DuckDB 2.0.1, Plotly 6.9.0, Astropy 7.2.4, and Lightkurve 2.6.0.

## Automated checks

```bash
python -m unittest discover -s tests -v
```

All nine tests passed. The suite covers all six routes without a generated catalog or network, a DuckDB fixture built by the existing database script, catalog search and units, the assistant’s disabled and unreachable states, executed-tool traces and retrieved URLs, MAST connection failure, and the same simulated observation analyzed from CSV, Parquet, and compatible TESS-format FITS. The upload check verifies the period, depth, duration, conditional radius and orbital distance, and the absence of a mass or detection probability.

## Live data and browser checks

| Workflow | Observed result |
| --- | --- |
| NASA Exoplanet Archive → DuckDB | The setup script downloaded 6,476 catalog rows. Kepler-10 host search returned three exact host matches. The catalog-derived Kepler-10 b density was 5.62 g/cm³ under the project’s mass-provenance rule. |
| NASA MAST | Kepler-10 quarters and TESS sectors for TIC 261136679 were discoverable. Kepler-10 Quarter 2 and TIC 261136679 Sector 1 downloaded successfully. BLS and held-out analysis completed on both observations. |
| Kepler-10 Quarter 2 | The fresh BLS run estimated 0.837735 days and 153.7 ppm. Held-out observations covered 39 predicted events, with a mean depth of 99.9 ppm and approximately 5.2% lower mean squared error than a constant-flux baseline. These figures are from the fresh run. The Research Results page shows the original saved experiment. |
| Bundled simulated observation | Synthetic star 2 returned a period of about 3.270 days and was analyzed from each supported file format. |
| Assistant wiring | An isolated scripted Ollama-compatible endpoint exercised the real LangChain graph, Chroma query, tool traces, source links, and follow-up history. The deployed preview reports the unavailable service. |
| Chromium | Checked the desktop navigation, a 390 px Mission Control viewport, the unavailable assistant, catalog plots, and the Transit Laboratory’s sample, upload, download, and cached Kepler workflows. |

The exact Gemma model exceeded the cloud workspace’s available storage once the Ollama runtime was accounted for. Live Gemma inference and a production Chroma index were unavailable. The Windows commands and public hosting configuration were documented. The verification ran on Linux and used a private cloud preview.

## Screenshots

- [Mission Control](screenshots/mission-control.jpg)
- [Exoplanet Explorer](screenshots/exoplanet-explorer.jpg)
- [Transit Laboratory](screenshots/transit-laboratory.jpg)
- [Research Results](screenshots/research-results.jpg)
