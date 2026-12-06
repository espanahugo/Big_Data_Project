"""Methods, reproducibility, and project attribution."""

import streamlit as st

from exolab_web.ui import ASSETS, page_intro


def render():
    page_intro(
        "About / Methodology", "From observations to evidence",
        "The methods, data sources, and assumptions behind ExoLab AI.",
    )
    st.subheader("Scientific architecture")
    modules = (
        ("Catalog", "The Planetary Systems table from the NASA Exoplanet Archive supplies one default record per planet. DuckDB runs read-only catalog queries in the interface."),
        ("Photometry", "Lightkurve searches and downloads Kepler and TESS light curves through NASA MAST. The transit laboratory also accepts compatible CSV, Parquet, and FITS light curves."),
        ("Transit analysis", "Astropy's Box Least Squares searches for repeating decreases in brightness. For NASA observations, the held-out check estimates an ephemeris on the earlier cadences and tests predicted windows on later cadences."),
        ("Research assistant", "LangChain connects the Ollama Gemma 4 model to the scientific tools and retrieves scientific passages from Chroma using all-minilm embeddings. The assistant shows executed tools and available source URLs."),
    )
    for start in range(0, len(modules), 2):
        for col, (title, description) in zip(st.columns(2), modules[start:start + 2]):
            with col, st.container(border=True):
                st.markdown(f"### {title}")
                st.write(description)

    st.subheader("How to interpret the outputs")
    st.markdown(
        """
- BLS can find a best-fitting signal in noise. Eclipsing binaries, stellar variability, dilution, sampling aliases, and instrument systematics can also produce periodic dips.
- Under the simplified transit model, relative flux depth estimates the squared planet-to-star radius ratio. An absolute radius requires a stellar radius. An approximate orbital distance requires stellar mass and assumes the companion is much less massive than the star. Transit photometry alone cannot establish companion mass or confirm a planet.
- Catalog comparisons inherit measurement gaps and discovery biases. The density comparison uses positive radii and values whose NASA provenance is ‘Mass’.
- Retrieved URLs identify returned source passages. Review those passages and the underlying calculations before relying on model-generated claims.
        """
    )
    st.subheader("Reproducibility")
    st.write(
        "The repository includes the demonstration notebook, synthetic light curves, evaluation inputs and reference answers, scored responses, and saved scientific figures. "
        "The catalog and document index are generated locally. Record the archive snapshot, dependency versions, model tag, and retrieval corpus when comparing runs."
    )
    st.link_button("Repository and setup guide ↗", "https://github.com/espanahugo/Big_Data_Project#readme")

    st.subheader("Credits")
    st.write("Group 14 · Hugo España Ventura and Samuel Cerqueda de Oliveira")
    st.markdown(
        "- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) · Planetary Systems data\n"
        "- [NASA MAST](https://archive.stsci.edu/) · Kepler and TESS observations\n"
        "- [Lightkurve](https://docs.lightkurve.org/) and [Astropy](https://www.astropy.org/) · photometry and numerical analysis\n"
        "- [DuckDB](https://duckdb.org/), [Chroma](https://www.trychroma.com/), [LangChain](https://docs.langchain.com/), and [Ollama](https://ollama.com/) · data and model integration\n"
        "- [Streamlit](https://streamlit.io/) and [Plotly](https://plotly.com/python/) · interface and interactive figures"
    )
    if (ASSETS / "exoplanet.webp").is_file():
        st.caption("The Mission Control exoplanet illustration is AI-generated.")
