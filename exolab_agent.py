
from pathlib import Path
import time
import json
import re

import pandas as pd

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

from database import (
    fetch_planet_by_name,
    get_catalog_summary,
    get_top_dense_planets,
    get_planet_density,
)

from lightcurves import retrieve_light_curve
from ollama_settings import EMBEDDING_MODEL, GEMMA_MODEL
from transit_analysis import analyze_transits

from transit_validation import (
    validate_transit_predictions as run_transit_validation,
)

from candidate_characterization import characterize_candidate


# ==========================================
# STEP 1: LOCATE PROJECT FILES
# ==========================================

PROJECT = Path(__file__).resolve().parent

CATALOG = PROJECT / "data" / "nasa_planets.csv"
VECTOR_DB = PROJECT / "chroma_db"

if not CATALOG.is_file():
    raise FileNotFoundError(
        f"Missing {CATALOG}. "
        "Run download_catalog.py first."
    )

if not VECTOR_DB.is_dir():
    raise FileNotFoundError(
        f"Missing {VECTOR_DB}. "
        "Run build_rag.py first."
    )


# ==========================================
# STEP 2: CONNECT TO OUR RAG DATABASE
# ==========================================

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    client_kwargs={"timeout": 180},
)

vector_db = Chroma(
    collection_name="nasa_scientific_docs",
    embedding_function=embeddings,
    persist_directory=str(VECTOR_DB),
)


# ==========================================
# STEP 3: HELPER FUNCTIONS
# ==========================================

def find_planet(
    df: pd.DataFrame,
    planet_name: str,
) -> pd.DataFrame:
    """Find a planet by name, ignoring capitalization."""

    names = (
        df["pl_name"]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    return df.loc[
        names == planet_name.strip().casefold()
    ]


# ==========================================
# STEP 4: DEFINE AGENT TOOLS
# ==========================================

# TOOL 1: INSPECT NASA CATALOG

@tool
def inspect_nasa_catalog() -> str:
    """Inspect the NASA exoplanet catalog.

    Reports total and unique planet counts,
    missing orbital periods, and missing masses.
    """

    summary = get_catalog_summary()

    return (
        f"Total planets: {summary['total_planets']}\n"
        f"Unique planets: {summary['unique_planets']}\n"
        f"Missing orbital periods: "
        f"{summary['missing_orbital_periods']}\n"
        f"Missing masses: {summary['missing_masses']}"
    )


# TOOL 2: LOOK UP A PLANET

@tool
def get_planet_by_name(
    planet_name: str,
) -> str:
    """Retrieve measured properties of a named exoplanet
    from the local NASA Exoplanet Archive catalog.
    """

    df = fetch_planet_by_name(planet_name)

    if df.empty:
        return f"Planet '{planet_name}' not found."

    return df.to_string(index=False)


# TOOL 3: CALCULATE PLANET DENSITY

@tool
def calculate_planet_density(
    planet_name: str,
) -> str:
    """Calculate planetary mean density using NASA
    mass and radius measurements.

    Only reports calculated density when mass
    provenance is 'Mass', rather than a value
    inferred from an empirical mass-radius relation.
    """

    planet = get_planet_density(planet_name)

    if planet is None:
        return (
            f"Planet '{planet_name}' not found."
        )

    if planet["density_g_cm3"] is None:
        return (
            f"Cannot calculate a reliable density for "
            f"{planet['planet']} from the available data. "
            f"Mass provenance: "
            f"{planet['mass_provenance']}. "
            f"Mass: {planet['mass_earth']} Earth masses. "
            f"Radius: {planet['radius_earth']} Earth radii."
        )

    return (
        f"Planet: {planet['planet']}\n"
        f"Mass: {planet['mass_earth']} Earth masses\n"
        f"Radius: {planet['radius_earth']} Earth radii\n"
        f"Mass provenance: {planet['mass_provenance']}\n"
        f"Estimated mean density: "
        f"{planet['density_g_cm3']} g/cm³"
    )


# TOOL 4: RANK PLANETS BY DENSITY

@tool
def rank_planets_by_density(
    top_n: int = 10,
) -> str:
    """Rank NASA catalog planets by estimated
    mean density, from highest to lowest.

    Results may include uncertain or physically
    implausible values.
    """

    if not 1 <= top_n <= 100:
        return (
            "Please request between 1 and 100 planets."
        )

    planets = get_top_dense_planets(
        limit=top_n
    )

    if not planets:
        return (
            "No planets with valid mass and "
            "radius measurements found."
        )

    lines = []

    for i, planet in enumerate(
        planets,
        start=1,
    ):
        lines.append(
            f"{i}. {planet['planet']}: "
            f"Mass = {planet['mass_earth']} Earth masses, "
            f"Radius = {planet['radius_earth']} Earth radii, "
            f"Density = {planet['density_g_cm3']} g/cm³"
        )

    return "\n".join(lines)


# TOOL 5: SEARCH SCIENTIFIC DOCUMENTATION

@tool(response_format="content_and_artifact")
def search_nasa_documentation(
    query: str,
) -> tuple[str, list[str]]:
    """Search indexed scientific documentation
    for explanations of exoplanets, planetary
    properties, and detection methods.

    Use this tool for scientific questions
    that require source-grounded explanations.
    """

    results = vector_db.similarity_search(
        query,
        k=3,
    )

    if not results:
        return (
            "No relevant scientific documentation found.",
            [],
        )

    passages = []
    urls = []

    for i, doc in enumerate(
        results,
        start=1,
    ):
        url = doc.metadata.get("source", "unknown")
        urls.append(url)
        passages.append(
            f"[Source {i}]\n"
            f"URL: {url}\n"
            f"Text: {doc.page_content}"
        )

    return "\n\n".join(passages), urls


# TOOL 6: DOWNLOAD NASA LIGHT CURVES

@tool
def download_nasa_light_curve(
    target: str,
    mission: str = "Kepler",
    segment: str | int | None = None,
) -> str:
    """Download a stellar light curve from NASA MAST.

    Use for retrieving Kepler or TESS observations.

    target: Star name, e.g. "Kepler-10".
    mission: "Kepler" or "TESS".
    segment: Kepler quarter or TESS sector.
             Accepts 2, "2", "Quarter 2",
             "Q2", "Sector 2", etc.

    Never change the requested observing segment
    if retrieval fails.
    """

    try:
        if segment is not None:
            if isinstance(segment, str):
                match = re.fullmatch(
                    r"(?:quarter|sector|q|s)?\s*(\d+)",
                    segment.strip(),
                    flags=re.IGNORECASE,
                )

                if match is None:
                    return (
                        f"Invalid observing segment: {segment}. "
                        "Specify a number such as 2 "
                        "or 'Quarter 2'."
                    )

                segment = int(match.group(1))

            if segment < 0:
                return (
                    "Observing segment cannot be negative."
                )

        result = retrieve_light_curve(
            target=target,
            mission=mission,
            segment=segment,
        )

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as error:
        return (
            f"Light-curve retrieval failed: "
            f"{type(error).__name__}: {error}. "
            "Do not substitute another observing segment "
            "without asking the user."
        )


# TOOL 7: ANALYZE NASA TRANSITS USING BLS

@tool
def analyze_transits_bls(
    target: str,
    mission: str = "Kepler",
    segment: str | int | None = None,
    min_period_days: float = 0.4,
    max_period_days: float = 20.0,
) -> str:
    """Search a locally stored Kepler or TESS light curve
    for periodic planetary transit candidates using
    Box Least Squares (BLS).

    Use this tool for previously downloaded NASA data.

    The light curve must already have been downloaded
    using download_nasa_light_curve.

    target: Host star name.
    mission: "Kepler" or "TESS".
    segment: Quarter or sector.
    min_period_days: Minimum trial orbital period.
    max_period_days: Maximum trial orbital period.

    BLS produces candidate signals, not confirmed planets.
    """

    try:
        result = analyze_transits(
            target=target,
            mission=mission,
            segment=segment,
            min_period_days=min_period_days,
            max_period_days=max_period_days,
        )

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as error:
        return (
            f"BLS analysis failed: "
            f"{type(error).__name__}: {error}"
        )


# TOOL 8: VALIDATE TRANSIT PREDICTIONS

@tool
def validate_transit_predictions(
    target: str,
    mission: str = "Kepler",
    segment: str | int | None = None,
    train_fraction: float = 0.6,
    min_period_days: float = 0.4,
    max_period_days: float = 20.0,
) -> str:
    """Validate predicted transits using held-out NASA observations.

    Use when asked whether a detected transit
    signal predicts future observations.

    The tool splits a stored light curve chronologically.
    It estimates transit parameters using training data
    and evaluates those parameters on held-out data.

    The light curve must already exist locally.

    target: Host star name.
    mission: "Kepler" or "TESS".
    segment: Observing quarter or sector.
    train_fraction: Fraction used for fitting BLS.
    min_period_days: Minimum trial orbital period.
    max_period_days: Maximum trial orbital period.
    """

    try:
        result = run_transit_validation(
            target=target,
            mission=mission,
            segment=segment,
            train_fraction=train_fraction,
            min_period_days=min_period_days,
            max_period_days=max_period_days,
        )

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as error:
        return (
            f"Transit validation failed: "
            f"{type(error).__name__}: {error}"
        )


# TOOL 9: CHARACTERIZE UNKNOWN LIGHT CURVES

@tool
def characterize_unknown_light_curve(
    file_name: str,
    stellar_radius_solar: float | None = None,
    stellar_mass_solar: float | None = None,
    min_period_days: float = 0.4,
    max_period_days: float = 20.0,
    time_unit: str = "days",
) -> str:
    """Analyze a user's own telescope light curve
    for possible planetary transits.

    Use when a user provides a local CSV, Parquet,
    or compatible FITS file and asks whether an
    unknown star might host an exoplanet.

    The target does NOT have to exist in NASA's catalog.

    Input files must be inside:
      data/user_observations/
      data/lightcurves/

    A PNG screenshot is not sufficient.

    The software selects preprocessing automatically.
    Do not ask the user to specify detrending.

    Can estimate:
      Orbital period
      Transit epoch
      Transit duration
      Transit depth
      Planet-to-star radius ratio
      Approximate planet radius if stellar radius is known
      Approximate orbital distance if stellar mass is known

    Cannot determine from a light curve alone:
      Planet mass
      Planet confirmation
      Calibrated probability of planetary origin
    """

    try:
        result = characterize_candidate(
            file_name=file_name,
            stellar_radius_solar=stellar_radius_solar,
            stellar_mass_solar=stellar_mass_solar,
            min_period_days=min_period_days,
            max_period_days=max_period_days,
            time_unit=time_unit,
        )

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as error:
        return (
            f"Candidate characterization failed: "
            f"{type(error).__name__}: {error}"
        )


# ==========================================
# STEP 5: CONNECT TO LOCAL GEMMA
# ==========================================

def _gemma(**options):
    return ChatOllama(
        model=GEMMA_MODEL,
        temperature=0,
        num_ctx=4096,
        **options,
    )


llm = _gemma()


# ==========================================
# STEP 6: CREATE AGENT
# ==========================================

tools = [
    inspect_nasa_catalog,
    get_planet_by_name,
    calculate_planet_density,
    rank_planets_by_density,
    search_nasa_documentation,
    download_nasa_light_curve,
    analyze_transits_bls,
    validate_transit_predictions,
    characterize_unknown_light_curve,
]

SYSTEM_PROMPT = (
    "You are ExoLab AI, a scientific research "
    "assistant specialized in exoplanets. "

    "{observation_instructions}"

    "Treat detected transit signals as "
    "planetary candidates, not confirmed planets. "

    "Never interpret BLS signal-to-noise ratio "
    "as a probability that a planet exists. "

    "Do not invent planetary mass, "
    "false-positive probability, or confirmation. "

    "Use catalog tools for actual measurements "
    "and structured numerical analysis. "

    "Use search_nasa_documentation for "
    "scientific explanations. "

    "Cite retrieved documentation URLs. "

    "Use multiple tools when necessary. "

    "Never invent scientific measurements "
    "or missing values. "

    "Clearly distinguish measured values, "
    "calculated estimates, and assumptions. "

    "Warn when density values may be unreliable. "

    "The local NASA catalog may not contain "
    "the latest measurements."
)

LOCAL_OBSERVATION_INSTRUCTIONS = (
    "You have access to NASA catalog tools, "
    "scientific documentation through RAG, "
    "and tools for analyzing user-provided "
    "telescope observations. "

    "When a user asks to analyze a local CSV, "
    "Parquet, or FITS light curve, use "
    "characterize_unknown_light_curve. "
    "This works even if the star or planet "
    "does not exist in the NASA catalog. "

    "Never assume that a user-provided "
    "observation must refer to a known planet. "

    "Do not ask users to choose normalization, "
    "flattening, or detrending. "
    "The characterization tool automatically "
    "selects preprocessing. "
)

WEB_OBSERVATION_INSTRUCTIONS = (
    "You have access to NASA catalog tools, scientific documentation through RAG, "
    "and tools for analyzing NASA observations. "
    "Direct users who want to analyze their own light curves to the Transit Laboratory. "
    "Use markdown, explicit scientific units, and LaTeX with $ or $$ delimiters. "
    "Only cite URLs returned by the scientific-document retrieval tool. "
)


def create_research_agent(*, web=False, middleware=()):
    """Use the CLI research tools or the version for web visitors."""
    selected_tools = tools
    model = llm
    instructions = LOCAL_OBSERVATION_INSTRUCTIONS
    if web:
        # A browser prompt may not authorize access to a file on the server.
        selected_tools = [entry for entry in tools if entry is not characterize_unknown_light_curve]
        model = _gemma(client_kwargs={"timeout": 180})
        instructions = WEB_OBSERVATION_INSTRUCTIONS

    return create_agent(
        model=model,
        tools=selected_tools,
        middleware=middleware,
        system_prompt=SYSTEM_PROMPT.format(observation_instructions=instructions),
    )


agent = create_research_agent()


# ==========================================
# STEP 7: INTERACTIVE CHAT INTERFACE
# ==========================================

def main():
    print("\n====================================")
    print("           EXOLAB AI")
    print("      NASA + GEMMA + RAG")
    print("====================================")

    print("\nAsk a scientific question.")
    print("Type 'exit' to quit.\n")
    print("Each question starts a fresh agent run.\n")

    while True:
        try:
            question = input("You: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting ExoLab AI.")
            break

        if question.lower() in ["exit", "quit"]:
            print("Exiting ExoLab AI.")
            break

        if not question:
            continue

        start_time = time.perf_counter()

        try:
            result = agent.invoke({
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            })

            # Record tools actually executed.
            used_tools = []

            for message in result["messages"]:
                if message.type == "tool":
                    used_tools.append(
                        message.name
                    )

            print("\nTOOLS USED:")

            if used_tools:
                for name in used_tools:
                    print("-", name)
            else:
                print("No tools called.")

            # Display the model's final response.
            print("\nEXOLAB AI RESPONSE:\n")

            print(
                result["messages"][-1].content
            )

            elapsed = (
                time.perf_counter() - start_time
            )

            print(
                f"\nResponse time: {elapsed:.2f} seconds"
            )

            print("\n--------------------------------\n")

        except Exception as error:
            print(
                f"\nError: "
                f"{type(error).__name__}: {error}"
            )


# ==========================================
# STEP 8: START THE APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
