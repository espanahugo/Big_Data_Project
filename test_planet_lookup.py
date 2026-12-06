
from pathlib import Path
import pandas as pd

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.agents import create_agent
from langchain.tools import tool


# STEP 1: Locate our files

PROJECT = Path(__file__).resolve().parent
CATALOG = PROJECT / "data" / "nasa_planets.csv"
VECTOR_DB = PROJECT / "chroma_db"


# STEP 2: Connect to our existing RAG database

embeddings = OllamaEmbeddings(model="all-minilm")

vector_db = Chroma(
    collection_name="nasa_scientific_docs",
    embedding_function=embeddings,
    persist_directory=str(VECTOR_DB)
)


# STEP 3: Tool for retrieving planetary data

@tool
def get_planet_by_name(planet_name: str) -> str:
    """Retrieve an exoplanet's measured properties
    from the local NASA catalog."""

    if not CATALOG.exists():
        return "NASA catalog not found."

    df = pd.read_csv(CATALOG)

    matches = df[
        df["pl_name"].str.casefold()
        == planet_name.strip().casefold()
    ]

    if matches.empty:
        return f"Planet '{planet_name}' not found."

    columns = [
        "pl_name",
        "pl_rade",
        "pl_bmasse",
        "pl_bmassprov",
        "pl_orbper",
        "pl_orbsmax",
        "discoverymethod"
    ]

    planet = matches.iloc[0][columns]

    return (
        planet.to_json()
        + "\nRadius: Earth radii"
        + "\nMass parameter: Earth masses"
        + "\nMass provenance: see pl_bmassprov"
        + "\nOrbital period: days"
        + "\nSemi-major axis: AU"
        + "\nMissing measurements are null."
    )


# STEP 4: Tool for retrieving scientific documents

@tool
def search_nasa_documentation(query: str) -> str:
    """Search indexed NASA scientific documentation
    for explanations of exoplanets and detection methods."""

    results = vector_db.similarity_search(
        query,
        k=3
    )

    if not results:
        return "No relevant documentation found."

    passages = []

    for i, doc in enumerate(results, start=1):
        passages.append(
            f"[Source {i}]\n"
            f"URL: {doc.metadata['source']}\n"
            f"Text: {doc.page_content}"
        )

    return "\n\n".join(passages)


# STEP 5: Connect to Gemma

llm = ChatOllama(
    model="gemma4:e4b-it-q4_K_M",
    temperature=0,
    num_ctx=4096
)


# STEP 6: Create our agent with BOTH tools

agent = create_agent(
    model=llm,
    tools=[
        get_planet_by_name,
        search_nasa_documentation
    ],
    system_prompt=(
        "You are ExoLab AI, a scientific astrophysics assistant. "
        "Use get_planet_by_name for planetary measurements. "
        "Use search_nasa_documentation for scientific explanations. "
        "Use both tools when a question requires both. "
        "Cite the NASA URLs provided by retrieval. "
        "Never invent measurements or scientific sources. "
        "Distinguish measured data from interpretation."
    )
)


# STEP 7: Ask a question requiring both tools

question = (
    "Find Kepler-22 b in our NASA catalog "
    "and report its orbital period. "
    "Then explain how the transit method works "
    "using NASA scientific documentation. "
    "Cite the source of your explanation."
)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": question
        }
    ]
})


# STEP 8: Display tool execution and final answer

for message in result["messages"]:
    if message.type == "tool":
        print("\nTOOL USED:", message.name)
        print("RESULT:", message.content)

print("\nEXOLAB AI RESPONSE:")
print(result["messages"][-1].content)
