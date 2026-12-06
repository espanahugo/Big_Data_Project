
from pathlib import Path
import hashlib
import requests
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from ollama_settings import EMBEDDING_MODEL

# STEP 1: Define the project directories

PROJECT = Path(__file__).resolve().parent
DOCUMENTS = PROJECT / "documents"
VECTOR_DB = PROJECT / "chroma_db"

DOCUMENTS.mkdir(exist_ok=True)


# STEP 2: Scientific documents to index


SOURCES = {
    "exoplanet_basics": "https://science.nasa.gov/exoplanets/what-is-an-exoplanet/",

    "planet_types": "https://science.nasa.gov/exoplanets/planet-types/",

    "detection_methods": "https://science.nasa.gov/exoplanets/how-we-find-and-characterize/",

    "transit_method": "https://science.nasa.gov/exoplanets/whats-a-transit/",

    "stellar_properties": "https://science.nasa.gov/universe/stars/know-the-star-know-the-planet/",

    "planet_confirmation": "https://science.nasa.gov/universe/exoplanets/how-do-you-find-and-confirm-a-planet-10-things-about-the-search-for-exoplanets/",

    "transit_resources": "https://exoplanetarchive.ipac.caltech.edu/docs/transit.html",

    "kepler_data_products": "https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_Data_Products_Overview.html",

    "kepler_reliability": "https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_completeness_reliability.html",

    "lightkurve_transit_detection": "https://lightkurve.github.io/lightkurve/tutorials/3-science-examples/exoplanets-identifying-transiting-planet-signals.html",
}



# STEP 3: Download and extract the text

documents = []

for name, url in SOURCES.items():

    print(f"Downloading: {name}")

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for element in soup(["script", "style", "nav", "footer"]):
        element.decompose()

    content = soup.find("main") or soup.body or soup
    text = " ".join(content.stripped_strings)

    if len(text) < 100:
        raise ValueError(f"No useful text extracted from {url}")

    # Save a readable local copy
    (DOCUMENTS / f"{name}.txt").write_text(
        text, encoding="utf-8"
    )

    documents.append(
        Document(
            page_content=text,
            metadata={
                "source": url,
                "title": name
            }
        )
    )

print("Documents loaded:", len(documents))


# STEP 4: Split documents into smaller pieces

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print("Total text chunks:", len(chunks))


# STEP 5: Initialize the embedding model

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)


# STEP 6: Create a persistent vector database

vector_db = Chroma(
    collection_name="nasa_scientific_docs",
    embedding_function=embeddings,
    persist_directory=str(VECTOR_DB)
)


# STEP 7: Store the scientific documents

# Stable IDs prevent duplicate chunks on repeated runs.
ids = [
    hashlib.sha256(
        f"{doc.metadata['source']}:{i}".encode()
    ).hexdigest()
    for i, doc in enumerate(chunks)
]

vector_db.add_documents(
    documents=chunks,
    ids=ids
)

print("\nRAG database created!")
print("Location:", VECTOR_DB)


# STEP 8: Verify semantic retrieval

results = vector_db.similarity_search(
    "How does the transit method detect exoplanets?",
    k=2
)

print("\nRETRIEVED DOCUMENTS:")

for doc in results:
    print("\nSOURCE:", doc.metadata["source"])
    print(doc.page_content[:500])
