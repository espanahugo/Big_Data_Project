
from pathlib import Path
import pandas as pd

from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool

# Location of our NASA catalog
CATALOG = Path(__file__).resolve().parent / "data" / "nasa_planets.csv"

# 1. Define a tool that can access our database
@tool
def inspect_nasa_catalog() -> str:
    """Read the NASA exoplanet catalog and return its row count and column names."""

    if not CATALOG.exists():
        return f"File not found: {CATALOG}"

    df = pd.read_csv(CATALOG)

    return (
        f"Number of planets: {len(df)}. "
        f"Available columns: {', '.join(df.columns)}"
    )


# 2. Connect to Gemma
llm = ChatOllama(
    model="gemma4:e4b-it-q4_K_M",
    temperature=0,
    num_ctx=4096
)

# 3. Create a LangChain agent with our tool
agent = create_agent(
    model=llm,
    tools=[inspect_nasa_catalog],
    system_prompt=(
        "You are ExoLab AI, an astrophysics research assistant. "
        "Always use inspect_nasa_catalog for questions about "
        "the NASA dataset. Never invent catalog statistics."
    )
)

# 4. Ask about our real dataset
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "How many exoplanets are in our NASA dataset, and what properties are available?"
        }
    ]
})

# 5. Display tool execution and final response
for message in result["messages"]:
    if message.type == "tool":
        print("TOOL RESULT:", message.content)

print("\nGEMMA RESPONSE:")
print(result["messages"][-1].content)
