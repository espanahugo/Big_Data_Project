
from langchain_ollama import ChatOllama

# Connect LangChain to Gemma 4 running through Ollama
llm = ChatOllama(
    model="gemma4:e4b-it-q4_K_M",
    temperature=0,
    num_ctx=4096
)

# Send a question to the model
response = llm.invoke(
    "what day is today"
)

# Display Gemma's answer
print(response.content)
