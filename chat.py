import os
from dotenv import load_dotenv
load_dotenv() ## This reads the .env file and loads the environment variables into the system environment

# For the switch of models to be easier, we use the langchain_core.messages module to import the message classes
# SystemMessage for instructions, HumanMessage for user input, and AIMessage for model output
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

BACKEND =  os.getenv("BACKEND", "ollama")  # Default to "ollama" if not set

# GetLLM function returns the appropriate LLM class based on the BACKEND environment variable
def GetLLM():
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model = "qwen2.5:3b",
        temperature = 0.7,
        max_tokens = 2000
    )
llm = GetLLM()  # Initialize the LLM instance
# SYSTEM to set the context for the model, and USER to get the input from the user
SYSTEM = "You are a helpful assistant. Keep answers concise."
history = []
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the chat. Goodbye!")
        break
    history.append(HumanMessage(content=user_input))
    print("AI: ", end="", flush=True)
    response = None
    for chunk in llm.stream([SystemMessage(content = SYSTEM)]+[HumanMessage(content=user_input)]):
        print(chunk.content, end="", flush=True)
        response = chunk if response is None else response + chunk
    history.append(AIMessage(content=response.content))
    print(f"\n[usage: {response.usage_metadata}]")
