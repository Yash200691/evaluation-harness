from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from src.agent_eval.agent.tools import shopping_tools

load_dotenv()

def create_llm():
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("MODEL_NAME_A", "openai/gpt-oss-120b")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in your .env file."
        )

    return ChatGroq(api_key=api_key, model=model_name)

def bind_agent_tools(llm, shopping_tools):
    llm_with_tools = llm.bind_tools(shopping_tools)
    return llm_with_tools
