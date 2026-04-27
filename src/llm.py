import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def get_llm(temperature: float = 0):
    provider = os.getenv("LLM_PROVIDER", "google").lower()
    
    if provider == "openai":
        return ChatOpenAI(
            model="gpt-4o",
            temperature=temperature
        )
    elif provider == "google":
        return ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=temperature
        )
    else:
        # Default or fallback
        return ChatOpenAI(model="gpt-4o", temperature=temperature)
