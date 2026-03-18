import os
from dotenv import load_dotenv

# 1. Load environment variables
load_dotenv()

# 2. Read API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env file")

# 3. LLM setup
from langchain_google_genai import ChatGoogleGenerativeAI

def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=GEMINI_API_KEY,
        temperature=0.2,
    )

# 4. Main execution
def main():
    llm = get_llm()
    response = llm.invoke("Explain what RAG is in one sentence")
    print(response)

if __name__ == "__main__":
    main()