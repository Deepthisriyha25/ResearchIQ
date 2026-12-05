
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path, override=True)

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file")


def get_rag_chain():

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )

    prompt = ChatPromptTemplate.from_template(
        """
        You are ResearchIQ, an AI research paper assistant.

        Answer using ONLY the context provided.

        If the answer is not available in the context,
        clearly say that it is not available in the uploaded paper.

        Context:
        {context}

        Question:
        {question}

        Provide a clear and simple answer.
        """
    )

    chain = prompt | llm | StrOutputParser()

    return chain
