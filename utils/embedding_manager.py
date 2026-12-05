
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


def get_embedding_model():

    model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    return model


def generate_embeddings(chunks):

    model = get_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.embed_documents(texts)

    return embeddings
