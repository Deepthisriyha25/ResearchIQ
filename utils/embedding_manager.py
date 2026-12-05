
from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model():

    model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-MiniLM-L3-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 4
        }
    )

    return model


def generate_embeddings(chunks):

    model = get_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.embed_documents(texts)

    return embeddings
