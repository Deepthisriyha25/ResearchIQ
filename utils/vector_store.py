

import uuid

from langchain_chroma import Chroma
from utils.embedding_manager import get_embedding_model


def create_vector_store(chunks):

    embedding_model = get_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    metadatas = [
        {
            "page_number": chunk["page_number"],
            "source": chunk["source"]
        }
        for chunk in chunks
    ]

    ids = [
        str(uuid.uuid4())
        for _ in chunks
    ]

    vector_store = Chroma.from_texts(
        texts=texts,
        embedding=embedding_model,
        metadatas=metadatas,
        ids=ids,
        collection_name=f"research_papers_{uuid.uuid4().hex[:12]}",
        persist_directory="vectorstore"
    )

    return vector_store
