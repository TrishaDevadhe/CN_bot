
import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from load_company_data import load_company_documents


BASE_DIR = Path(__file__).resolve().parent.parent

QDRANT_PATH = Path(os.getenv("QDRANT_PATH", str(BASE_DIR / "qdrant_db")))
COLLECTION_NAME = "cloudnexus_company_data_v3"


def create_vector_database():

    # 1. Load normalized, source-aware chunks
    documents = load_company_documents()
    if not documents:
        raise ValueError("No company documents were loaded; refusing to build an empty index.")
    print("Chunks loaded:", len(documents))

    # 2. Initialize the existing Hugging Face embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # 3. Rebuild only the versioned company collection.
    ids = [
        str(uuid5(
            NAMESPACE_URL,
            f"cloudnexus:{document.metadata['source']}:"
            f"{document.metadata.get('section', '')}:"
            f"{document.page_content}"
        ))
        for document in documents
    ]
    vector_store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        path=str(QDRANT_PATH),
        collection_name=COLLECTION_NAME,
        ids=ids,
        force_recreate=True,
    )

    stored_count = vector_store.client.count(
        collection_name=COLLECTION_NAME,
        exact=True,
    ).count
    if stored_count != len(documents):
        vector_store.client.close()
        raise RuntimeError(
            f"Qdrant stored {stored_count} chunks, but {len(documents)} were "
            "loaded. The new index is incomplete."
        )

    print("\nVector database created successfully!")
    print("Database location:", QDRANT_PATH)
    print("Collection:", COLLECTION_NAME)
    print("Total chunks stored:", stored_count)
    return vector_store


if __name__ == "__main__":
    create_vector_database()
