
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
BASE_DIR = Path(__file__).resolve().parent.parent

QDRANT_PATH = BASE_DIR / "qdrant_db"

COLLECTION_NAME = "cloudnexus_company_data"


def test_retrieval():

    # 1. Load embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # 2. Connect to existing Qdrant database
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        path=str(QDRANT_PATH),
        collection_name=COLLECTION_NAME
    )

    # 3. Ask a question
    question = "List all mandatory holidays for 2025."   
    print("\nQuestion:", question)

    # 4. Search for relevant documents
    results = vector_store.similarity_search_with_score(
        question,
        k=3
    )

    # 5. Display results
    print("\nRetrieved information:\n")

    for i, (document, score) in enumerate(results, start=1):

        print(f"--- Result {i} ---")
        print("Similarity score:", round(score, 4))
        print("Source:", document.metadata.get("source"))
        print("Content:", document.page_content)
        print()


if __name__ == "__main__":
    test_retrieval()
