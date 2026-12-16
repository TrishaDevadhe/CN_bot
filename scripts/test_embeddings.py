
from langchain_huggingface import HuggingFaceEmbeddings

# Load the embedding model locally
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# Sample company-related sentences
texts = [
    "What are the working hours at CloudNexus?",
    "When should employees report to the office?",
    "What technologies are used by the company?"
]

# Convert text into vectors
vectors = embeddings.embed_documents(texts)

print("Embedding test successful!")
print("Number of sentences:", len(vectors))
print("Vector dimensions:", len(vectors[0]))
print("First vector preview:", vectors[0][:5])

# Compare the meaning of two sentences
query_vector = embeddings.embed_query(
    "What time does the office start?"
)

print("Query vector dimensions:", len(query_vector))
