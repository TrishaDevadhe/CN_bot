from pathlib import Path
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from uuid import uuid4
import uuid
from langchain_core.documents import Document
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, VectorParams
from langchain_qdrant import QdrantVectorStore
import json
from rag_chatbot import LLMServiceError, vector_store, embeddings, llm
from qdrant_client.models import VectorParams, Distance
from langchain_qdrant import QdrantVectorStore

COLLECTION_NAME = "uploaded_documents"
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

def store_document(text, filename):

    # Generate a unique ID for this document
    document_id = str(uuid.uuid4())

    # Split document into chunks
    chunks = split_text(text)

    # Convert chunks into LangChain documents
    documents = []

    for index, chunk in enumerate(chunks):
        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index
                }
            )
        )

    # Store chunks in Qdrant
    document_store = get_document_vector_store()
    document_store.add_documents(documents)

    return {
        "document_id": document_id,
        "filename": filename,
        "total_chunks": len(chunks),
        "status": "Uploaded successfully"
    }
def get_embedding_model():
    global embeddings

    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

    return embeddings
def generate_embeddings(chunks):
    """
    Convert document chunks into numerical vectors.
    """

    model = get_embedding_model()

    vectors = model.embed_documents(chunks)

    return vectors
def extract_text(file_path):
    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(str(file_path))
        text = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    elif extension == ".docx":
        document = Document(str(file_path))
        text = "\n".join(
            paragraph.text for paragraph in document.paragraphs
        )

    elif extension == ".txt":
        text = file_path.read_text(encoding="utf-8")
    elif extension == ".json":
        raw_text = file_path.read_text(encoding="utf-8")

        try:
            # Standard JSON
            data = json.loads(raw_text)

        except json.JSONDecodeError:
            # JSON Lines format
            data = []

            for line in raw_text.splitlines():
                if line.strip():
                    data.append(json.loads(line))

        text = json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        )

    else:
        raise ValueError("Unsupported file format.")

    if not text.strip():
        raise ValueError("No readable text found in the document.")

    return text

def get_document_vector_store():

    # Get the existing Qdrant client
    client = vector_store.client

    # Get the Hugging Face embedding model
    embedding_model = get_embedding_model()

    # Create a separate collection if it doesn't exist
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE
            )
        )

    # Connect to the uploaded documents collection
    document_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model
    )

    return document_store

class DocumentNotFoundError(LookupError):
    pass

class DocumentRetrievalError(RuntimeError):
    pass

class DocumentAnswerError(RuntimeError):
    pass


def ask_document(question, document_id):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    try:
        document_id = str(uuid.UUID(document_id))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("Invalid document ID.") from error

    document_filter = Filter(
        must=[
            FieldCondition(
                key="metadata.document_id",
                match=MatchValue(value=document_id)
            )
        ]
    )

    try:
        document_store = get_document_vector_store()
        points, _ = vector_store.client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=document_filter,
            limit=1,
            with_payload=False,
            with_vectors=False
        )
    except Exception as error:
        raise DocumentRetrievalError(
            "Unable to search the uploaded documents."
        ) from error

    if not points:
        raise DocumentNotFoundError("Document not found.")

    try:
        documents = document_store.similarity_search(
            question,
            k=4,
            filter=document_filter
        )
    except Exception as error:
        raise DocumentRetrievalError(
            "Unable to retrieve document content. Check the embedding model and Qdrant."
        ) from error

    if not documents:
        raise DocumentNotFoundError(
            "No relevant chunks were found for this document."
        )

    context = "\n\n".join(document.page_content for document in documents)
    prompt = f"""Answer the question using ONLY the uploaded document context below.
Do not use outside knowledge. If the context does not contain the answer, say:
"The uploaded document does not contain that information."

Document context:
{context}

Question: {question}

Answer:"""

    try:
        answer = llm.invoke(prompt).content
    except LLMServiceError as error:
        raise DocumentAnswerError(str(error)) from error
    except Exception as error:
        raise DocumentAnswerError(
            "The configured LLM provider could not generate an answer."
        ) from error

    if not isinstance(answer, str) or not answer.strip():
        raise DocumentAnswerError("The configured LLM returned an empty answer.")

    return answer.strip()

def store_document_chunks(chunks, filename):
    """
    Generate embeddings and store document chunks in Qdrant.
    """

    document_store = get_document_vector_store()

    document_id = str(uuid4())

    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": index
        }
        for index in range(len(chunks))
    ]

    document_store.add_texts(
        texts=chunks,
        metadatas=metadatas
    )

    return {
        "document_id": document_id,
        "filename": filename,
        "total_chunks": len(chunks),
        "message": "Document stored successfully."
    }

from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_text(text)

    return chunks