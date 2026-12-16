from pathlib import Path
import sys
import shutil
import uuid
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "scripts"))
from rag_chatbot import LLMServiceError, ask_question
from scripts.document_chatbot import (
    DocumentAnswerError,
    DocumentNotFoundError,
    DocumentRetrievalError,
    ask_document,
    extract_text,
    store_document,
    UPLOAD_DIR,
)

app = FastAPI(
    title="CloudNexus AI Chatbot API",
    description="Company assistant powered by LangChain, Qdrant and a configurable LLM.",
    version="1.0.0"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Request schema
class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Enter your question about CloudNexus."
    )
# Response schema
class ChatResponse(BaseModel):
    question: str
    answer: str
    status: str

class DocumentQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_id: str = Field(..., min_length=1)

class DocumentQuestionResponse(BaseModel):
    question: str
    document_id: str
    answer: str
    status: str
@app.get("/")
def home():
    return {
        "message": "CloudNexus AI Chatbot API is running",
        "docs": "/docs"
    } 
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "CloudNexus AI Chatbot"
    }
@app.post("/chat", response_model=ChatResponse)
@app.post("/ask", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        answer = ask_question(request.question)
        return ChatResponse(
            question=request.question,
            answer=answer,
            status="success"
        )
    except Exception as error:
        if isinstance(error, LLMServiceError):
            raise HTTPException(status_code=503, detail=str(error)) from error
        raise HTTPException(
            status_code=500,
            detail="Unable to process your question. Please try again."
        ) from error

@app.post("/ask-document", response_model=DocumentQuestionResponse)
def ask_document_endpoint(request: DocumentQuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    if not request.document_id.strip():
        raise HTTPException(status_code=400, detail="Document ID must not be empty.")
    try:
        answer = ask_document(request.question, request.document_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DocumentRetrievalError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except DocumentAnswerError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return DocumentQuestionResponse(
        question=request.question,
        document_id=request.document_id,
        answer=answer,
        status="success"
    )

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    allowed_extensions = [".pdf", ".docx", ".txt", ".json"]

    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is missing.")

    extension = Path(file.filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX, TXT and JSON files are supported."
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    saved_filename = f"{uuid.uuid4()}{extension}"
    file_path = UPLOAD_DIR / saved_filename

    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        text = extract_text(file_path)

        result = store_document(text, file.filename)

        return {
            "message": "Document uploaded successfully",
            **result
        }

    except ValueError as e:
        if file_path.exists():
            file_path.unlink()

        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        import traceback

        traceback.print_exc()

        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
    finally:
        await file.close()