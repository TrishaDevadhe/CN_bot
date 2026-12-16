import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from sentence_transformers import CrossEncoder
from hybrid_retriever import HybridRetriever
from load_company_data import load_company_documents

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

QDRANT_PATH = Path(os.getenv("QDRANT_PATH", str(BASE_DIR / "qdrant_db")))
COLLECTION_NAME = "cloudnexus_company_data_v3"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().casefold()
if LLM_PROVIDER not in {"ollama", "groq"}:
    raise ValueError("LLM_PROVIDER must be either 'ollama' or 'groq'.")

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434",
).rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()
GROQ_BASE_URL = os.getenv(
    "GROQ_BASE_URL",
    "https://api.groq.com/openai/v1",
).rstrip("/")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
QUERY_EXPANSION_FORMAT = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 2,
        },
    },
    "required": ["queries"],
    "additionalProperties": False,
}


class LLMServiceError(RuntimeError):
    pass


# Keep the previous exception name available to existing imports.
OllamaServiceError = LLMServiceError


def _integer_setting(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error
    if parsed < 1:
        raise ValueError(f"{name} must be greater than zero.")
    return parsed


def _float_setting(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number.") from error


def _boolean_setting(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value.")


OLLAMA_TIMEOUT_SECONDS = _integer_setting("OLLAMA_TIMEOUT_SECONDS", 180)
GROQ_TIMEOUT_SECONDS = _integer_setting("GROQ_TIMEOUT_SECONDS", 60)


def _prompt_text(prompt_value):
    prompt_text = (
        prompt_value.to_string()
        if hasattr(prompt_value, "to_string")
        else prompt_value
    )
    if not isinstance(prompt_text, str):
        raise TypeError("LLM prompts must be strings or LangChain prompt values.")
    return prompt_text


def _invoke_ollama(prompt_text, response_format=None):
    if not OLLAMA_MODEL:
        raise ValueError("OLLAMA_MODEL must not be empty.")

    request_payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt_text}],
        "stream": False,
        "options": {"temperature": 0},
    }
    if response_format is not None:
        request_payload["format"] = response_format

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=request_payload,
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.Timeout as error:
        raise LLMServiceError(
            f"Ollama did not respond within {OLLAMA_TIMEOUT_SECONDS} seconds."
        ) from error
    except requests.ConnectionError as error:
        raise LLMServiceError(
            f"Unable to connect to Ollama at {OLLAMA_BASE_URL}. "
            "Make sure the Ollama application is running."
        ) from error
    except requests.HTTPError as error:
        if response.status_code == 404:
            raise LLMServiceError(
                f"Ollama model '{OLLAMA_MODEL}' is not installed. "
                f"Run 'ollama pull {OLLAMA_MODEL}' and retry."
            ) from error
        raise LLMServiceError(
            f"Ollama returned HTTP {response.status_code}."
        ) from error
    except requests.RequestException as error:
        raise LLMServiceError("The request to Ollama failed.") from error

    try:
        payload = response.json()
    except ValueError as error:
        raise LLMServiceError("Ollama returned invalid JSON.") from error

    message = payload.get("message") if isinstance(payload, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise LLMServiceError("Ollama returned an empty or invalid answer.")

    return AIMessage(content=content)


def _invoke_groq(prompt_text, json_mode=False):
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMServiceError(
            "GROQ_API_KEY is required when LLM_PROVIDER is set to 'groq'."
        )
    if not GROQ_MODEL:
        raise ValueError("GROQ_MODEL must not be empty.")

    request_payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0,
    }
    if json_mode:
        request_payload["response_format"] = {"type": "json_object"}

    try:
        response = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=request_payload,
            timeout=GROQ_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.Timeout as error:
        raise LLMServiceError(
            f"Groq did not respond within {GROQ_TIMEOUT_SECONDS} seconds."
        ) from error
    except requests.ConnectionError as error:
        raise LLMServiceError("Unable to connect to the Groq API.") from error
    except requests.HTTPError as error:
        if response.status_code == 401:
            message = "Groq rejected the API key; check GROQ_API_KEY."
        elif response.status_code == 429:
            message = (
                "Groq rate limit reached. Switch LLM_PROVIDER to 'ollama' "
                "or retry later."
            )
        elif response.status_code in {400, 404}:
            message = (
                f"Groq rejected model '{GROQ_MODEL}' "
                f"(HTTP {response.status_code}); check GROQ_MODEL."
            )
        else:
            message = f"Groq returned HTTP {response.status_code}."
        raise LLMServiceError(message) from error
    except requests.RequestException as error:
        raise LLMServiceError("The request to Groq failed.") from error

    try:
        payload = response.json()
    except ValueError as error:
        raise LLMServiceError("Groq returned invalid JSON.") from error

    choices = payload.get("choices") if isinstance(payload, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise LLMServiceError("Groq returned an empty or invalid answer.")

    return AIMessage(content=content)


def _invoke_llm(prompt_value):
    prompt_text = _prompt_text(prompt_value)
    if LLM_PROVIDER == "ollama":
        return _invoke_ollama(prompt_text)
    return _invoke_groq(prompt_text)


def _invoke_query_expansion_llm(prompt_value):
    prompt_text = _prompt_text(prompt_value)
    if LLM_PROVIDER == "ollama":
        return _invoke_ollama(
            prompt_text,
            response_format=QUERY_EXPANSION_FORMAT,
        )
    return _invoke_groq(prompt_text, json_mode=True)


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

documents = load_company_documents()
vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    path=str(QDRANT_PATH),
    collection_name=COLLECTION_NAME,
)
indexed_count = vector_store.client.count(
    collection_name=COLLECTION_NAME,
    exact=True,
).count
if indexed_count != len(documents):
    raise RuntimeError(
        f"The Qdrant index contains {indexed_count} chunks, but the current "
        f"corpus contains {len(documents)}. Rebuild it with "
        "'python scripts/create_vector_db.py' before starting the chatbot."
    )

llm = RunnableLambda(_invoke_llm)

query_expansion_prompt = ChatPromptTemplate.from_template("""
You create search queries for a retrieval system. Do not answer the question.
Use the candidate passages only to learn the dataset's terminology and field labels;
they may be irrelevant, so do not adopt unrelated facts or entities from them.
Preserve the user's intent, named entities, constraints, and requested information.
Return a JSON object containing up to two concise alternative search queries.
Use this JSON object shape: {{"queries":["alternate query 1","alternate query 2"]}}.
Return strings only, not markdown.
Do not add facts or answer content.

User question:
{question}

Candidate passages:
{context}
""")
query_expansion_llm = RunnableLambda(_invoke_query_expansion_llm)
query_expansion_chain = query_expansion_prompt | query_expansion_llm | StrOutputParser()


def expand_retrieval_query(question, candidate_documents):
    context = "\n\n".join(
        (
            f"[Source: {document.metadata.get('source', 'unknown')}; "
            f"Section: {document.metadata.get('section', 'unspecified')}]\n"
            f"{document.page_content[:500]}"
        )
        for document in candidate_documents
    )
    response = query_expansion_chain.invoke({
        "question": question,
        "context": context or "(No initial passages were retrieved.)",
    }).strip()
    if response.startswith("```"):
        response = response.split("\n", 1)[-1]
        if response.rstrip().endswith("```"):
            response = response.rstrip()[:-3].strip()

    try:
        queries = json.loads(response)
    except json.JSONDecodeError as error:
        raise ValueError(
            "LLM query expansion returned invalid JSON; expected a queries object."
        ) from error
    if isinstance(queries, dict):
        queries = queries.get("queries")
    if not isinstance(queries, list):
        raise ValueError("Query expansion must return an object with a queries array.")

    normalized_queries = []
    for item in queries:
        if isinstance(item, str):
            query = item
        elif isinstance(item, dict) and isinstance(item.get("query"), str):
            query = item["query"]
        else:
            raise ValueError(
                "Each expanded query must be a string or an object with a "
                "string 'query' value."
            )
        if query.strip():
            normalized_queries.append(query.strip())
    if any(len(query) > 500 for query in normalized_queries):
        raise ValueError("Expanded search queries must not exceed 500 characters.")
    return normalized_queries[:2]


reranker_model_name = os.getenv(
    "RAG_RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
).strip()
cross_encoder = (
    CrossEncoder(reranker_model_name, device="cpu")
    if reranker_model_name
    else None
)


def rerank_documents(question, document_texts):
    if cross_encoder is None:
        raise RuntimeError("The cross-encoder reranker is disabled.")
    scores = cross_encoder.predict(
        [(question, text) for text in document_texts],
        batch_size=16,
        show_progress_bar=False,
    )
    return [float(score) for score in scores]


retriever = HybridRetriever(
    vector_store=vector_store,
    embeddings=embeddings,
    documents=documents,
    top_k=_integer_setting("RAG_TOP_K", 10),
    enumerative_top_k=_integer_setting("RAG_ENUMERATIVE_TOP_K", 12),
    fetch_k=_integer_setting("RAG_FETCH_K", 30),
    rrf_k=_integer_setting("RAG_RRF_K", 60),
    feedback_documents=_integer_setting("RAG_FEEDBACK_DOCUMENTS", 4),
    feedback_weight=_float_setting("RAG_FEEDBACK_WEIGHT", 0.0),
    minimum_dense_score=_float_setting("RAG_MIN_DENSE_SCORE", 0.48),
    minimum_keyword_score=_float_setting("RAG_MIN_KEYWORD_SCORE", 0.05),
    minimum_keyword_coverage=_float_setting("RAG_MIN_KEYWORD_COVERAGE", 0.5),
    minimum_exact_keyword_coverage=_float_setting(
        "RAG_MIN_EXACT_KEYWORD_COVERAGE",
        0.9,
    ),
    minimum_relevance_score=_float_setting("RAG_MIN_RELEVANCE_SCORE", 0.0),
    minimum_reranker_score=_float_setting("RAG_MIN_RERANKER_SCORE", -1.0),
    reranker=rerank_documents if cross_encoder is not None else None,
    query_expander=(
        expand_retrieval_query
        if _boolean_setting("RAG_QUERY_EXPANSION_ENABLED", True)
        else None
    ),
    max_query_expansions=_integer_setting("RAG_MAX_QUERY_EXPANSIONS", 2),
    rerank_candidates=_integer_setting("RAG_RERANK_CANDIDATES", 30),
)

prompt = ChatPromptTemplate.from_template("""
You are CloudNexus's company assistant. Answer using only the supplied context.
- Do not use outside knowledge or invent details.
- Match the meaning of the question to the context even when the wording or field labels differ.
- For broad questions with multiple matching records, summarize the relevant distinct facts and make clear which record each fact belongs to.
- If the request is ambiguous, give the supported information available and ask a brief clarifying question when needed.
- Say "I could not find that information in the CloudNexus company data" only when the context contains no relevant evidence; for partial evidence, state what is available and what is missing.
- Use multiple context sections when needed, and avoid treating incidental word matches as a complete answer.
- Keep the answer focused and distinguish conflicting or uncertain source information.

Context:
{context}

User Question:
{question}

Answer:
""")

rag_chain = prompt | llm | StrOutputParser()


def ask_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    documents = retriever.invoke(question.strip())
    if not documents:
        return "I could not find relevant information about this in the CloudNexus company data."

    context = "\n\n".join(
        (
            f"[Source: {document.metadata.get('source', 'unknown')}; "
            f"Section: {document.metadata.get('section', 'unspecified')}]\n"
            f"{document.page_content}"
        )
        for document in documents
    )
    return rag_chain.invoke({
        "context": context,
        "question": question,
    })


if __name__ == "__main__":
    print("\n================================")
    print("     CLOUDNEXUS AI CHATBOT")
    print("================================")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit"]:
            print("Chatbot: Goodbye!")
            break
        if not question:
            continue
        try:
            print("\nChatbot:", ask_question(question), "\n")
        except Exception as error:
            print("\nError:", error, "\n")
