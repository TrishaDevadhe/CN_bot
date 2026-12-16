# LLM provider configuration

Company RAG, query expansion, and uploaded-document answers share the same
LangChain model runnable. Select its provider in the project-root `.env` file:

```dotenv
LLM_PROVIDER=ollama
```

Ollama is the default, so the chatbot can answer locally without sending prompts
to Groq or requiring a Groq API key. To use Groq instead, set:

```dotenv
LLM_PROVIDER=groq
GROQ_MODEL=llama-3.3-70b-versatile
```

Groq mode reads the existing `GROQ_API_KEY` from `.env`; keep the key private.
If Groq rejects the configured model, set `GROQ_MODEL` to a model available to
your Groq account. Switching providers takes effect after restarting the backend.

## Ollama model and service

The configured model is `llama3.2:latest`, and it is already installed on this PC.
Confirm the local service and model with:

```powershell
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

Ollama's Windows application normally keeps the local server running. If the
API is unavailable, start Ollama from the Start menu (or run `ollama serve` if
the server is not already active). If `llama3.2:latest` is missing, download it:

```powershell
ollama pull llama3.2:latest
```

For GPU acceleration on the tested Intel Iris Xe, the Windows user environment
must have `OLLAMA_VULKAN=1`. After setting it, fully quit and reopen Ollama so
the server inherits the setting, then restart the backend. After sending a chat
question, verify placement with `ollama ps`; the processor should show GPU
rather than CPU.

Optional `.env` settings:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:latest
OLLAMA_TIMEOUT_SECONDS=180
GROQ_TIMEOUT_SECONDS=60
```

After changing these settings, restart the backend. Run only one backend
instance at a time because the local Qdrant database is locked while the
application is running.

## Run the application

In one PowerShell window, from the project root:

```powershell
& "C:\ProgramData\miniconda3\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second window:

```powershell
& "C:\ProgramData\miniconda3\python.exe" -m http.server 5173 --bind 127.0.0.1 --directory frontend
```

Open `http://127.0.0.1:5173/`.

## Test the chat endpoint

With the backend running, use PowerShell to check the existing API:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/chat `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"question":"Where are CloudNexus offices located?"}'
```

The company endpoint continues to use the existing Hugging Face embeddings,
Qdrant index, hybrid retrieval, query expansion, reranker, and context
construction regardless of the selected answer-generation provider.
