const chatForm = document.querySelector("#chat-form");
const questionInput = document.querySelector("#question");
const messages = document.querySelector("#messages");
const requestStatus = document.querySelector("#request-status");
const sendButton = chatForm.querySelector('button[type="submit"]');
const suggestionButtons = document.querySelectorAll(".suggestion[data-question]");
const documentFileInput = document.querySelector("#document-file");
const uploadButton = document.querySelector(".upload-button");
const documentStatus = document.querySelector("#document-status");
const activeDocumentPanel = document.querySelector("#active-document");
const activeDocumentFilename = document.querySelector("#active-document-filename");
const clearDocumentButton = document.querySelector("#clear-document");
const knowledgeMode = document.querySelector("#knowledge-mode");
const apiUrlMeta = document.querySelector('meta[name="chat-api-url"]');
const chatApiUrl = apiUrlMeta
  ? apiUrlMeta.content
  : "http://127.0.0.1:8000/chat";
const uploadApiUrl = new URL("/upload", chatApiUrl).toString();
const documentChatApiUrl = new URL("/ask-document", chatApiUrl).toString();
let requestInProgress = false;
let activeDocument = null;

function maskContactNumbers(text) {
  const contactPattern =
    /\b((?:contact(?:[ \t]*(?:no\.?|number|details?))?|phone(?:[ \t]*(?:no\.?|number))?|mobile(?:[ \t]*(?:no\.?|number))?|telephone)(?:[ \t]*[:\-]+[ \t]*|[ \t]+(?:is[ \t]+)?))([*_`]*[+\d][\d \t().-]{6,}\d[*_`]*)/gi;

  return text.replace(contactPattern, (match, label, number) => {
    return label + number.replace(/\d/g, "X");
  });
}

function addMessage(role, text, state = "") {
  const isUser = role === "user";
  const article = document.createElement("article");
  article.className = `message ${isUser ? "user-message" : "assistant-message"}`;
  if (state) {
    article.classList.add(state);
  }

  const avatar = document.createElement("div");
  avatar.className = isUser
    ? "message-avatar user-avatar"
    : "message-avatar assistant-avatar small";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = isUser ? "You" : "C";

  const content = document.createElement("div");
  content.className = "message-content";

  const label = document.createElement("span");
  label.className = "message-label";
  label.textContent = isUser ? "You" : "CloudNexus assistant";

  const paragraph = document.createElement("p");
  paragraph.textContent = isUser ? text : maskContactNumbers(text);

  content.append(label, paragraph);
  article.append(avatar, content);
  messages.append(article);
  article.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return article;
}

function setRequestState(isBusy, statusText = "Waiting for a response...") {
  requestInProgress = isBusy;
  questionInput.disabled = isBusy;
  sendButton.disabled = isBusy;
  documentFileInput.disabled = isBusy;
  clearDocumentButton.disabled = isBusy;
  uploadButton.setAttribute("aria-disabled", String(isBusy));
  suggestionButtons.forEach((button) => {
    button.disabled = isBusy;
  });
  requestStatus.textContent = isBusy ? statusText : "";
  messages.setAttribute("aria-busy", String(isBusy));
}

async function readApiResponse(response) {
  let result;
  try {
    result = await response.json();
  } catch {
    throw new Error("The API returned an unreadable response.");
  }

  if (!response.ok) {
    throw new Error(
      result && typeof result.detail === "string"
        ? result.detail
        : `The chatbot request failed (${response.status}).`,
    );
  }

  return result;
}

async function sendMessage(question) {
  const cleanedQuestion = question.trim();
  if (!cleanedQuestion || requestInProgress) {
    return;
  }

  addMessage("user", cleanedQuestion);
  questionInput.value = "";
  setRequestState(true);
  const pendingMessage = addMessage(
    "assistant",
    "Thinking...",
    "message-pending",
  );

  try {
    const response = await fetch(activeDocument ? documentChatApiUrl : chatApiUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(
        activeDocument
          ? {
              question: cleanedQuestion,
              document_id: activeDocument.documentId,
            }
          : { question: cleanedQuestion },
      ),
    });
    const result = await readApiResponse(response);
    if (!result || typeof result.answer !== "string") {
      throw new Error("The chatbot response did not contain an answer.");
    }

    pendingMessage.remove();
    addMessage("assistant", result.answer);
  } catch (error) {
    pendingMessage.remove();
    const message =
      error instanceof TypeError
        ? "Could not connect to the chatbot API. Check that the backend is running."
        : error.message;
    addMessage("assistant", message, "message-error");
  } finally {
    setRequestState(false);
    questionInput.focus();
  }
}

async function uploadDocument(file) {
  if (!file || requestInProgress) {
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  setRequestState(true, "Uploading document...");
  documentStatus.classList.remove("document-status-error");
  documentStatus.textContent = `Uploading ${file.name}...`;

  try {
    const response = await fetch(uploadApiUrl, {
      method: "POST",
      body: formData,
    });
    const result = await readApiResponse(response);
    if (
      !result ||
      typeof result.document_id !== "string" ||
      !result.document_id
    ) {
      throw new Error("The upload response did not include a document ID.");
    }

    activeDocument = {
      documentId: result.document_id,
      filename: result.filename || file.name,
    };
    activeDocumentFilename.textContent = activeDocument.filename;
    activeDocumentPanel.hidden = false;
    knowledgeMode.textContent = "Uploaded document";
    documentStatus.textContent =
      "Document ready. Your questions will be answered from this document.";
    documentFileInput.value = "";
  } catch (error) {
    documentStatus.classList.add("document-status-error");
    documentStatus.textContent =
      error instanceof TypeError
        ? "Could not connect to the chatbot API. Check that the backend is running."
        : error.message;
  } finally {
    setRequestState(false);
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(questionInput.value);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

suggestionButtons.forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.question;
    chatForm.requestSubmit();
  });
});

documentFileInput.addEventListener("change", () => {
  uploadDocument(documentFileInput.files[0]);
});

clearDocumentButton.addEventListener("click", () => {
  activeDocument = null;
  activeDocumentPanel.hidden = true;
  knowledgeMode.textContent = "Company knowledge";
  documentStatus.classList.remove("document-status-error");
  documentStatus.textContent =
    "Company-wide knowledge is active. Upload a document to ask about it.";
  questionInput.focus();
});
