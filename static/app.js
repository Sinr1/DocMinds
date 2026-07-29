/**
 * DocMind — app.js
 * Frontend application logic for the multimodal RAG document assistant.
 * 
 * Features:
 *   - PDF upload with drag & drop
 *   - Real-time streaming chat via Server-Sent Events
 *   - Session management (check/reset)
 *   - Citation display with source chunks
 * 
 * 🔧 EDIT MARKER: Change API_BASE if backend runs on a different port
 */

const API_BASE = "";  // Empty = same origin (e.g. http://localhost:8000)

// ── DOM References ──
const $ = (id) => document.getElementById(id);

const elements = {
  uploadZone: $("uploadZone"),
  pdfInput: $("pdfInput"),
  uploadIcon: $("uploadIcon"),
  uploadText: $("uploadText"),
  uploadView: $("uploadView"),
  chatView: $("chatView"),
  chatMessages: $("chatMessages"),
  welcomeMsg: $("welcomeMsg"),
  messageInput: $("messageInput"),
  sendBtn: $("sendBtn"),
  resetBtn: $("resetBtn"),
  docCard: $("docCard"),
  docName: $("docName"),
  docMeta: $("docMeta"),
  statusDot: $("statusDot"),
  statusText: $("statusText"),
  subtitle: $("subtitle"),
  processingIndicator: $("processingIndicator"),
  landingUploadBtn: $("landingUploadBtn"),
  menuToggle: $("menuToggle"),
  sidebar: $("sidebar"),
};

// ── State ──
let isLoading = false;
let hasDocument = false;
let reader = null;   // For streaming response

// ── Initialize ──
document.addEventListener("DOMContentLoaded", () => {
  checkSession();
  setupEventListeners();
});

// ── Event Listeners ──
function setupEventListeners() {
  // Upload via click
  elements.uploadZone.addEventListener("click", () => elements.pdfInput.click());
  elements.pdfInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) handleUpload(e.target.files[0]);
  });

  // Drag & Drop
  elements.uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    elements.uploadZone.style.borderColor = "#3B82F6";
  });
  elements.uploadZone.addEventListener("dragleave", () => {
    elements.uploadZone.style.borderColor = "";
  });
  elements.uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    elements.uploadZone.style.borderColor = "";
    if (e.dataTransfer.files.length > 0) handleUpload(e.dataTransfer.files[0]);
  });

  // Landing page upload button
  elements.landingUploadBtn.addEventListener("click", () => elements.pdfInput.click());

  // Send message
  elements.sendBtn.addEventListener("click", sendMessage);
  elements.messageInput.addEventListener("keypress", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  elements.messageInput.addEventListener("input", autoResize);

  // Reset session
  elements.resetBtn.addEventListener("click", resetSession);

  // Mobile menu toggle
  elements.menuToggle.addEventListener("click", () => {
    elements.sidebar.classList.toggle("open");
  });
}

// ── Auto-resize textarea ──
function autoResize() {
  this.style.height = "auto";
  this.style.height = Math.min(this.scrollHeight, 120) + "px";
}

// ── Set Status ──
function setStatus(text, state) {
  elements.statusText.textContent = text;
  elements.statusDot.className = "status-dot" + (state ? " " + state : "");
}

// ── Check Session ──
async function checkSession() {
  try {
    const res = await fetch(`${API_BASE}/check-session`);
    const data = await res.json();
    if (data.ready) {
      hasDocument = true;
      switchToChatMode("Document Loaded");
      appendMessage("Welcome back! Your session has been restored.", "ai");
      setStatus("Ready", "active");
    } else {
      setStatus("Ready", "");
    }
  } catch (e) {
    console.log("Session check:", e.message);
    setStatus("Offline", "");
  }
}

// ── Handle PDF Upload ──
async function handleUpload(file) {
  if (!file || !file.name.toLowerCase().endsWith(".pdf")) {
    alert("Please select a PDF file.");
    return;
  }

  // UI: loading state
  elements.uploadIcon.textContent = "⏳";
  elements.uploadText.textContent = "Uploading...";
  elements.uploadZone.classList.add("has-file");
  elements.processingIndicator.style.display = "flex";
  elements.uploadZone.style.display = "none";
  setStatus("Processing", "loading");

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API_BASE}/upload-pdf`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();

    if (data.success) {
      hasDocument = true;
      elements.docName.textContent = file.name;
      elements.docMeta.textContent = `${data.chunks} chunks · Hybrid search ready`;
      elements.docCard.classList.add("visible");
      switchToChatMode(file.name);
      appendMessage(`✅ **${file.name}** processed — ${data.chunks} chunks indexed. Ask me anything!`, "ai");
      setStatus("Ready", "active");
    } else {
      alert("Upload failed: " + (data.error || "Unknown error"));
      resetUIState();
      setStatus("Error", "");
    }
  } catch (e) {
    alert("Network error: " + e.message);
    resetUIState();
    setStatus("Offline", "");
  }

  // Reset upload UI
  elements.processingIndicator.style.display = "none";
  elements.uploadZone.style.display = "block";
  elements.uploadIcon.textContent = "📄";
  elements.uploadText.textContent = "Upload PDF";
}

// ── Switch to Chat Mode ──
function switchToChatMode(docLabel) {
  elements.uploadView.classList.add("hidden");
  elements.chatView.classList.add("visible");
  elements.subtitle.textContent = `Active: ${docLabel}`;
}

// ── Reset UI State ──
function resetUIState() {
  elements.uploadIcon.textContent = "📄";
  elements.uploadText.textContent = "Upload PDF";
  elements.uploadZone.classList.remove("has-file");
  elements.processingIndicator.style.display = "none";
  elements.uploadZone.style.display = "block";
}

// ── Send Message ──
async function sendMessage() {
  const text = elements.messageInput.value.trim();
  if (!text || isLoading) return;

  // Show user message
  appendMessage(text, "user");
  elements.messageInput.value = "";
  elements.messageInput.style.height = "auto";
  isLoading = true;
  elements.sendBtn.disabled = true;
  setStatus("Thinking...", "loading");

  // Hide welcome message
  if (elements.welcomeMsg) {
    elements.welcomeMsg.style.display = "none";
  }

  // Show typing indicator
  const loadingId = showTyping();

  try {
    const formData = new FormData();
    formData.append("question", text);

    const res = await fetch(`${API_BASE}/ask`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    // Read streaming response
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let answerDiv = null;
    let citationsDiv = null;
    let fullAnswer = "";
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";  // Keep incomplete line in buffer

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = JSON.parse(line.slice(6));

        if (payload.done) break;

        if (payload.error) {
          showError(payload.error);
          continue;
        }

        if (payload.token) {
          fullAnswer += payload.token;

          // Create or update AI message
          if (!answerDiv) {
            const msgEl = createAIMessage("", payload.citations || []);
            answerDiv = msgEl.answerDiv;
            citationsDiv = msgEl.citationsDiv;
            // Remove typing indicator
            removeTyping(loadingId);
          }

          // Update the answer text (with Markdown-like formatting)
          answerDiv.innerHTML = formatText(fullAnswer);

          // Update citations if we have them
          if (payload.citations && payload.citations.length > 0) {
            updateCitations(citationsDiv, payload.citations);
          }

          // Scroll to bottom
          scrollToBottom();
        }
      }
    }

    // Final update with complete answer
    if (answerDiv) {
      answerDiv.innerHTML = formatText(fullAnswer);
      if (citationsDiv) {
        const finalCitations = getCitationsFromDOM(citationsDiv);
        if (finalCitations.length > 0) {
          updateCitations(citationsDiv, finalCitations);
        }
      }
    }

  } catch (e) {
    removeTyping(loadingId);
    if (!answerDiv) {
      showError("Connection error: " + e.message);
    }
  }

  // Cleanup
  isLoading = false;
  elements.sendBtn.disabled = false;
  setStatus("Ready", "active");
}

// ── Append a message to the chat ──
function appendMessage(text, sender, citations) {
  // Hide welcome message if visible
  if (elements.welcomeMsg) {
    elements.welcomeMsg.style.display = "none";
  }

  const div = document.createElement("div");
  div.className = `message ${sender}`;

  const label = document.createElement("div");
  label.className = "msg-label";
  label.textContent = sender === "user" ? "You" : "DocMind";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.innerHTML = formatText(text);

  div.appendChild(label);
  div.appendChild(bubble);

  if (citations && citations.length > 0) {
    const citeDiv = document.createElement("div");
    citeDiv.className = "citations";
    citeDiv.textContent = "📍 Source: " + citations.map(c => `${c.source} — p.${c.page}`).join(" · ");
    div.appendChild(citeDiv);
  }

  elements.chatMessages.appendChild(div);
  scrollToBottom();
}

// ── Create AI message with streaming support ──
function createAIMessage(initialText, citations) {
  const div = document.createElement("div");
  div.className = "message ai";

  const label = document.createElement("div");
  label.className = "msg-label";
  label.textContent = "DocMind";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.innerHTML = initialText || '<div class="typing"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>';

  div.appendChild(label);
  div.appendChild(bubble);

  // Citations div (hidden until we have real citations)
  const citeDiv = document.createElement("div");
  citeDiv.className = "citations";
  citeDiv.style.display = citations && citations.length > 0 ? "block" : "none";
  div.appendChild(citeDiv);

  elements.chatMessages.appendChild(div);
  scrollToBottom();

  return { answerDiv: bubble, citationsDiv: citeDiv };
}

// ── Update citations ──
function updateCitations(citeDiv, citations) {
  if (!citations || citations.length === 0) return;
  citeDiv.style.display = "block";
  citeDiv.innerHTML = "📍 Source: " + citations.map(c =>
    `<strong>${c.source}</strong> — p.${c.page}`
  ).join(" · ");
}

// ── Get citations already in DOM ──
function getCitationsFromDOM(citeDiv) {
  const text = citeDiv.textContent || "";
  if (!text.startsWith("📍 Source:")) return [];
  return text.replace("📍 Source:", "").split("·").map(s => {
    const parts = s.trim().split("— p.");
    if (parts.length === 2) {
      return { source: parts[0].trim(), page: parseInt(parts[1]) };
    }
    return null;
  }).filter(Boolean);
}

// ── Show typing indicator ──
function showTyping() {
  const id = "loading-" + Date.now();
  const div = document.createElement("div");
  div.id = id;
  div.className = "message ai";
  div.innerHTML = `
    <div class="msg-label">DocMind</div>
    <div class="msg-bubble">
      <div class="typing">
        <div class="dot"></div>
        <div class="dot"></div>
        <div class="dot"></div>
      </div>
    </div>
  `;
  elements.chatMessages.appendChild(div);
  scrollToBottom();
  return id;
}

function removeTyping(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

// ── Show error message ──
function showError(msg) {
  const div = document.createElement("div");
  div.className = "error-msg";
  div.textContent = "⚠️ " + msg;
  elements.chatMessages.appendChild(div);
  scrollToBottom();
}

// ── Format text with basic markdown-like rendering ──
function formatText(text) {
  if (!text) return "";
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.*?)\*/g, "<em>$1</em>")
    .replace(/\n/g, "<br>");
}

// ── Scroll chat to bottom ──
function scrollToBottom() {
  elements.chatMessages.scrollTo({
    top: elements.chatMessages.scrollHeight,
    behavior: "smooth",
  });
}

// ── Reset Session ──
async function resetSession() {
  if (!confirm("Clear the current document and chat history?")) return;

  try {
    await fetch(`${API_BASE}/reset-session`, { method: "POST" });
  } catch (e) {
    console.log("Reset error:", e.message);
  }

  // Reload the page to reset UI
  location.reload();
}
