const state = {
  documents: [],
  activeDoc: null,
  revealAll: false,
  selectedFile: null,
};

const els = {
  engineBadgeText: document.getElementById("engineBadgeText"),
  openKeyModalBtn: document.getElementById("openKeyModalBtn"),
  closeKeyModalBtn: document.getElementById("closeKeyModalBtn"),
  keyModal: document.getElementById("keyModal"),
  geminiKeyInput: document.getElementById("geminiKeyInput"),
  saveKeyBtn: document.getElementById("saveKeyBtn"),
  clearKeyBtn: document.getElementById("clearKeyBtn"),

  ingestTabs: document.querySelectorAll(".ingest-tab"),
  uploadForm: document.getElementById("uploadForm"),
  pasteForm: document.getElementById("pasteForm"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  fileLabel: document.getElementById("fileLabel"),
  uploadTitle: document.getElementById("uploadTitle"),
  uploadBtn: document.getElementById("uploadBtn"),
  pasteTitle: document.getElementById("pasteTitle"),
  pasteContent: document.getElementById("pasteContent"),
  pasteBtn: document.getElementById("pasteBtn"),
  loadSampleBtn: document.getElementById("loadSampleBtn"),
  emptySampleBtn: document.getElementById("emptySampleBtn"),

  docCountBadge: document.getElementById("docCountBadge"),
  docList: document.getElementById("docList"),
  emptyWorkspace: document.getElementById("emptyWorkspace"),
  docWorkspace: document.getElementById("docWorkspace"),
  activeFileType: document.getElementById("activeFileType"),
  activeDocTitle: document.getElementById("activeDocTitle"),
  activeDocMeta: document.getElementById("activeDocMeta"),
  deleteActiveDocBtn: document.getElementById("deleteActiveDocBtn"),
  exportBtns: document.querySelectorAll(".export-btn"),

  wsTabs: document.querySelectorAll(".ws-tab"),
  wsPanes: document.querySelectorAll(".ws-pane"),
  qaTabCount: document.getElementById("qaTabCount"),

  generateForm: document.getElementById("generateForm"),
  genCount: document.getElementById("genCount"),
  genType: document.getElementById("genType"),
  genDifficulty: document.getElementById("genDifficulty"),
  genProvider: document.getElementById("genProvider"),
  genTopic: document.getElementById("genTopic"),
  genReplace: document.getElementById("genReplace"),
  generateBtn: document.getElementById("generateBtn"),
  qaStatsText: document.getElementById("qaStatsText"),
  toggleAllAnswersBtn: document.getElementById("toggleAllAnswersBtn"),
  qaList: document.getElementById("qaList"),

  chatSuggestions: document.getElementById("chatSuggestions"),
  chatMessages: document.getElementById("chatMessages"),
  askForm: document.getElementById("askForm"),
  askInput: document.getElementById("askInput"),
  askBtn: document.getElementById("askBtn"),

  sourceSearch: document.getElementById("sourceSearch"),
  sourceViewer: document.getElementById("sourceViewer"),
  toast: document.getElementById("toast"),
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function showToast(message, isError = false) {
  els.toast.textContent = message;
  els.toast.className = isError ? "toast error" : "toast";
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    els.toast.classList.add("hidden");
  }, 3400);
}

function getSessionGeminiKey() {
  return sessionStorage.getItem("docqa_gemini_key") || "";
}

function authHeaders() {
  const key = getSessionGeminiKey();
  return key ? { "X-Gemini-Key": key } : {};
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await res.json() : null;
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function refreshEngineStatus() {
  try {
    const data = await apiFetch("/api/health");
    const hasSessionKey = Boolean(getSessionGeminiKey());
    const engines = data.engines || {};
    if (engines.gemini_configured || hasSessionKey) {
      els.engineBadgeText.textContent = `Gemini (${engines.gemini_model}) + Offline Ready`;
    } else if (engines.ollama_running) {
      els.engineBadgeText.textContent = `Ollama (${engines.ollama_model}) + Offline Ready`;
    } else {
      els.engineBadgeText.textContent = "Offline NLP Engine Ready";
    }
  } catch {
    els.engineBadgeText.textContent = "Backend Connected";
  }
}

async function loadDocuments(selectId = null) {
  const data = await apiFetch("/api/documents");
  state.documents = data.documents || [];
  renderDocList();

  const targetId = selectId || state.activeDoc?.id || state.documents[0]?.id;
  if (targetId && state.documents.some((d) => d.id === targetId)) {
    await selectDocument(targetId);
  } else {
    state.activeDoc = null;
    renderWorkspace();
  }
}

async function selectDocument(docId) {
  const data = await apiFetch(`/api/documents/${docId}`);
  state.activeDoc = data.document;
  state.revealAll = false;
  els.toggleAllAnswersBtn.textContent = "Reveal All Answers";
  renderDocList();
  renderWorkspace();
}

function renderDocList() {
  els.docCountBadge.textContent = String(state.documents.length);
  if (!state.documents.length) {
    els.docList.innerHTML =
      '<p class="empty-muted">No documents yet. Upload a file or click "Load Sample".</p>';
    return;
  }

  els.docList.innerHTML = state.documents
    .map((doc) => {
      const isActive = state.activeDoc?.id === doc.id;
      return `
        <div class="doc-item ${isActive ? "active" : ""}" data-id="${escapeHtml(doc.id)}">
          <p class="doc-item-title">${escapeHtml(doc.title)}</p>
          <div class="doc-item-meta">
            <span>${escapeHtml(doc.file_type.toUpperCase())} • ${doc.word_count} words</span>
            <span>${doc.qa_count} Q&amp;A</span>
          </div>
        </div>
      `;
    })
    .join("");

  els.docList.querySelectorAll(".doc-item").forEach((el) => {
    el.addEventListener("click", () => selectDocument(el.dataset.id));
  });
}

function renderWorkspace() {
  const doc = state.activeDoc;
  if (!doc) {
    els.emptyWorkspace.classList.remove("hidden");
    els.docWorkspace.classList.add("hidden");
    return;
  }

  els.emptyWorkspace.classList.add("hidden");
  els.docWorkspace.classList.remove("hidden");

  els.activeFileType.textContent = doc.file_type.toUpperCase();
  els.activeDocTitle.textContent = doc.title;
  els.activeDocMeta.textContent = `${doc.filename} • ${doc.word_count} words • ${doc.page_count} page(s)`;

  renderQAList();
  renderChatMessages();
  renderSourceText();
}

function renderQAList() {
  const qas = state.activeDoc?.qa_pairs || [];
  els.qaTabCount.textContent = String(qas.length);
  els.qaStatsText.textContent = `${qas.length} Q&A item${qas.length === 1 ? "" : "s"} in this set`;

  if (!qas.length) {
    els.qaList.innerHTML = `
      <div class="panel">
        <p class="empty-muted">
          No Q&amp;A items generated yet. Choose your settings above and click <strong>Generate Q&amp;A</strong>.
        </p>
      </div>
    `;
    return;
  }

  els.qaList.innerHTML = qas
    .map((qa, idx) => {
      const diffClass = `badge-${qa.difficulty || "medium"}`;
      const typeLabel =
        qa.question_type === "mcq"
          ? "MCQ"
          : qa.question_type === "true_false"
          ? "True / False"
          : "Short Answer";

      const optionsHtml =
        qa.options && qa.options.length
          ? `<div class="qa-options">
              ${qa.options
                .map((opt) => {
                  const optCode = opt.includes(".") ? opt.split(".")[0].trim() : opt.trim();
                  return `<button class="qa-option-btn" type="button" data-qa-id="${escapeHtml(qa.id)}" data-choice="${escapeHtml(optCode)}" data-correct="${escapeHtml(qa.correct_option || "")}">${escapeHtml(opt)}</button>`;
                })
                .join("")}
            </div>`
          : "";

      const answerHiddenClass = state.revealAll ? "" : "hidden";

      return `
        <article class="qa-card" data-qa-card="${escapeHtml(qa.id)}">
          <div class="qa-card-top">
            <div class="qa-badges">
              <span class="badge badge-type">#${idx + 1} ${escapeHtml(typeLabel)}</span>
              <span class="badge ${diffClass}">${escapeHtml(qa.difficulty)}</span>
              <span class="badge badge-engine">${escapeHtml(qa.engine)}</span>
            </div>
            <button class="link-btn delete-qa-btn" type="button" data-qa-id="${escapeHtml(qa.id)}">
              Remove
            </button>
          </div>

          <p class="qa-question">${escapeHtml(qa.question)}</p>
          ${optionsHtml}

          <div class="qa-answer-box ${answerHiddenClass}" id="answer-box-${escapeHtml(qa.id)}">
            <p><strong>Answer:</strong> ${escapeHtml(qa.answer)}</p>
            ${qa.explanation ? `<p><strong>Explanation:</strong> ${escapeHtml(qa.explanation)}</p>` : ""}
            ${qa.source_excerpt ? `<p class="qa-excerpt">Source: "${escapeHtml(qa.source_excerpt)}"</p>` : ""}
          </div>

          <div class="qa-actions">
            <button class="btn btn-secondary btn-sm toggle-answer-btn" type="button" data-qa-id="${escapeHtml(qa.id)}">
              ${state.revealAll ? "Hide Answer" : "Show Answer"}
            </button>
          </div>
        </article>
      `;
    })
    .join("");

  // Interactive option click (self-quiz feedback)
  els.qaList.querySelectorAll(".qa-option-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const qaId = btn.dataset.qaId;
      const choice = btn.dataset.choice;
      const correct = btn.dataset.correct;
      const card = els.qaList.querySelector(`[data-qa-card="${qaId}"]`);
      if (!card) return;

      card.querySelectorAll(".qa-option-btn").forEach((optBtn) => {
        optBtn.classList.remove("correct", "wrong");
        if (optBtn.dataset.choice === correct) {
          optBtn.classList.add("correct");
        }
      });

      if (choice !== correct) {
        btn.classList.add("wrong");
      }

      const answerBox = document.getElementById(`answer-box-${qaId}`);
      if (answerBox) answerBox.classList.remove("hidden");
    });
  });

  els.qaList.querySelectorAll(".toggle-answer-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const box = document.getElementById(`answer-box-${btn.dataset.qaId}`);
      if (!box) return;
      const willShow = box.classList.contains("hidden");
      box.classList.toggle("hidden");
      btn.textContent = willShow ? "Hide Answer" : "Show Answer";
    });
  });

  els.qaList.querySelectorAll(".delete-qa-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await apiFetch(`/api/documents/${state.activeDoc.id}/qa/${btn.dataset.qaId}`, {
          method: "DELETE",
        });
        await loadDocuments(state.activeDoc.id);
        showToast("Q&A item removed.");
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });
}

function renderChatMessages() {
  const messages = state.activeDoc?.chat_messages || [];
  if (!messages.length) {
    els.chatMessages.innerHTML =
      '<p class="empty-muted">Ask any question about this document. Answers are grounded with verbatim source citations.</p>';
    return;
  }

  els.chatMessages.innerHTML = messages
    .map((msg) => {
      const sourcesHtml =
        msg.role === "assistant" && msg.sources && msg.sources.length
          ? `<div class="chat-sources">
              <strong>Cited excerpts:</strong>
              ${msg.sources.map((s) => `<blockquote>${escapeHtml(s)}</blockquote>`).join("")}
            </div>`
          : "";
      const metaHtml =
        msg.role === "assistant"
          ? `<div class="chat-meta">Engine: ${escapeHtml(msg.engine || "offline-nlp")}</div>`
          : "";

      return `
        <div class="chat-bubble ${msg.role === "user" ? "user" : "assistant"}">
          <div>${escapeHtml(msg.content)}</div>
          ${sourcesHtml}
          ${metaHtml}
        </div>
      `;
    })
    .join("");

  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

function renderSourceText() {
  const raw = state.activeDoc?.content || "";
  const query = els.sourceSearch.value.trim().toLowerCase();
  if (!query) {
    els.sourceViewer.textContent = raw;
    return;
  }

  const matchingParagraphs = raw
    .split(/\n{2,}/)
    .filter((p) => p.toLowerCase().includes(query));

  els.sourceViewer.textContent = matchingParagraphs.length
    ? matchingParagraphs.join("\n\n")
    : `No paragraphs matched "${els.sourceSearch.value.trim()}".`;
}

// Ingest tab switching
els.ingestTabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    els.ingestTabs.forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    const target = tab.dataset.ingest;
    els.uploadForm.classList.toggle("active", target === "upload");
    els.pasteForm.classList.toggle("active", target === "paste");
  });
});

// Workspace tab switching
els.wsTabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    els.wsTabs.forEach((t) => t.classList.remove("active"));
    els.wsPanes.forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
  });
});

// Drag and drop file handling
els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files?.[0];
  state.selectedFile = file || null;
  els.fileLabel.textContent = file ? file.name : "Drop PDF, DOCX, TXT, or MD here";
});

els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("dragover");
});

els.dropZone.addEventListener("dragleave", () => {
  els.dropZone.classList.remove("dragover");
});

els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) {
    state.selectedFile = file;
    els.fileLabel.textContent = file.name;
  }
});

// Upload document
els.uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = state.selectedFile || els.fileInput.files?.[0];
  if (!file) {
    showToast("Please select a file first.", true);
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("title", els.uploadTitle.value.trim());

  els.uploadBtn.disabled = true;
  els.uploadBtn.textContent = "Extracting...";
  try {
    const data = await apiFetch("/api/documents/upload", {
      method: "POST",
      body: formData,
    });
    els.uploadForm.reset();
    state.selectedFile = null;
    els.fileLabel.textContent = "Drop PDF, DOCX, TXT, or MD here";
    await loadDocuments(data.document.id);
    showToast("Document uploaded and extracted!");
  } catch (err) {
    showToast(err.message, true);
  } finally {
    els.uploadBtn.disabled = false;
    els.uploadBtn.textContent = "Upload & Extract Text";
  }
});

// Paste text document
els.pasteForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.pasteBtn.disabled = true;
  els.pasteBtn.textContent = "Saving...";
  try {
    const data = await apiFetch("/api/documents/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: els.pasteTitle.value.trim(),
        content: els.pasteContent.value.trim(),
      }),
    });
    els.pasteForm.reset();
    await loadDocuments(data.document.id);
    showToast("Text document saved!");
  } catch (err) {
    showToast(err.message, true);
  } finally {
    els.pasteBtn.disabled = false;
    els.pasteBtn.textContent = "Save Document";
  }
});

// Sample document loader
async function handleLoadSample() {
  try {
    const data = await apiFetch("/api/documents/sample", { method: "POST" });
    await loadDocuments(data.document.id);
    showToast("Sample AI & RAG document loaded!");
  } catch (err) {
    showToast(err.message, true);
  }
}
els.loadSampleBtn.addEventListener("click", handleLoadSample);
els.emptySampleBtn.addEventListener("click", handleLoadSample);

// Delete active document
els.deleteActiveDocBtn.addEventListener("click", async () => {
  if (!state.activeDoc) return;
  try {
    await apiFetch(`/api/documents/${state.activeDoc.id}`, { method: "DELETE" });
    state.activeDoc = null;
    await loadDocuments();
    showToast("Document deleted.");
  } catch (err) {
    showToast(err.message, true);
  }
});

// Generate Q&A
els.generateForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.activeDoc) return;

  els.generateBtn.disabled = true;
  els.generateBtn.textContent = "Generating...";
  try {
    const data = await apiFetch(`/api/documents/${state.activeDoc.id}/generate-qa`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...authHeaders(),
      },
      body: JSON.stringify({
        count: Number(els.genCount.value) || 6,
        question_type: els.genType.value,
        difficulty: els.genDifficulty.value,
        provider: els.genProvider.value,
        topic_focus: els.genTopic.value.trim(),
        replace_existing: els.genReplace.checked,
      }),
    });
    await selectDocument(state.activeDoc.id);
    showToast(`Generated ${data.count} Q&A items via ${data.engine}.`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    els.generateBtn.disabled = false;
    els.generateBtn.textContent = "Generate Q&A";
  }
});

// Reveal / Hide all answers
els.toggleAllAnswersBtn.addEventListener("click", () => {
  state.revealAll = !state.revealAll;
  els.toggleAllAnswersBtn.textContent = state.revealAll
    ? "Hide All Answers"
    : "Reveal All Answers";
  renderQAList();
});

// Export buttons
els.exportBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    if (!state.activeDoc) return;
    const format = btn.dataset.format;
    window.location.href = `/api/documents/${state.activeDoc.id}/export?format=${format}`;
  });
});

// Ask Document Chat
async function submitChatQuestion(questionText) {
  if (!state.activeDoc || !questionText.trim()) return;
  els.askBtn.disabled = true;
  els.askBtn.textContent = "Thinking...";
  try {
    await apiFetch(`/api/documents/${state.activeDoc.id}/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...authHeaders(),
      },
      body: JSON.stringify({
        question: questionText.trim(),
        provider: els.genProvider.value,
      }),
    });
    els.askInput.value = "";
    await selectDocument(state.activeDoc.id);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    els.askBtn.disabled = false;
    els.askBtn.textContent = "Ask AI";
  }
}

els.askForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitChatQuestion(els.askInput.value);
});

els.chatSuggestions.querySelectorAll(".chip-btn").forEach((chip) => {
  chip.addEventListener("click", () => submitChatQuestion(chip.textContent));
});

els.sourceSearch.addEventListener("input", renderSourceText);

// Gemini Key Modal
els.openKeyModalBtn.addEventListener("click", () => {
  els.geminiKeyInput.value = getSessionGeminiKey();
  els.keyModal.classList.remove("hidden");
});

els.closeKeyModalBtn.addEventListener("click", () => {
  els.keyModal.classList.add("hidden");
});

els.saveKeyBtn.addEventListener("click", () => {
  const val = els.geminiKeyInput.value.trim();
  if (val) {
    sessionStorage.setItem("docqa_gemini_key", val);
    showToast("Gemini API key saved for this browser session.");
  } else {
    sessionStorage.removeItem("docqa_gemini_key");
    showToast("Cleared session Gemini API key.");
  }
  els.keyModal.classList.add("hidden");
  refreshEngineStatus();
});

els.clearKeyBtn.addEventListener("click", () => {
  els.geminiKeyInput.value = "";
  sessionStorage.removeItem("docqa_gemini_key");
  els.keyModal.classList.add("hidden");
  refreshEngineStatus();
  showToast("Session Gemini API key cleared.");
});

// Boot
refreshEngineStatus();
loadDocuments().catch((err) => showToast(err.message, true));
