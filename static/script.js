const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const docList = document.getElementById("doc-list");
const resetBtn = document.getElementById("reset-btn");

const chatWindow = document.getElementById("chat-window");
const chatEmpty = document.getElementById("chat-empty");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const configError = document.getElementById("config-error");

// Files that are still being indexed: job id -> filename
const activeJobs = new Map();
let pollTimer = null;
let pollId = 0; // a newer refresh makes the reply of an older one obsolete

// ---- Load existing documents and indexing progress on page load ----
refreshDocuments();

async function refreshDocuments() {
  clearTimeout(pollTimer);
  const id = ++pollId;
  try {
    const res = await fetch("/documents");
    const data = await res.json();
    if (id !== pollId) return;
    if (!res.ok) throw new Error(data.error);
    renderDocList(data.documents || []);
    configError.textContent = data.config_error || "";
    showJobs(data.jobs || []);
  } catch (e) {
    if (id !== pollId) return;
    setStatus(activeJobs.size
      ? "Could not reach the server. Trying again..."
      : "Could not load the document list.", true);
  }
  if (activeJobs.size) pollTimer = setTimeout(refreshDocuments, 1000);
}

function showJobs(jobs) {
  // The server forgets unfinished files when it restarts.
  const known = new Set(jobs.map(j => j.id));
  const lost = [...activeJobs].filter(([id]) => !known.has(id))
    .map(([, filename]) => ({ filename, state: "error", error: "Indexing was stopped before it finished. Upload it again." }));

  activeJobs.clear();
  jobs.filter(j => j.state !== "ready" && j.state !== "error")
    .forEach(j => activeJobs.set(j.id, j.filename));

  const all = [...jobs, ...lost];
  if (all.length) setStatus(all.map(describeJob).join("\n"), all.some(j => j.state === "error"));
}

function setStatus(text, isError = false) {
  uploadStatus.textContent = text;
  uploadStatus.classList.toggle("error", isError);
}

// Uploading, asking and clearing are blocked while one of them is running.
let busy = false;
function setBusy(value) {
  busy = value;
  sendBtn.disabled = value;
  resetBtn.disabled = value;
  dropzone.classList.toggle("disabled", value);
}

function renderDocList(docs) {
  docList.innerHTML = "";
  if (!docs.length) {
    docList.innerHTML = `<li class="doc-empty">No documents yet</li>`;
    return;
  }
  docs.forEach(name => {
    const li = document.createElement("li");
    li.textContent = name;
    li.title = name;
    docList.appendChild(li);
  });
}

// ---- Upload interactions ----
dropzone.addEventListener("click", () => { if (!busy) fileInput.click(); });
fileInput.addEventListener("click", e => e.stopPropagation());

fileInput.addEventListener("change", () => {
  const files = Array.from(fileInput.files);
  fileInput.value = ""; // lets the same file be picked again
  uploadFiles(files);
});

["dragenter", "dragover"].forEach(evt =>
  dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add("drag-over"); })
);
["dragleave", "drop"].forEach(evt =>
  dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove("drag-over"); })
);
dropzone.addEventListener("drop", e => {
  // Non-PDF files are sent too, so the server can report a clear error.
  uploadFiles(Array.from(e.dataTransfer.files));
});

async function uploadFiles(files) {
  if (!files.length || busy) return;

  // The server drops oversized uploads mid-transfer, so check the size here
  // to be able to show a clear message.
  const maxMb = Number(dropzone.dataset.maxMb);
  if (files.reduce((sum, f) => sum + f.size, 0) >= maxMb * 1024 * 1024) {
    setStatus(`Upload is too large. The limit is ${maxMb} MB in total.`, true);
    return;
  }
  setBusy(true);
  setStatus(`Uploading ${files.length} file(s)...`);

  const formData = new FormData();
  files.forEach(f => formData.append("files", f));

  try {
    const res = await fetch("/upload", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      setStatus(data.error || "Upload failed.", true);
      return;
    }

    // Indexing continues in the background; refreshDocuments shows the progress.
    data.jobs.forEach(j => activeJobs.set(j.id, j.filename));
    refreshDocuments();
  } catch (e) {
    setStatus("Could not reach the server.", true);
  } finally {
    setBusy(false);
  }
}

function describeJob(r) {
  if (r.state === "error") return `✗ ${r.filename}: ${r.error}`;
  if (r.state === "queued") return `… ${r.filename}: Waiting`;
  if (r.state === "reading") return `… ${r.filename}: Reading page ${r.page}/${r.total_pages}`;
  if (r.state === "indexing") return `… ${r.filename}: Page ${r.page}/${r.total_pages}`;
  if (r.state === "saving") return `… ${r.filename}: Saving`;
  if (r.status === "duplicate") {
    return r.indexed_as === r.filename
      ? `✓ ${r.filename}: Ready (already indexed).`
      : `✓ ${r.filename}: Ready (same content is already indexed as ${r.indexed_as}).`;
  }
  let text = `✓ ${r.filename}: Ready, ${r.chunks_added} chunks indexed`;
  if (r.status === "replaced") text += " (replaced the older version)";
  if (r.pages_without_text) text += `; ${r.pages_without_text} page(s) had no readable text`;
  return text + ".";
}

resetBtn.addEventListener("click", async () => {
  if (!confirm("Clear the entire knowledge base? This removes all indexed documents.")) return;
  setBusy(true);
  setStatus("Clearing...");
  try {
    const res = await fetch("/reset", { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      setStatus(data.error || "Could not clear the knowledge base.", true);
      return;
    }
    clearTimeout(pollTimer);
    pollId++;
    activeJobs.clear();
    renderDocList([]);
    setStatus("Knowledge base cleared.");
    chatWindow.innerHTML = "";
    chatWindow.appendChild(chatEmpty);
  } catch (e) {
    setStatus("Could not reach the server.", true);
  } finally {
    setBusy(false);
  }
});

// ---- Chat interactions ----
chatForm.addEventListener("submit", async e => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question || busy) return;

  chatEmpty.remove();
  addMessage("user", question);
  questionInput.value = "";
  setBusy(true);

  const typingEl = addTyping();

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    typingEl.remove();

    if (!res.ok) {
      addMessage("bot", data.error || "Something went wrong.", { error: true });
    } else {
      const noContext = !data.sources || data.sources.length === 0;
      addMessage("bot", data.answer, { noContext, sources: data.sources });
    }
  } catch (err) {
    typingEl.remove();
    addMessage("bot", "Could not reach the server. Is app.py running?", { error: true });
  } finally {
    setBusy(false);
  }
});

function addMessage(role, text, opts = {}) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = `bubble ${role}`;
  if (opts.error) bubble.classList.add("error");
  if (opts.noContext) bubble.classList.add("no-context");
  bubble.textContent = text;

  if (role === "bot" && opts.sources && opts.sources.length) {
    const strip = document.createElement("div");
    strip.className = "citation-strip";
    strip.innerHTML = `<span class="citation-label">Sources</span>`;

    opts.sources.forEach(src => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "citation-chip";
      chip.textContent = `${src.filename} — page ${src.page}`;

      const snippet = document.createElement("div");
      snippet.className = "citation-snippet";
      snippet.textContent = src.snippet;

      chip.addEventListener("click", () => snippet.classList.toggle("open"));

      strip.appendChild(chip);
      strip.appendChild(snippet);
    });

    bubble.appendChild(strip);
  }

  row.appendChild(bubble);
  chatWindow.appendChild(row);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function addTyping() {
  const row = document.createElement("div");
  row.className = "msg-row bot";
  row.innerHTML = `<div class="bubble bot"><div class="typing"><span></span><span></span><span></span></div></div>`;
  chatWindow.appendChild(row);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return row;
}
