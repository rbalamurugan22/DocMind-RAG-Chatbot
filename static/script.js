const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const docList = document.getElementById("doc-list");
const resetBtn = document.getElementById("reset-btn");

const menuBtn = document.getElementById("chat-menu-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const chatTitle = document.getElementById("chat-title");
const chatListPanel = document.getElementById("chat-list-panel");
const chatList = document.getElementById("chat-list");
const chatListNote = document.getElementById("chat-list-note");
const moreChatsBtn = document.getElementById("more-chats-btn");
const deleteChatsBtn = document.getElementById("delete-chats-btn");

const chatWindow = document.getElementById("chat-window");
const chatEmpty = document.getElementById("chat-empty");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const configError = document.getElementById("config-error");
const usageLabel = document.getElementById("usage");
const csrfToken = document.querySelector('meta[name="csrf-token"]').content;

// fetch with the CSRF token. Goes to the login page when the session has ended.
async function api(url, options = {}) {
  const res = await send(url, options);
  const data = await res.json();
  applyReply(data);
  return { res, data };
}

function send(url, options) {
  return fetch(url, { ...options, headers: { ...options.headers, "X-CSRF-Token": csrfToken } });
}

function applyReply(data) {
  if (data.login) location.href = "/login";
  if (data.usage) {
    const { used, limit } = data.usage;
    usageLabel.textContent = `Daily usage: ${used} / ${limit}`;
    usageLabel.classList.toggle("usage-low", limit - used <= 10); // same rule as base.html
  }
}

// The open chat. Every time a chat is opened, a new object is made, so a late
// reply for an earlier one is recognised and never shown in the wrong chat.
let view = { id: null, writing: false };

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
    const { res, data } = await api("/documents");
    if (id !== pollId) return;
    if (!res.ok) throw new Error(data.error);
    renderDocList(data.documents || []);
    markRemovedFiles(data.files);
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

// Uploading and clearing block everything. A running answer blocks them too, but
// only while its own chat is open.
let busy = false;
function setBusy(value) {
  busy = value;
  updateButtons();
}

function updateButtons() {
  const blocked = busy || view.writing;
  sendBtn.disabled = blocked;
  resetBtn.disabled = blocked;
  dropzone.classList.toggle("disabled", blocked);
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
dropzone.addEventListener("click", () => { if (!busy && !view.writing) fileInput.click(); });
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
  if (!files.length || busy || view.writing) return;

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
    const { res, data } = await api("/upload", { method: "POST", body: formData });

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
  if (r.state === "queued") return `… ${r.filename}: Waiting${r.position ? `, position ${r.position} in the queue` : ""}`;
  if (r.state === "reading") return `… ${r.filename}: Reading page ${r.page}/${r.total_pages}`;
  if (r.state === "indexing") return `… ${r.filename}: Page ${r.page}/${r.total_pages}`;
  if (r.state === "saving") return `… ${r.filename}: Saving`;
  if (r.status === "duplicate") {
    return r.indexed_as === r.filename
      ? `✓ ${r.filename}: Ready (already indexed${r.pdf_saved ? "; its pages can be opened now" : ""}).`
      : `✓ ${r.filename}: Ready (same content is already indexed as ${r.indexed_as}).`;
  }
  let text = `✓ ${r.filename}: Ready, ${r.chunks_added} chunks indexed`;
  if (r.status === "replaced") text += " (replaced the older version)";
  if (r.pages_without_text) text += `; ${r.pages_without_text} page(s) had no readable text`;
  return text + ".";
}

resetBtn.addEventListener("click", async () => {
  if (!confirm("Clear your knowledge base? This removes all your indexed documents. Your chats stay.")) return;
  setBusy(true);
  setStatus("Clearing...");
  try {
    const { res, data } = await api("/reset", { method: "POST" });
    if (!res.ok) {
      setStatus(data.error || "Could not clear the knowledge base.", true);
      return;
    }
    clearTimeout(pollTimer);
    pollId++;
    activeJobs.clear();
    renderDocList([]);
    setStatus("Knowledge base cleared.");
    markRemovedFiles([]);
  } catch (e) {
    setStatus("Could not reach the server.", true);
  } finally {
    setBusy(false);
  }
});

// ---- Chat list ----
let chats = [];      // the loaded part of the list, last used first
let nextChats = null; // cursor of the next part

startChats();

// Opens the chat from the address (after a refresh), or else the latest one.
async function startChats() {
  const mine = view;
  try {
    await refreshChats();
  } catch (e) {
    chatListNote.textContent = "Could not load your chats. Refresh the page.";
    return;
  }
  if (mine !== view || view.writing) return; // the user was faster
  const id = location.hash.slice(1) || chats[0]?.id;
  if (id) openChat(id);
}

// Loads the newest part again. Older parts that were already loaded stay.
async function refreshChats() {
  const { res, data } = await api("/chats");
  if (!res.ok) throw new Error(data.error);
  const last = data.chats.at(-1);
  const older = data.next ? chats.filter(c => c.updated_at < last.updated_at && !data.chats.some(d => d.id === c.id)) : [];
  if (!older.length) nextChats = data.next;
  chats = [...data.chats, ...older];
  renderChatList();
}

function renderChatList() {
  chatList.replaceChildren(...chats.map(chat => {
    const li = document.createElement("li");
    const open = chatButton("chat-open", chat.title, chat.title, () => openChat(chat.id));
    if (chat.id === view.id) {
      li.className = "current";
      open.setAttribute("aria-current", "true");
    }
    li.append(
      open,
      chatButton("chat-rename", "\u270E", `Rename ${chat.title}`, () => renameChat(chat)),
      chatButton("chat-delete", "\u2715", `Delete ${chat.title}`, () => deleteChat(chat)),
    );
    return li;
  }));
  chatListNote.textContent = chats.length ? "" : "No saved chats yet";
  moreChatsBtn.hidden = !nextChats;
  deleteChatsBtn.hidden = !chats.length;
  chatTitle.textContent = view.id ? chats.find(c => c.id === view.id)?.title || view.title || "" : "New chat";
}

function chatButton(className, text, label, onClick) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = className;
  button.textContent = text;
  button.title = label;
  button.setAttribute("aria-label", label);
  button.addEventListener("click", onClick);
  return button;
}

moreChatsBtn.addEventListener("click", async () => {
  moreChatsBtn.disabled = true;
  try {
    const { res, data } = await api(`/chats?before=${encodeURIComponent(nextChats)}`);
    if (!res.ok) throw new Error(data.error);
    chats.push(...data.chats.filter(d => !chats.some(c => c.id === d.id)));
    nextChats = data.next;
    renderChatList();
  } catch (e) {
    chatListNote.textContent = "Could not load more chats. Try again.";
  } finally {
    moreChatsBtn.disabled = false;
  }
});

async function renameChat(chat) {
  const title = prompt("New title for this chat:", chat.title);
  if (title === null) return;
  const data = await changeChats(`/chats/${chat.id}/rename`, { title });
  if (!data) return;
  chats = chats.map(c => c.id === chat.id ? { ...c, title: data.chat.title } : c);
  if (view.id === chat.id) view.title = data.chat.title;
  renderChatList();
}

async function deleteChat(chat) {
  if (!confirm(`Delete the chat "${chat.title}"? Your PDFs stay.`)) return;
  if (!await changeChats(`/chats/${chat.id}/delete`)) return;
  chats = chats.filter(c => c.id !== chat.id);
  if (view.id !== chat.id) renderChatList();
  else if (chats.length) openChat(chats[0].id);
  else newChat();
}

deleteChatsBtn.addEventListener("click", async () => {
  if (!confirm("Delete all your chats? This cannot be undone. Your PDFs stay.")) return;
  if (!await changeChats("/chats/delete-all")) return;
  chats = [];
  nextChats = null;
  newChat();
});

// Sends a change. Shows the problem and returns null if it did not work.
async function changeChats(url, body = {}) {
  try {
    const { res, data } = await api(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.ok) return data;
    if (!data.login) alert(data.error || "Something went wrong.");
  } catch (e) {
    alert("Could not reach the server. Try again.");
  }
  return null;
}

// On small screens the list is a drawer.
function showMenu(open) {
  chatListPanel.classList.toggle("open", open);
  menuBtn.setAttribute("aria-expanded", open);
}
menuBtn.addEventListener("click", () => showMenu(!chatListPanel.classList.contains("open")));
document.getElementById("chat-backdrop").addEventListener("click", () => showMenu(false));
document.addEventListener("keydown", e => {
  if (e.key !== "Escape" || !chatListPanel.classList.contains("open")) return;
  showMenu(false);
  menuBtn.focus();
});

// ---- Opening a chat ----
newChatBtn.addEventListener("click", () => {
  newChat();
  questionInput.focus();
});
window.addEventListener("hashchange", () => {
  const id = location.hash.slice(1);
  if (id && id !== view.id) openChat(id);
});

function setView(id) {
  clearTimeout(view.timer);
  view = { id, writing: false };
  setAddress();
  showMenu(false);
  updateButtons();
  renderChatList();
  return view;
}

// The chat id in the address keeps the same chat open after a refresh.
function setAddress() {
  history.replaceState(null, "", view.id ? `#${view.id}` : location.pathname);
}

function newChat() {
  setView(null);
  chatWindow.replaceChildren(chatEmpty);
}

async function openChat(id) {
  const mine = setView(id);
  mine.writing = true; // no question before the chat is shown
  updateButtons();
  chatWindow.replaceChildren(textLine("Loading..."));
  let data;
  try {
    data = await getChat(id);
  } catch (e) {
    if (mine !== view) return;
    mine.writing = false;
    updateButtons();
    chatWindow.replaceChildren(textLine("Could not load this chat."), retryButton(() => openChat(id)));
    return;
  }
  if (mine !== view) return;
  if (!data) {
    newChat();
    chatWindow.replaceChildren(textLine("Chat not found."));
    refreshChats().catch(() => {});
    return;
  }
  showChat(mine, data);
}

// Returns null if the chat does not exist.
async function getChat(id, before = "") {
  const { res, data } = await api(`/chats/${encodeURIComponent(id)}?before=${before}`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(data.error);
  return data;
}

function showChat(mine, data) {
  mine.title = data.chat.title;
  mine.lastMessage = data.messages.at(-1)?.id;
  renderChatList();
  chatWindow.replaceChildren(...data.messages.map(renderMessage));
  if (data.more) addEarlierButton(mine, data.messages[0].id);
  scrollDown();
  watch(mine, data.messages);
}

function addEarlierButton(mine, before) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn-small load-earlier";
  button.textContent = "Load earlier messages";
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      const data = await getChat(mine.id, before);
      if (mine !== view || !data) return;
      const fromBottom = chatWindow.scrollHeight - chatWindow.scrollTop;
      button.replaceWith(...data.messages.map(renderMessage));
      if (data.more) addEarlierButton(mine, data.messages[0].id);
      chatWindow.scrollTop = chatWindow.scrollHeight - fromBottom;
    } catch (e) {
      button.disabled = false;
      button.textContent = "Could not load. Try again";
    }
  });
  chatWindow.prepend(button);
}

// Answers that are still being written on the server (after a refresh or after
// coming back to a chat) are loaded again every second until they are finished.
function watch(mine, messages) {
  mine.writing = messages.some(m => m.writing);
  updateButtons();
  if (!mine.writing) return;
  mine.timer = setTimeout(async () => {
    let data;
    try {
      data = await getChat(mine.id);
    } catch (e) {
      if (mine === view) watch(mine, messages); // try again
      return;
    }
    if (mine !== view) return;
    if (!data) return newChat();
    const follow = nearBottom();
    for (const m of data.messages) {
      if (messages.some(old => old.id === m.id && old.writing)) {
        chatWindow.querySelector(`[data-id="${m.id}"]`)?.replaceWith(renderMessage(m));
      }
    }
    if (follow) scrollDown();
    watch(mine, data.messages);
  }, 1000);
}

// ---- Asking ----
chatForm.addEventListener("submit", async e => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question || busy || view.writing) return;

  // Everything below only touches this message and "mine". If another chat is
  // opened meanwhile, the message is no longer on the page and nothing is mixed.
  const mine = view;
  const asked = { question, answer: "", writing: true, sources: [], time: Date.now() / 1000 };
  let shown = renderMessage(asked);
  if (!chatWindow.querySelector(".msg")) chatWindow.replaceChildren();
  chatWindow.append(shown);
  scrollDown();
  questionInput.value = "";
  mine.writing = true;
  updateButtons();

  let bubble = null; // the answer, once its first words have arrived
  let saved = false;
  const onSaved = result => {
    if (saved || !result.chat) return;
    saved = true;
    asked.id = shown.dataset.id = mine.lastMessage = result.message;
    if (mine === view) {
      mine.id = result.chat.id;
      mine.title = result.chat.title;
      setAddress();
    }
    refreshChats().catch(() => {});
  };
  const show = message => {
    const follow = nearBottom();
    const next = renderMessage(message);
    shown.replaceWith(next);
    shown = next;
    if (mine === view && follow) scrollDown();
  };

  try {
    const res = await send("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, chat_id: mine.id }),
    });
    let result = null;
    if ((res.headers.get("Content-Type") || "").startsWith("application/x-ndjson")) {
      result = await readAnswer(res, event => {
        onSaved(event);
        if (!bubble) {
          bubble = shown.querySelector(".bubble.bot");
          bubble.replaceChildren();
        }
        const follow = nearBottom();
        asked.answer += event.text;
        bubble.append(event.text);
        if (mine === view && follow) scrollDown();
      });
    } else {
      result = await res.json();
    }
    applyReply(result);
    onSaved(result);
    const error = result.error || (res.ok ? null : "Something went wrong.");
    show({ ...asked, ...result, answer: result.answer ?? asked.answer, error, writing: false });
    mine.writing = false;
    updateButtons();
  } catch (err) {
    show({ ...asked, writing: false, error: "The connection was lost. Trying to reconnect..." });
    recover(mine, asked, show);
  }
});

// After a lost connection: the server keeps writing and saves the answer, so show
// what it has as soon as it can be reached.
async function recover(mine, asked, show) {
  const known = new Set(chats.map(c => c.id));
  const before = asked.id ? asked.id - 1 : mine.lastMessage || 0;
  while (mine === view) {
    await new Promise(resolve => setTimeout(resolve, 2000));
    try {
      if (!mine.id) await refreshChats();
      const id = mine.id || chats.find(c => !known.has(c.id))?.id;
      const data = id ? await getChat(id) : null;
      if (mine !== view) return;
      const last = data?.messages.at(-1);
      if (last && last.question === asked.question && last.id > before) {
        mine.id = id;
        setAddress();
        showChat(mine, data);
        return;
      }
      show({ ...asked, writing: false, error: "The connection was lost and the question was not saved. Please ask again." });
      break;
    } catch (e) { /* still not reachable */ }
  }
  mine.writing = false;
  updateButtons();
}

// Reads the reply line by line: {text} for each piece of the answer (the first one
// also names the chat), then the final result, which is returned. Throws if the connection ends before that.
async function readAnswer(res, onPiece) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) throw new Error("The reply ended early");
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      if ("text" in event) onPiece(event);
      else return event;
    }
  }
}

function scrollDown() {
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function nearBottom() {
  return chatWindow.scrollHeight - chatWindow.scrollTop - chatWindow.clientHeight < 60;
}

function textLine(text) {
  const p = document.createElement("p");
  p.className = "chat-empty";
  p.textContent = text;
  return p;
}

function retryButton(onClick) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn-small load-earlier";
  button.textContent = "Try again";
  button.addEventListener("click", onClick);
  return button;
}

// One question with its answer. All texts are set as plain text, never as HTML.
function renderMessage(m) {
  const box = document.createElement("div");
  box.className = "msg";
  if (m.id) box.dataset.id = m.id;

  const question = addBubble(box, "user", m.question);
  const time = document.createElement("div");
  time.className = "msg-time";
  time.textContent = new Date(m.time * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  question.append(time);

  if (m.writing && !m.answer) {
    addBubble(box, "bot", "").innerHTML = `<div class="typing"><div class="typing-label">Searching your documents...</div><span></span><span></span><span></span></div>`;
    return box;
  }
  const failed = m.error && !m.answer;
  const answer = addBubble(box, "bot", failed ? m.error : m.answer);
  if (failed) answer.classList.add("error");
  else if (m.error) addNote(answer, `${m.error} The text above is incomplete.`);
  else if (m.writing) addNote(answer, "Still writing...", "writing");
  else if (m.sources?.length) addSources(answer, m.sources);
  else answer.classList.add("no-context");
  return box;
}

function addBubble(box, role, text) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;
  const bubble = document.createElement("div");
  bubble.className = `bubble ${role}`;
  bubble.textContent = text;
  row.appendChild(bubble);
  box.appendChild(row);
  return bubble;
}

function addNote(bubble, text, kind = "") {
  const note = document.createElement("div");
  note.className = `bubble-note ${kind}`;
  note.textContent = text;
  bubble.appendChild(note);
}

function addSources(bubble, sources) {
  const strip = document.createElement("div");
  strip.className = "citation-strip";
  strip.innerHTML = `<span class="citation-label">Sources</span>`;

  sources.forEach(src => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "citation-chip";
    chip.textContent = `${src.filename} — page ${src.page}`;

    // Shown only if the PDF cannot be opened.
    const snippet = document.createElement("div");
    snippet.className = "citation-snippet";

    chip.source = src;
    if (src.removed) markRemoved(chip);

    chip.addEventListener("click", async () => {
      if (snippet.classList.contains("open")) {
        snippet.classList.remove("open");
        return;
      }
      chip.disabled = true;
      const problem = await openSource(src);
      if (src.removed) return markRemoved(chip);
      chip.disabled = false;
      if (problem) {
        snippet.textContent = src.snippet ? `${problem}\n\n${src.snippet}` : problem;
        snippet.classList.add("open");
      }
    });

    strip.appendChild(chip);
    strip.appendChild(snippet);
  });
  bubble.appendChild(strip);
}

// The PDF of this source is gone: its text must not stay on the page either.
function markRemoved(chip) {
  const src = chip.source;
  src.removed = true;
  src.snippet = null;
  chip.disabled = true;
  chip.classList.add("removed");
  chip.textContent = `${src.filename} — page ${src.page} · PDF removed`;
  if (chip.nextElementSibling) {
    chip.nextElementSibling.textContent = "";
    chip.nextElementSibling.classList.remove("open");
  }
}

// Called with the user's current files, to update the sources that are shown.
let currentFiles = new Set();
function markRemovedFiles(files) {
  const now = new Set(files);
  for (const chip of document.querySelectorAll(".citation-chip")) {
    const file = chip.source.file;
    if (currentFiles.has(file) && !now.has(file)) markRemoved(chip);
  }
  currentFiles = now;
}

// Opens the PDF at the page of a source. Returns a message if that is not possible.
async function openSource(src) {
  try {
    // Ask for one byte first, to get the server's message if there is no PDF.
    const res = await fetch(`/pdf/${encodeURIComponent(src.file)}`, { headers: { Range: "bytes=0-0" } });
    if (!res.ok) {
      const data = await res.json();
      applyReply(data);
      if (data.removed) src.removed = true;
      return data.error;
    }
    await res.arrayBuffer();
    const { openViewer } = await import("/static/viewer.mjs");
    openViewer(src);
    return null;
  } catch (e) {
    return "Could not open the PDF. Check the connection and try again.";
  }
}
