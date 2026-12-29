# DocMind — RAG Chatbot (Custom Knowledge Assistant)

Upload your own PDFs (college notes, manuals, company docs) and ask
questions about them. Every answer is generated **only** from what's
inside your documents, and shows exactly which file and page it came
from. If the answer isn't in your documents, it says so instead of
guessing.

Several people can use one running app. Everyone has an account that the
admin approves, a private knowledge base, private saved chats and a daily question
limit.

This is a real Retrieval-Augmented Generation (RAG) pipeline — the
same architecture used in production AI assistants — built with free
tools only.

## How it works

```
PDF upload
   │
   ▼
Extract text per page (pypdf)
   │
   ▼
Split into ~800-character chunks (LangChain text splitter)
   │
   ▼
Turn each chunk into a vector (free local embedding model:
sentence-transformers/all-MiniLM-L6-v2 on ONNX Runtime — runs on your CPU,
no API needed)
   │
   ▼
Store vectors + text + {filename, page, file hash} in the user's own ChromaDB
collection (persisted to disk)

Question asked
   │
   ▼
Embed the question the same way
   │
   ▼
Search the user's own chunks twice: by meaning (ChromaDB) and by exact
keywords (SQLite FTS5), and combine both into the 6 best chunks
   │
   ▼
Label each chunk with an ID and send question + chunks to a free LLM API
(Gemini or Groq), which returns JSON in this order: found / used_ids / answer
   │
   ▼
Validate the used IDs in the backend, then stream the answer to the chat, then
show only the file/page of those chunks, taken from the stored metadata
   │
   ▼
Click a source: the saved PDF opens at that page with the text highlighted
```

## Project structure

```
rag-chatbot/
├── app.py                 # Flask routes, RAG pipeline, upload queue, server
├── accounts.py            # users, sessions and daily limits (SQLite)
├── chats.py               # saved chats (SQLite)
├── keyword_index.py       # exact keyword search and its combination with meaning search
├── pdf_store.py           # saved original PDFs, one private folder per user
├── create_admin.py        # creates an admin account in the terminal
├── requirements.txt
├── .env.example           # copy to .env and add your free API key
├── .env                   # your key and settings; never committed
├── templates/             # login, signup, change password, chat, admin
├── static/                # style.css, script.js, admin.js, viewer.mjs, pdfjs/ (PDF.js)
├── tests/                 # end-to-end tests with a fake LLM
├── uploads/               # unused placeholder (files processed in-memory)
├── docmind.db             # accounts and chats — created automatically, never committed
├── pdf_files/             # users' PDFs — created automatically, never committed
└── chroma_db/             # vector database — created automatically at runtime
```

## Setup

### 1. Install dependencies

Windows PowerShell, from the folder that contains `app.py`:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

(macOS/Linux: `python3 -m venv venv`, then `venv/bin/python -m pip install -r requirements.txt`.)

This installs LangChain, ChromaDB, and sentence-transformers — it's a
bigger install than a plain Flask app (a few minutes, ~1–2 GB with
PyTorch as a dependency of sentence-transformers). That's normal for a
local-embeddings RAG project.

### 2. Get a free LLM API key (pick ONE)

**Option A — Google Gemini (default)**
1. Go to https://aistudio.google.com/apikey
2. Sign in with Google, create an API key

**Option B — Groq**
1. Go to https://console.groq.com/keys
2. Sign up free, create an API key

### 3. Configure your `.env`

```powershell
Copy-Item .env.example .env
```

Open `.env` and paste your key:
```
LLM_PROVIDER=gemini
GEMINI_API_KEY=xxxxxxxxxxxxxxxx
GEMINI_MODEL=gemini-3.5-flash-lite
```
(or set `LLM_PROVIDER=groq` and fill `GROQ_API_KEY` instead)

Providers retire models from time to time. If the app says a model is not
available, pick a current one from the
[Gemini](https://ai.google.dev/gemini-api/docs/models) or
[Groq](https://console.groq.com/docs/models) model list, change
`GEMINI_MODEL` / `GROQ_MODEL` in `.env`, and restart the app.

| Setting | Default | Meaning |
|---|---|---|
| `HOST` | `127.0.0.1` | `0.0.0.0` also allows other devices on the same WiFi |
| `PORT` | `5000` | |
| `USER_DAILY_QUESTIONS` | `80` | per user, resets at midnight India time |
| `APP_DAILY_QUESTIONS` | `450` | whole app, resets at midnight US Pacific time |
| `MAX_PDFS_PER_USER` | `20` | |
| `MAX_UPLOAD_MB` | `40` | per upload |
| `MAX_STORAGE_MB_PER_USER` | `300` | saved PDFs of one user |
| `SESSION_HOURS` | `12` | users log in again after this time |
| `SECRET_KEY` | random | signs the login cookies; filled in by the app if empty |
| `CHROMA_DIR`, `DB_PATH`, `PDF_DIR` | next to `app.py` | where the data is stored |

Restart the app after changing `.env`.

### 4. Create the admin

```powershell
.\venv\Scripts\python.exe create_admin.py
```

It asks for a username and a password (hidden while you type). This is the only
way to create an admin. The first admin also gets the documents that the older
single-user version stored in `chroma_db/`. If an admin forgets the password,
create a second admin with this command and reset the first one's password on
the admin page.

### 5. Run it

```powershell
.\venv\Scripts\python.exe app.py
```

First run will download the local embedding model (~90MB, needs
internet once, then works fully offline for embeddings). Startup can take
a minute or more on a slow disk. Wait for
"DocMind is running", then open:
```
http://127.0.0.1:5000
```

The app runs on Waitress as one process with several threads. Start only one
copy; a second one on the same port refuses to start.

### 6. Same-WiFi use (optional)

1. Set `HOST=0.0.0.0` in `.env` and restart. The app prints the address to open
   on other devices.
2. Allow port 5000 on private networks only. Run this once in PowerShell **as
   administrator**:
   ```powershell
   New-NetFirewallRule -DisplayName "DocMind 5000" -Direction Inbound -Protocol TCP -LocalPort 5000 -Action Allow -Profile Private
   ```
   To undo it: `Remove-NetFirewallRule -DisplayName "DocMind 5000"`
3. The WiFi must be marked as a private network in Windows.

The connection is plain HTTP, so use this only on a WiFi you trust.

## Accounts

- **Sign up** creates a pending account. It can log in after the admin approves it.
- Five wrong passwords lock the login of that username for 15 minutes.
- **Admin page**: approve, reject, block, unblock and delete users, reset a
  password, change a daily limit. It shows question and PDF counts, but no
  chats, questions, file names or PDF text.
- A password reset shows a temporary password once. The user must change it at
  the next login.
- Blocking, resetting or deleting ends the user's sessions at once. Deleting also
  removes their documents, saved PDFs, chats, usage and queued files. The last admin cannot be
  blocked or deleted.

A question counts only once, and only if the LLM call succeeded; "couldn't find that" counts,
a failed call (also one that fails in the middle of an answer) or a question
without documents does not. Leaving the page during an answer still counts.

**Privacy**: Questions and matching PDF text are sent to Google Gemini. On the
free plan Google may use them to improve its products. Do not upload
confidential files.

## Usage

1. Log in, then drag & drop (or click to browse) one or more PDFs into the left panel
2. Files are indexed in the background, one after another. When several users
   are waiting, they take turns, one file each, and see their queue position. Each file shows
   its progress ("Page 40/100"), then "Ready" or the reason it was rejected.
   One bad file does not stop the others, and you can keep asking questions
3. Ask a question in the chat box
4. The answer is written into the chat as it arrives, with a **Sources** strip
   underneath. Click a source to open the PDF at that page with the source text
   highlighted. If the text cannot be matched, the page opens with the text above it
5. Ask something not covered in your PDFs — it will honestly say it
   couldn't find that in the documents, instead of making something up

A file is used for answers only when it shows "Ready". If the app stops while
a file is being indexed, its partial data is deleted at the next start; upload
that file again.

Uploading the same file again adds nothing. Uploading a changed file with
the same name replaces the older version. The limits are 40 MB
per upload, 20 PDFs and 300 MB of PDFs per user.

Documents that were indexed before PDFs were saved show "Upload this PDF again
to view the page". Uploading the same file again saves the PDF without indexing
it a second time.

Use **Clear knowledge base** to wipe your own documents and start over with a
different set. Your chats and other users are not affected.

### Saved chats

- Every question is saved with its answer, sources and time. Chats are still there
  after logout, refresh and restart. After login the latest chat opens.
- **+ New chat** starts an empty chat. It is saved with its first question, which also
  becomes the title. Questions refused by a limit are not saved.
- The list shows the last used chat first. ✎ renames and ✕ deletes a chat;
  **Delete all chats** is below the list. On a phone, ☰ opens the list.
- All your chats use the same PDFs. Deleting chats does not delete PDFs and does
  not give back questions of today.
- If a PDF is replaced or cleared, old answers stay, their saved text snippets are
  deleted, and the source shows "PDF removed". The answers themselves can still
  contain text from that PDF; delete the chat to remove them.
- An answer is written and saved on the server, also if you open another chat,
  refresh or lose the connection. If the app itself stops, the answer is marked as
  incomplete, and the question stays counted.
- Each question is answered on its own. Earlier messages of the chat are not sent
  to the LLM.

## Customizing

- **Chunk size / overlap**: `CHUNK_SIZE` / `CHUNK_OVERLAP` in `app.py`
  — smaller chunks = more precise retrieval but less surrounding
  context per chunk.
- **How many chunks retrieved per question**: `TOP_K` in `app.py`.
- **Switch LLM provider**: just change `LLM_PROVIDER` in `.env`.
- **Embedding model**: `OnnxEmbeddings` in `app.py` is written for
  `sentence-transformers/all-MiniLM-L6-v2` (256-token limit, mean pooling).
  For another model, check those settings and re-index all documents.

## Notes on the current approach

- Embeddings run **locally and free** (no API cost, no rate limit) —
  only the final answer-generation step calls an external LLM API.
- The vector database (`chroma_db/`) persists to disk, so documents
  stay indexed even after restarting the app — until you hit
  **Clear knowledge base**.
- Scanned/image-only PDFs have no text to extract, so they are
  rejected with a clear message. OCR is not supported.
- Empty, corrupt, password-protected and non-PDF files are also rejected
  with a message.
- The app listens on `127.0.0.1` by default, so other devices cannot reach it.
- Every user has a separate ChromaDB collection with a random name. The user is
  taken from the login session, never from the request.
- Windows keeps some vector files locked while the app runs. Files of a cleared
  or deleted knowledge base are emptied at once and removed at the next start.
- PDFs are saved under random names and sent only to their owner. The viewer uses
  a local copy of PDF.js without its script sandbox, so scripts inside a PDF never
  run. PDFs and chats are not encrypted on disk: whoever can use this computer can read them.
- The keyword index is built in memory from the user's own ChromaDB collection
  when it is first needed, so it needs no backup and no migration.
- ChromaDB's vector cache is enlarged at startup on Windows. With its default size,
  search could fail ("Nothing found on disk") when several users had documents.
- Loading the embedding model and connecting to the LLM happen at startup, not on
  the first question. Most of the remaining waiting time is the LLM itself.

## Backup

At the first start after the update to saved chats, the app copies the old
`docmind.db` to `backups/docmind-before-chats-<date>.db` before it adds the new
tables. Existing users, limits and PDFs stay as they are.

`docmind.db`, `chroma_db/` and `pdf_files/` belong together. Stop the app first
(Ctrl+C), then copy all three:

```powershell
$b = "backups\docmind-" + (Get-Date -Format yyyy-MM-dd-HHmm)
New-Item -ItemType Directory $b
Copy-Item docmind.db* $b
Copy-Item chroma_db -Recurse $b
if (Test-Path pdf_files) { Copy-Item pdf_files -Recurse $b }
```

To restore, stop the app, move the current three away, and copy all three back
from the same backup. Do not mix backups of different days. Backups contain the
private files and chats of all users, so keep them in a safe place. `.env` has your API key;
back it up separately.

## Tests

```powershell
.\venv\Scripts\python.exe tests\test_app.py
```

The tests start the real server with a temporary database and a fake LLM. They
do not touch your data or your API quota.

## Interview talking points

- **Why RAG instead of fine-tuning**: fine-tuning a model on your docs
  is expensive, slow, and needs retraining every time documents
  change. RAG just re-indexes new documents into the vector store —
  instant, free, and always up to date.
- **Why local embeddings instead of an embeddings API**: no per-call
  cost, no rate limits, works offline once the model is downloaded —
  good tradeoff for a project/demo scale.
- **Grounding / hallucination control**: the prompt explicitly
  instructs the model to answer only from retrieved context and to
  report "not found" rather than guess. The backend rejects any answer
  that cites no valid chunk ID, and PDF text is treated as untrusted data — a core RAG design
  decision worth explaining in an interview.
- **Chunking strategy**: chunking by page + fixed character window
  with overlap balances retrieval precision (small chunks = more exact
  matches) against context (some overlap prevents cutting a sentence
  or idea in half between two chunks).
- **Possible extensions**: OCR for
  scanned PDFs, multi-turn conversational memory,
  re-ranking retrieved chunks before sending to the LLM,
  showing a relevance/confidence score per source.
