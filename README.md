# DocMind (cloud version)

Ask questions about your own PDFs. Every answer comes only from the uploaded documents and
links to the exact page. This branch runs for free on **Render** (web server) and **Supabase**
(database and files). The version for your own PC is on the `main` branch.

- Signup with admin approval, private documents and chats for every user
- Streaming answers with sources; a click opens the PDF page and highlights the text
- Meaning search and exact keyword search together (also codes such as CS-3451)
- Daily question limits per user and for the whole app
- Saved chats

## How it works

| Part | Where |
|---|---|
| Website, embedding model (small local ONNX model, no PyTorch) | Render |
| Users, limits, chats, upload queue, text and vectors (pgvector) | Supabase Postgres |
| Original PDFs | private Supabase Storage bucket |
| Answers | Google Gemini (or Groq) |

Uploads are indexed page by page. If the server sleeps or restarts, indexing goes on after the
last saved page. A file is used for answers only when it is complete. Questions go first:
indexing pauses while an answer is being written.

Only the question and the matching pieces of text are sent to Gemini.

## Limits

| | Default | Variable |
|---|---|---|
| Questions per user and day (midnight India time) | 80 | `USER_DAILY_QUESTIONS` |
| Questions of the whole app per day (midnight US Pacific) | 450 | `APP_DAILY_QUESTIONS` |
| One upload | 10 MB | `MAX_UPLOAD_MB` |
| Pages per PDF | 200 | `MAX_PAGES_PER_PDF` |
| PDFs per user | 10 | `MAX_PDFS_PER_USER` |
| PDF storage per user | 50 MB | `MAX_STORAGE_MB_PER_USER` |
| PDF storage of the whole app (Supabase free: 1 GB) | 900 MB | `MAX_APP_STORAGE_MB` |
| Database size for new uploads (Supabase free: 500 MB) | 400 MB | `MAX_DATABASE_MB` |
| Login session | 12 hours | `SESSION_HOURS` |

Fixed: 5 wrong passwords lock a username for 15 minutes; 25 wrong logins from one address
pause that address for 15 minutes; 10 signups per hour from one address, 40 in total.

What the free plans mean:

- Render sleeps after 15 minutes without visitors. The next visit takes about a minute.
- Render's free CPU is very small, so indexing a long PDF can take many minutes.
- Supabase pauses a project after about a week without use. Restore it in the dashboard.
- There is no automatic backup. Use `backup.py`.

## Set up

### 1. Supabase

1. Create a project, region **Southeast Asia (Singapore)**. Save the database password.
2. **Connect** (top of the page) > **Session pooler**: copy the address with port 5432 and put
   your password in place of `[YOUR-PASSWORD]`. This is `DATABASE_URL`.
3. **Project Settings > Data API**: copy the project URL. This is `SUPABASE_URL`.
4. **Project Settings > API Keys**: copy a **secret key** (`sb_secret_...`). This is
   `SUPABASE_SECRET_KEY`. Do not use the publishable key.

Tables and the private bucket are created at the first start. Create nothing by hand.

### 2. Render

1. Push the branch `cloud-hosting` to GitHub.
2. In Render: **New > Blueprint**, choose the repository and the branch `cloud-hosting`.
   Render reads `render.yaml` (free plan, Singapore).
3. Fill in the values it asks for:

| Variable | Value |
|---|---|
| `DATABASE_URL` | Supabase session pooler address with your password |
| `SUPABASE_URL` | `https://<project>.supabase.co` |
| `SUPABASE_SECRET_KEY` | the secret key (`sb_secret_...`) |
| `GEMINI_API_KEY` | your key from Google AI Studio |

`SECRET_KEY` is made by Render. The other variables are already set in `render.yaml`.
Never set `ALLOW_HTTP` on Render: it is only for the tests.

### 3. The first admin, from your PC

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Fill in `DATABASE_URL`, `SUPABASE_URL` and `SUPABASE_SECRET_KEY` in `.env`, then:

```powershell
.\venv\Scripts\python.exe create_admin.py
```

## Backup

```powershell
.\venv\Scripts\python.exe backup.py
```

It saves all tables and PDFs in `backups\docmind-<date>`. PDFs that an older backup already has
are copied from there. Run it about once a week. A backup contains users' documents, chats and
password hashes: keep it private, and delete old ones yourself.

To restore, create a new Supabase project, put its values into `.env` and run:

```powershell
.\venv\Scripts\python.exe backup.py restore backups\docmind-<date>
```

It refuses a database that already has users. Everybody must log in again afterwards.

## Security

- The user always comes from the login session, and every query is limited to that user.
- All tables are in a private schema with row level security and no policies. Supabase's public
  API does not serve it. The bucket is private. PDFs reach the browser only through the app.
- Keys are only environment variables of the server. They are never sent to the browser or logged.
- Cookies are HTTPS only. Passwords are stored as scrypt hashes. Addresses for the login limits
  are stored only as keyed hashes and are deleted after the pause.

## Tests

The tests need a separate Supabase project. Put its values into `.env.cloud` as
`TEST_DATABASE_URL`, `TEST_SUPABASE_URL` and `TEST_SUPABASE_SECRET_KEY`. Every run makes its own
schema and bucket and deletes them at the end. The LLM is a fake, so no quota is used.

```powershell
.\venv\Scripts\python.exe -m pip install requests
.\venv\Scripts\python.exe download_model.py
.\venv\Scripts\python.exe tests\test_app.py
.\venv\Scripts\python.exe tests\test_chats.py
.\venv\Scripts\python.exe tests\test_cloud.py
```

Run at most two of them at the same time: the free database allows 15 connections.

## Files

| File | Content |
|---|---|
| `app.py` | web pages, chat, LLM calls |
| `accounts.py` | users, login, limits |
| `documents.py` | uploads, queue, indexing, search |
| `chats.py` | saved chats |
| `keywords.py` | keyword search |
| `embedder.py`, `download_model.py` | the embedding model |
| `db.py`, `storage.py` | Supabase |
| `create_admin.py`, `backup.py` | tools for your PC |
| `render.yaml` | settings for Render |

## Interview talking points

- **Why RAG instead of fine-tuning**: fine-tuning a model on your docs
  is expensive, slow, and needs retraining every time documents
  change. RAG just re-indexes new documents into the vector store —
  instant, free, and always up to date.
- **Why local embeddings instead of an embeddings API**: no per-call
  cost, no rate limits, and it fits into a free 512 MB server —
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
- **Free hosting**: the server can restart at any time and keeps nothing on its own disk. The
  queue is in Postgres, each page is saved together with the progress, and a file becomes
  visible in one transaction.
