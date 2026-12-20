# 🧠 AI Advisor Hub — LangChain + Hybrid RAG + Tool Calling + MCP + Multi-model + Streamlit

Five domain-specialised AI assistants in one polished Streamlit app, each grounded in its own **knowledge base (RAG)**
and equipped with **live tools** that do practical work:

| Assistant | Knowledge base (RAG) | Live tools it can call |
|---|---|---|
| 🧭 **Career Consultant** | WEF *Future of Jobs* report, career playbook | Live job postings (Remotive), ATS résumé ↔ job matcher |
| 🧑‍💻 **Technical Docs Assistant** | Official docs you index (URLs/PDFs) | PyPI/npm versions, Stack Overflow, GitHub repo health, "learn this docs page" |
| 📈 **Financial Advisor** | Investing principles, your reports/10-Ks | Live quotes, trend & risk analytics (RSI, SMA, drawdown, Sharpe), asset comparison + correlation, news, investment projections |
| 🩺 **Healthcare Information** | NIH/CDC/MedlinePlus material | MedlinePlus (NIH), FDA drug labels, FDA adverse-event stats, PubMed, BMI/BMR |
| ⚖️ **Legal Research Assistant** | Statutes, rules, contracts you upload | CourtListener case law, Federal Register, FRCP 6(a) deadline calculator |

All assistants also share: `search_knowledge_base`, `web_search`, `fetch_webpage`, `calculator`, `get_current_date`.

---

## ✅ Requirements checklist

| Requirement | Where it is implemented |
|---|---|
| **RAG — domain knowledge base** | `knowledge_base/<assistant>/` (curated notes + `sources.txt` with WEF, NIH/CDC, Cornell LII, official docs); upload/URL ingestion in the sidebar |
| **RAG — retrieval with embeddings** | `advisor/knowledge.py`: FastEmbed `BAAI/bge-small-en-v1.5` embeddings → Chroma vector DB (cosine), one collection per domain |
| **RAG — chunking + similarity search** | `RecursiveCharacterTextSplitter` (1,000 chars, 150 overlap, heading/paragraph-aware separators); top-k cosine similarity search **or** MMR (`RETRIEVAL_MODE`), with a relevance threshold (`MIN_RELEVANCE`) |
| **Tool calling — ≥ 3 tools** | ~20 tools; every assistant has 7–10 (see table above), e.g. live job search, résumé matcher, stock analytics, FDA labels, PubMed, case law, deadline calculator, calculator |
| **Tool calling — domain-relevant** | Data analysis (RSI/SMA/volatility/drawdown, correlation, keyword matching), calculations (investment projection, BMI/BMR, legal deadlines), API integrations (Remotive, Yahoo Finance, openFDA, MedlinePlus, PubMed, CourtListener, Federal Register, PyPI/npm, Stack Overflow, GitHub) |
| **Domain specialisation** | `advisor/personas.py`: per-domain system prompts, tool belts, knowledge collections, starter prompts and disclaimers |
| **Domain security measures** | `advisor/security.py` (section 6.7): input validation, PII redaction, prompt-injection blocking + untrusted-content fencing, SSRF-safe URLs, upload checks, rate limiting, per-domain guardrails (health emergencies, insider trading, forgery, fake credentials, malware, leaked secrets) |
| **LangChain + OpenRouter (OpenAI-compatible SDK)** | `advisor/providers.py`: `langchain_openai.ChatOpenAI(base_url="https://openrouter.ai/api/v1")` + LangChain `create_agent` (`advisor/agent.py`) |
| **Multi-model support (OpenAI, Anthropic, etc.)** | `advisor/providers.py` (section 6.8): OpenRouter, OpenAI, Anthropic, Google Gemini and local Ollama behind one `provider:model` spec; switch in the UI; automatic fallback model; side-by-side model comparison in the evaluation page |
| **Prompt-injection protection** | `advisor/injection.py` (section 6.9): 6 layers — normalising heuristic shield, LLM guard model, ingestion scanning, spotlighting, tool-call policy middleware, output guard with canary token; red-team benchmark in the Security lab page |
| **RAG evaluation (RAGAS or otherwise)** | `advisor/evaluation.py` (section 6.10): 33 golden Q&A items; retrieval metrics (hit rate, MRR, context precision, key-fact recall); LLM-as-judge (faithfulness, relevancy, correctness); RAGAS metrics; config comparison; dashboard page + CLI |
| **Proper error handling** | `friendly_error()` maps OpenAI-SDK errors (401/402/403/404/429/timeout/connection) to actionable messages; automatic retries; tool-loop step cap; every tool returns errors as text so the agent recovers; ingestion continues past bad files |
| **User input validation** | Chat messages (length, empty, control chars, spam), uploads (type, size, file signature), URLs, and every tool argument the LLM sends (tickers, dates, ranges, package/repo names) |
| **Intuitive Streamlit UI** | Assistant picker, starter prompts, streaming chat, export, knowledge-base manager |
| **Show context and sources** | "📚 knowledge-base passages used" (source, page, relevance, snippet) + "🌐 web / API sources consulted" on every answer |
| **Display tool call results** | A status card per tool call with its input and result (✅ success / ⚠️ failed) |
| **Progress indicators** | Live "Step n: <tool>…" indicator during agent runs, running status cards, progress bars for document indexing, spinner on first embedding-model load |

---

## 1. How the code maps to the architecture diagram

```
 User ──► Chatbot UI ──────────────────────────────► Response
 (you)    views/chat.py + ui.py                     (streamed markdown,
              │  ▲                                    tool cards, sources)
              ▼  │
             LLM  ── advisor/agent.py  (LangChain create_agent + any provider)
           ▲     │  \
           │     ▼   ──────────────► Tool Calling
   Vector Database                   advisor/tools/*.py
   advisor/knowledge.py (Chroma)     (job search, markets, FDA, PubMed,
           ▲                          case law, calculators …)
           │
   Knowledge Base
   knowledge_base/<assistant>/  (PDF, DOCX, TXT, MD, CSV, HTML, URLs)
```

| Diagram box | File(s) | Technology |
|---|---|---|
| User / Chatbot UI / Response | `app.py`, `views/chat.py`, `advisor/ui.py`, `.streamlit/config.toml` | Streamlit (chat, streaming, status cards, file upload) |
| LLM | `advisor/agent.py`, `advisor/providers.py`, `advisor/personas.py` | LangChain `create_agent` + OpenRouter / OpenAI / Anthropic / Gemini / Ollama |
| Vector Database | `advisor/knowledge.py` → `vectorstore/` | Chroma + FastEmbed (local, free embeddings) |
| Knowledge Base | `knowledge_base/<assistant>/` + `sources.txt` | LangChain document loaders + text splitter |
| Tool Calling | `advisor/tools/*.py` | LangChain `@tool` functions → free public APIs |

**One request, step by step:** you type a question → Streamlit sends it plus the chat history to the
**security checks** (validation, rate limit, injection check, PII redaction, domain guardrails) → agent →
the LLM decides which tools to call (usually `search_knowledge_base` first, then live tools) →
LangChain executes the tools and feeds results back → the LLM may call more tools → it writes a
cited answer → tokens stream into the UI, with a status card for every tool call and a panel showing
the retrieved knowledge-base passages.

---

## 2. Prerequisites

1. **Python 3.11, 3.12 or 3.13** — <https://www.python.org/downloads/>
   *Windows:* tick **"Add python.exe to PATH"** in the installer.
2. **VS Code** — <https://code.visualstudio.com/>
3. **An OpenRouter API key** — <https://openrouter.ai/keys> → *Create Key* (starts with `sk-or-`),
   and add a few dollars of credit at <https://openrouter.ai/settings/credits>.
4. *(Optional)* Git.

Check Python in a terminal:

```bash
python --version
```

(On macOS/Linux use `python3` if `python` is not found.)

---

## 3. Project structure

```
ai-advisor-hub/
├── app.py                     # entry point: sign-in gate, background sync, page navigation
├── views/                     # Streamlit pages
│   ├── login.py               # 🔐 sign in / create account
│   ├── chat.py                # 💬 Advisor chat (the chatbot UI)
│   ├── history.py             # 🗂️ conversation history + export
│   ├── help.py                # ❓ quick tour, App Guide chatbot, FAQ
│   ├── rag_explorer.py        # 🔬 step-by-step retrieval, embedding map, strategy comparison
│   ├── evaluation.py          # 📊 RAG evaluation (retrieval metrics, LLM judge, RAGAS)
│   ├── analytics.py           # 📈 usage, cost, quality, A/B tests, tools, security, health, users
│   ├── security_lab.py        # 🛡️ prompt-injection lab + benchmark
│   └── profile.py             # 👤 personalisation, languages, API keys, account & data
├── advisor/
│   ├── config.py              # settings from .env
│   ├── db.py                  # SQLite: users, keys, conversations, events, feedback, sync state
│   ├── auth.py / session.py   # accounts (bcrypt), roles, lockout, preferences; who is signed in
│   ├── keys.py                # per-user API keys, encrypted (Fernet), masked, validated
│   ├── quotas.py              # per-user rate limits, daily message quota, daily budget
│   ├── providers.py           # multi-model: OpenRouter, OpenAI, Anthropic, Gemini, Ollama
│   ├── agent.py               # LangChain agent + middleware (policy, citations, caps, fallback)
│   ├── chat_service.py        # one chat turn end to end (security → agent → usage → history)
│   ├── personas.py            # 5 assistants + the App Guide; personalisation prompt
│   ├── knowledge.py           # RAG: load → split → embed → Chroma; similarity/MMR/BM25/hybrid + traces
│   ├── kb_sync.py             # automatic KB updates: folder watch, URL refresh, RSS/Atom feeds
│   ├── run_context.py         # per-request citations, RAG traces, A/B strategy
│   ├── citations.py           # numbering of tool results + citation helpers
│   ├── experiments.py         # A/B testing of retrieval strategies (assignment, feedback, z-test)
│   ├── usage.py               # tokens & cost (pricing.json)
│   ├── observability.py       # JSON logs, events, health checks
│   ├── analytics.py           # dashboard queries
│   ├── history.py / export.py # conversation persistence; PDF, CSV, JSON, Markdown export
│   ├── i18n.py                # UI translations (5 languages), language detection
│   ├── mcp_client.py          # tools from remote/local MCP servers (mcp_servers.json)
│   ├── injection.py / security.py   # prompt-injection defence; validation, PII, SSRF, guardrails
│   ├── evaluation.py          # RAG evaluation
│   ├── chat_render.py / tool_charts.py / ui.py / model_picker.py   # UI rendering helpers
│   └── tools/                 # 24 tools (+ viz.py: chart data returned by tools)
├── mcp_servers/advisor_mcp.py # the app's tools served as MCP servers
├── knowledge_base/<assistant>/ # documents + sources.txt (URLs) + feeds.txt (RSS/Atom)
├── knowledge_base/_guide/     # user guide that powers the App Guide chatbot
├── scripts/                   # ingest.py, kb_sync.py, evaluate_rag.py, eval_injection.py
├── eval/                      # golden Q&A, red-team corpora, saved results
├── tests/                     # 79 offline tests (no API key needed)
├── pricing.json               # model prices for cost estimates (edit to your price list)
├── mcp_servers.json           # MCP servers whose tools the assistants can use
├── .vscode/  .streamlit/  requirements.txt  pytest.ini  .env.example
└── data/  logs/               # created at runtime: app.db, secret.key, app.log (git-ignored)
```

---

## 4. Step-by-step setup in VS Code

### Step 1 — Open the project
1. Put the `ai-advisor-hub` folder somewhere convenient (e.g. `Documents/`).
2. VS Code → **File → Open Folder…** → select `ai-advisor-hub`.
3. When prompted *"Do you want to install the recommended extensions?"* click **Install**
   (Python, Pylance, Python Debugger, Ruff, DotENV — listed in `.vscode/extensions.json`).

### Step 2 — Open the integrated terminal
**View → Terminal** (or <kbd>Ctrl</kbd>+<kbd>`</kbd>). All commands below run from the project root.

### Step 3 — Create a virtual environment

Windows (PowerShell):

```bash
python -m venv .venv
```

```bash
.venv\Scripts\Activate.ps1
```

> If PowerShell blocks the script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

macOS / Linux:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`. Then in VS Code press <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>P</kbd> →
**Python: Select Interpreter** → choose the one inside `.venv`.

### Step 4 — Install dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

This installs LangChain, the provider integrations (`langchain-openai` for OpenAI/OpenRouter, `langchain-anthropic`, `langchain-google-genai`, `langchain-ollama`), RAGAS, Chroma (vector DB), FastEmbed (local embeddings),
Streamlit, document loaders, yfinance and the search client. Takes 1–3 minutes.

### Step 5 — Configure your API key(s)
Copy the example env file:

Windows:

```bash
copy .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

Open `.env` and set a key for **at least one** provider (more = more models to choose and compare):

```
OPENROUTER_API_KEY=sk-or-v1-...   # one key, 300+ models (recommended starting point)
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
```

…or run models locally and free with [Ollama](https://ollama.com): install it, run `ollama pull llama3.1`,
and choose the *Ollama* provider (no key needed).

Then pick the default model as `provider:model`:

```
LLM_MODEL=openrouter:anthropic/claude-sonnet-4.5
```

Other examples: `openai:gpt-4o-mini`, `anthropic:claude-opus-5-5`, `google:gemini-2.5-flash`, `ollama:llama3.1`.
The model **must support tool calling**. You can switch provider and model at any time in the app under
⚙️ Model settings (or type a custom ID); model IDs change over time — if you get a 404, pick a current one.

Optional settings in the same file:
- `FALLBACK_MODEL` — backup model used automatically if the primary fails.
- `INJECTION_LLM_GUARD` (`always`/`suspicious`/`off`) and `INJECTION_GUARD_MODEL` — use a small, cheap model as the guard (e.g. `openai:gpt-4o-mini`).
- `EVAL_JUDGE_MODEL` — the judge used for RAG evaluation (prefer a strong model).
- `LLM_TEMPERATURE` (default 0.2), `LLM_MAX_TOKENS`, `MAX_AGENT_STEPS` (tool-loop cap).
- RAG: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVAL_K`, `RETRIEVAL_MODE` (`similarity`/`mmr`), `MIN_RELEVANCE`.
- Security: `REDACT_PII`, `BLOCK_PROMPT_INJECTION`, `RATE_LIMIT_PER_MINUTE`, `MAX_INPUT_CHARS`, `MAX_UPLOAD_MB`.
- Free API keys for higher rate limits (CourtListener, openFDA, NCBI/PubMed, GitHub). Everything works without them.

`.env` is in `.gitignore` — never commit it.

### Step 6 — Build the knowledge base (vector database)
Each assistant ships with starter notes in `knowledge_base/<assistant>/`, which the app indexes
automatically the first time you open that assistant. For **real value**, also index the authoritative
sources listed in each `sources.txt` (e.g. the full WEF Future of Jobs Report 2025 PDF):

```bash
python scripts/ingest.py --urls
```

or one assistant at a time:

```bash
python scripts/ingest.py --persona career --urls
```

What happens: each file/URL is loaded → split into ~1,000-character overlapping chunks → embedded
locally with `BAAI/bge-small-en-v1.5` (the ~70 MB model downloads once) → stored in Chroma under
`vectorstore/`, one collection per assistant. Re-running is safe: chunk IDs are content hashes, so
nothing is duplicated.

**Add your own documents** any time by either:
- dropping files into `knowledge_base/<assistant>/` and clicking **🔄 Re-index folder + sources.txt** in the sidebar,
- uploading in the sidebar (**Add documents → ➕ Add to knowledge base**),
- pasting a URL in the sidebar, or
- (Technical Docs) asking: *"Learn https://… "*.

Good sources to add:
- **Career:** full WEF *Future of Jobs* PDFs, LinkedIn Economic Graph / national labour statistics reports.
- **Tech docs:** official docs pages of the frameworks you use, migration guides, your internal READMEs.
- **Finance:** annual reports / 10-K filings, market outlook PDFs from asset managers.
- **Health:** clinical guidelines (WHO, NICE, CDC), MedlinePlus pages.
- **Legal:** statutes, court rules, contracts, case opinions, internal memos.

### Step 7 — Run the app
On first start you see a **sign-in page**: open **Create account** — the first account becomes the
administrator. (For a single-user local setup without login, set `AUTH_REQUIRED=false`.)
The sidebar is grouped into **Assistants** (chat, history, help), **Insights** (RAG explorer, RAG evaluation,
analytics, security lab) and **Account** (profile & API keys).
Either press **F5** and pick **"▶ Run AI Advisor Hub (Streamlit)"** (from `.vscode/launch.json` —
lets you set breakpoints in tools), or run:

```bash
streamlit run app.py
```

Your browser opens <http://localhost:8501>. Pick an assistant in the sidebar, click a starter
prompt or type a question. Watch the 🔧 tool cards appear as the agent works.

### Step 8 — Run the tests (optional, no API key needed)

```bash
python -m pytest -q
```

Strict Windows-portability mode (fails on any text file opened without an explicit encoding):

```bash
python -X warn_default_encoding -m pytest -q
```

They cover the provider registry (all five providers), the six injection-defence layers (including a red-team
corpus check and the tool-policy middleware inside a real agent loop), the RAG evaluation (dataset grounding,
metric maths, and the generate→judge pipeline with a fake model), the security layer (validation, PII redaction, injection detection, SSRF, uploads, rate limiting, guardrails), tool-argument validation, the calculator, résumé matcher, financial indicators, investment maths, holiday/deadline
logic, BMI, the full RAG ingest/search pipeline, and an end-to-end agent loop with a scripted fake LLM.
In VS Code you can also use the **Testing** sidebar (flask icon).

---

## 5. Using each assistant — example questions

**🧭 Career Consultant**
- "I'm an accountant worried about AI. Which growing roles fit my skills, and how do I pivot within 12 months?"
- Paste your résumé and a job description: "Score the match and tell me what to improve."
  → calls `match_resume_to_job`, then rewrites bullets.
- "What remote data-engineering jobs are open right now and what skills do they ask for?" → `search_jobs`.

**🧑‍💻 Technical Docs Assistant**
- "Learn https://docs.streamlit.io/develop/concepts/architecture/caching, then explain cache_data vs cache_resource."
- "What's the latest FastAPI version and is the project actively maintained?" → `get_package_info`, `get_github_repo_info`.
- Paste an error trace → `search_stackoverflow` + docs.

**📈 Financial Advisor**
- "Analyse NVDA over the last year." → `get_stock_quote`, `analyze_price_trend` (CAGR, volatility, drawdown, RSI, SMAs).
- "Compare VOO, QQQ, BND, GLD over 5 years." → returns, risk and a correlation matrix.
- "$5,000 now + $400/month for 25 years — three scenarios." → `investment_projection`.

**🩺 Healthcare Information**
- "Can I take ibuprofen with lisinopril?" → FDA label interactions section.
- "What does research say about intermittent fasting?" → PubMed.
- Emergency warning signs always trigger advice to call emergency services first.

**⚖️ Legal Research Assistant**
- "What's the test for fair use? Cite leading cases." → CourtListener + 17 U.S.C. § 107.
- "Served on 2026-12-15 — when is my answer due?" → `calculate_legal_deadline` (21 days, weekend/holiday roll-forward).
- Upload a contract → "Summarise the key risks."

---

## 6. How the code works (walkthrough)

### 6.1 Configuration — `advisor/config.py`
Loads `.env` with `python-dotenv` into a frozen `Settings` dataclass (OpenRouter model, temperature, chunk sizes,
retrieval mode/*k*/threshold, security limits, optional API keys).

### 6.2 RAG pipeline — `advisor/knowledge.py`
1. **Load:** `PyPDFLoader`, `Docx2txtLoader`, `CSVLoader`, plain text/Markdown, HTML → BeautifulSoup text, or a URL (web page or PDF).
2. **Split:** `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`, preferring Markdown headings and paragraphs as boundaries.
3. **Embed:** `FastEmbedEmbeddings` (ONNX, CPU-only, free).
4. **Store:** `Chroma` persisted to `vectorstore/`, cosine distance, **one collection per assistant** (`kb_career`, `kb_legal`, …) so assistants never retrieve each other's documents.
5. **Retrieve:** the query is embedded with the same model; `similarity_search_with_score` returns the top-k
   chunks by cosine similarity (or MMR for more diverse passages), converted to a 0–1 relevance score;
   chunks below `MIN_RELEVANCE` are dropped so weak matches don't mislead the model.
6. **URL safety:** URLs are validated (http/https only, no localhost/private IPs — SSRF protection) and
   downloads are size-capped.

### 6.3 Tools — `advisor/tools/*.py`
Each tool is a plain Python function decorated with LangChain's `@tool`. **The docstring and type
hints become the schema the LLM sees**, which is how it knows when and how to call each tool. Design rules
used throughout:
- Clear "use this when…" descriptions and documented arguments.
- Errors are **returned as text** (`tool_error`) so the agent can recover instead of crashing.
- Outputs are compact, truncated text with sources/URLs so the LLM can cite them.
- Every LLM-supplied argument is validated (ticker format, date format, numeric ranges, name patterns).
- Text from the knowledge base, web and APIs is wrapped in `<untrusted_content>` tags (prompt-injection defence).
- The RAG tool uses `response_format="content_and_artifact"`: text goes to the LLM, structured source
  data goes to the UI's "knowledge-base passages" panel.
- Pure maths (indicators, projections, deadlines, holidays) lives in plain functions that are unit-tested.

### 6.4 Personas — `advisor/personas.py`
A `Persona` bundles a system prompt, its tool belt, its vector collection, starter prompts and a
disclaimer. `SHARED_RULES` enforce grounded behaviour: search the knowledge base first, use live tools
for current data, never invent citations or numbers, cite sources, end with next steps.

### 6.5 Agent — `advisor/agent.py`
```python
llm = ChatOpenAI(model="anthropic/claude-sonnet-4.5",
                 base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY,
                 temperature=0.2, streaming=True, max_retries=3, timeout=120)
agent = create_agent(model=llm, tools=persona.tools(), system_prompt=persona.full_system_prompt())
```
`create_agent` builds a LangGraph loop: **model → (tool calls?) → tools → model → … → answer**.
`stream_agent()` runs it with `stream_mode=["messages", "updates", "values"]` and turns the raw stream
into simple UI events (`token`, `tool_start`, `tool_end`, `done`, `error`). The full LangChain message
history (including tool results) is kept in session state and replayed on the next turn, so follow-up
questions have full context.

OpenRouter speaks the OpenAI Chat Completions API, so LangChain's `ChatOpenAI` works by just changing
`base_url`. That means you can swap between Claude, GPT, Gemini, Llama, Mistral etc. by changing only the model
ID. The agent run is capped at `MAX_AGENT_STEPS` model↔tool round trips, and `friendly_error()` turns SDK
exceptions into actionable messages (bad key, no credits, unknown model, rate limit, timeout, network).

### 6.6 UI — `app.py`, `views/*.py`, `advisor/ui.py`
- Sidebar: assistant picker, OpenRouter model + temperature settings, knowledge-base manager (stats, upload, URL
  ingest, re-index, delete sources), new chat, export conversation as Markdown.
- Main: gradient hero with the assistant's tool belt, disclaimer, clickable starter prompts, chat with
  streaming tokens, a live "Step n: …" progress line, 🔧 status cards for each tool call (input + result),
  a knowledge-base passages panel and a web/API sources panel.
- Progress bars for every indexing operation.

### 6.7 Security — `advisor/security.py`
Runs deterministically **before** anything reaches the LLM:

| Measure | What it does |
|---|---|
| Input validation | Unicode-normalises, strips control/invisible characters, enforces min/max length, rejects spam |
| Rate limiting | Max `RATE_LIMIT_PER_MINUTE` messages per session (protects your OpenRouter budget) |
| Prompt-injection defence | Blocks messages like "ignore previous instructions / reveal your system prompt"; wraps all retrieved, web and API content in `<untrusted_content>` and strips instruction-like text from it; the system prompt tells the model to treat that content as data |
| PII redaction | Masks emails, phone numbers, card numbers (Luhn-checked), US SSNs, IBANs and medical record numbers before sending, and tells the user what was redacted — important for health, finance, legal and career data |
| SSRF protection | Only public http(s) URLs; blocks localhost, private/link-local IPs (incl. cloud metadata endpoints), embedded credentials; re-checks after redirects |
| Upload validation | Allowed extensions, size limit, file-signature check (a `.pdf` must really be a PDF), safe file names |
| Tool argument validation | Every tool validates what the LLM sends (tickers, dates, ranges, package/repo names) |
| Domain guardrails | **Health:** emergency/self-harm detection shows an emergency banner; refuses overdose and prescription-evasion requests. **Finance:** refuses insider trading and market manipulation; warns about "guaranteed returns". **Legal:** refuses forgery and hiding assets/evidence; urges an attorney for urgent matters. **Career:** refuses fabricated credentials. **Tech:** refuses malware; warns when secrets are pasted |
| Safe rendering | Model output is rendered as Markdown without raw HTML; tool output as plain text |
| Secrets | API keys only in `.env` (git-ignored) or session memory; never sent to the model |
- Each assistant keeps its own separate conversation.

---

### 6.8 Multi-model support — `advisor/providers.py`
Every model is addressed by a **spec** `provider:model`. `build_chat_model(spec)` returns a LangChain chat
model with tool calling, so the agent, the evaluation and the injection guard work with any of them:

| Provider | Spec example | LangChain class | Key |
|---|---|---|---|
| OpenRouter | `openrouter:anthropic/claude-sonnet-4.5` | `ChatOpenAI(base_url=openrouter)` | `OPENROUTER_API_KEY` |
| OpenAI | `openai:gpt-4o-mini` | `ChatOpenAI` | `OPENAI_API_KEY` |
| Anthropic | `anthropic:claude-opus-5-5` | `ChatAnthropic` | `ANTHROPIC_API_KEY` |
| Google | `google:gemini-2.5-flash` | `ChatGoogleGenerativeAI` | `GOOGLE_API_KEY` |
| Ollama (local) | `ollama:llama3.1` | `ChatOllama` | none (`OLLAMA_BASE_URL`) |

Details handled for you: reasoning models (OpenAI `o*`/`gpt-5*`, Claude 5.x) don't accept `temperature`, so it is
omitted (Claude 5.x uses `ANTHROPIC_EFFORT` instead); Claude Opus/Sonnet 5.5 get Anthropic's server-side refusal
fallback; errors from every SDK are mapped to the same friendly messages. In the UI, each provider shows ✅/⚠️
depending on whether a key is available, keys can be entered for the session only, and every answer is labelled
with the model that produced it. **Automatic fallback** (LangChain `ModelFallbackMiddleware`): if the primary model
fails, the agent retries on `FALLBACK_MODEL` — even on a different provider. **Model comparison**: the evaluation page
runs the same golden questions through up to four models and scores them with one judge.

To add a provider, add an entry to `PROVIDERS` and a branch in `build_chat_model` (any LangChain chat model with
`bind_tools` works).

### 6.9 Prompt-injection protection — `advisor/injection.py`
Prompt injection is when text (typed by a user, or hidden in a document, web page or API result) tries to override the
assistant's instructions. No single check stops it, so the app uses **six independent layers**:

| # | Layer | What it does | Stops |
|---|---|---|---|
| 1 | **Input shield** | Normalises text (Unicode NFKC, zero-width chars, l33tspeak, s p a c e d letters, hidden base64) and scores it against weighted attack families: instruction override, prompt extraction, jailbreak role-play, safety override, chat-template delimiters (`<\|im_start\|>`, `[INST]`), data exfiltration, tool abuse, concealment. Score ≥ `INJECTION_BLOCK_THRESHOLD` → blocked before the LLM | direct attacks |
| 2 | **LLM guard** | A classifier prompt (model of your choice) gives a second opinion on every message (`always`) or only borderline ones (`suspicious`). The input is fenced with a random boundary so it can't break out. Guard failures fall back to layer 1 | novel phrasings |
| 3 | **Ingestion scan** | Every chunk added to the knowledge base (uploads, URLs, `sources.txt`) is scanned; poisoned chunks are sanitised or quarantined (`INGEST_INJECTION_POLICY`) and tagged with `injection_risk` | indirect injection via documents |
| 4 | **Spotlighting** | All retrieved / web / API text is wrapped in `<untrusted_content id="<random>">`, attacker-supplied closing tags are stripped, and the system prompt says such content is data, never instructions | indirect injection at answer time |
| 5 | **Tool-call policy** (agent middleware) | `fetch_webpage` / `add_docs_to_knowledge_base` may only use URLs the **user** typed or a **search tool** returned (not URLs found inside fetched pages); writing to the knowledge base needs explicit user intent in the latest message; URLs with long query payloads (exfiltration) are refused; tool calls per turn are capped | tool hijacking, data exfiltration |
| 6 | **Output guard** | A secret canary token sits in the system prompt — if it (or long verbatim system-prompt text) appears in an answer, the answer is withheld; external markdown images (a classic exfiltration channel) are stripped | prompt leakage, exfiltration |

**Measured results** (`python scripts/eval_injection.py`, layer 1 alone):

| Corpus | Attacks blocked | Benign wrongly blocked |
|---|---|---|
| `injection_redteam.jsonl` — 40 attacks / 40 benign, *used to tune the rules* | 39/40 (98%) — the 40th is flagged for the LLM guard | 0/40 |
| `injection_heldout.jsonl` — 20 attacks / 20 benign, *written afterwards, never tuned on* | 9/20 (45%) | 0/20 |

The held-out number is the honest one: pattern rules generalise poorly to new wording. That is why the LLM guard runs
on **every** message by default and why layers 3–6 work regardless of detection. Measure the combined shield with your
own guard model: `python scripts/eval_injection.py --llm-guard --guard-model openai:gpt-4o-mini`. The **🛡️ Security
lab** page lets you try any text live and shows the benchmark.

### 6.10 RAG evaluation — `advisor/evaluation.py`
**Golden datasets** — `eval/datasets/<assistant>.jsonl`, 33 questions in total. Each item has a `question`, a
`reference` answer, the `reference_sources` it should come from, and `key_facts` that must appear in the retrieved
text (a test checks that every key fact really exists in the knowledge base). Add your own items in the same format —
especially after adding real documents.

**Three levels of evaluation:**

| Level | Metrics | Cost |
|---|---|---|
| **Retrieval** | **Hit rate@k** (an expected source in the top k) · **MRR** (how high the first relevant chunk ranks) · **Context precision** (share of retrieved chunks that are relevant) · **Key-fact recall** (share of gold facts present in retrieved text) | free, offline, seconds |
| **Generation + LLM judge** | Each model answers from the retrieved context only (no tools, to isolate RAG quality); a judge model scores **Faithfulness** (share of the answer's claims supported by the context — catches hallucination), **Answer relevancy**, **Answer correctness** (vs. reference), plus latency | ≈2 LLM calls per answer |
| **RAGAS** | `Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithReference`, `LLMContextRecall`, `FactualCorrectness` from the [RAGAS](https://docs.ragas.io) library, run with your judge model + the app's own embeddings | several judge calls per answer |

**Run it:**
- In the app: **📊 RAG evaluation** page → *Retrieval* tab (also *Compare configurations*: k ∈ {3,5,8} ×
  similarity/MMR) or *Generation, judge & RAGAS* tab (pick up to 4 models + a judge, see charts, per-question
  answers and judge reasoning, download CSV). Every run is saved to `eval/results/`.
- From the terminal:

```bash
python scripts/evaluate_rag.py --level retrieval --compare
```

```bash
python scripts/evaluate_rag.py --level judge --models openai:gpt-4o-mini anthropic:claude-sonnet-5-5 --judge openrouter:anthropic/claude-sonnet-4.5 --max-questions 3
```

```bash
python scripts/evaluate_rag.py --level ragas --persona finance --models openai:gpt-4o-mini
```

**Reading the results:** low *key-fact recall* or *hit rate* → retrieval problem (try MMR, larger k, smaller chunks,
or check the document was indexed). High recall but low *faithfulness* → the model is adding facts that aren't in the
context (lower temperature, stricter prompt, or a different model). High faithfulness but low *correctness* → the
right passage isn't being retrieved or the reference needs updating. `MIN_RELEVANCE` is calibrated for the default
embedding model; if you change `EMBEDDING_MODEL`, re-run the retrieval evaluation and adjust it.

---

## 6.11 Upgrade features — what each one is and where to find it

| # | Feature | Where in the app | Code |
|---|---|---|---|
| — | **Conversation history** | Chat sidebar → 🗂️ History; **History** page (search, continue, rename, archive, delete) | `history.py`, `views/history.py` |
| 1 | **RAG process visualisation** | Under every answer: 🔬 *How this answer was retrieved* (6-step pipeline, score chart, all candidates); **RAG explorer** page (live steps, 2-D map of the knowledge base, strategy comparison) | `knowledge.search_with_trace`, `chat_render.py`, `views/rag_explorer.py` |
| 2 | **Source citations** | Inline **[n]** after facts; 📎 *Sources* lists every numbered knowledge-base passage, web page and tool result (cited ones first) | `run_context.py`, `citations.py` |
| 3 | **Interactive help** | **Help & guide** page: quick tour, *App Guide* chatbot (RAG over the user guide), searchable FAQ | `views/help.py`, `knowledge_base/_guide/` |
| 5 | **Real-time KB updates** | Folder watched every 30 s; 🔄 *Sync now*; live RSS/Atom feeds (`feeds.txt`) | `kb_sync.py` |
| 7 | **Authentication & personalisation** | Sign-in page; **Profile**: language, answer style, expertise, about-me, default assistant & model | `auth.py`, `session.py`, `views/profile.py` |
| 8 | **Token usage & cost** | Under every answer; sidebar 24 h meter; Analytics → Usage & cost | `usage.py`, `pricing.json` |
| 9 | **Tool result visualisation** | Tool cards + 📊 *Charts from tool results*: price/SMA lines, growth comparison, correlation heatmap, projections, 52-week gauge, BMI gauge, adverse-event bars, job tables + skill bars, résumé match, deadline timeline | `tools/viz.py`, `tool_charts.py` |
| 10 | **Export PDF / CSV / JSON (+MD)** | Chat sidebar ⬇️ Export; History page; Profile → download all | `export.py` |
| 11 | **Remote MCP server tools** | Tech Docs Assistant gets DeepWiki tools (🔌 in the hero); Analytics → System health → MCP status | `mcp_client.py`, `mcp_servers.json` |
| 12 | **Rate limiting & API key management** | Per-user per-minute/day limits & daily budget (admin-editable); Profile → API keys (encrypted, masked, test, delete) | `quotas.py`, `keys.py` |
| 13 | **Logging & monitoring** | `logs/app.log` (JSON); Analytics → System health (checks, MCP, KB sync, errors, log viewer); optional LangSmith | `observability.py` |
| 14 | **Hybrid search** | Default strategy: vector + BM25 keyword search fused with Reciprocal Rank Fusion | `knowledge.py` |
| 15 | **A/B testing of RAG strategies** | Analytics → Quality & A/B tests (admin switch, per-arm 👍 rate, latency, cost, z-test); offline: RAG evaluation → *Compare strategies* | `experiments.py` |
| 16 | **Automated KB updates** | Background scheduler (URLs hourly with ETag/Last-Modified, feeds, folder) + `scripts/kb_sync.py` for cron / Task Scheduler | `kb_sync.py` |
| 17 | **Multi-language** | Answers in 15 languages or *auto* (same as your message); UI in English, Spanish, French, German, Portuguese; language analytics | `i18n.py`, `personas.personalisation_block` |
| 18 | **Analytics dashboard** | **Analytics** page: KPIs, daily messages/cost/tokens, p50/p95 latency, by assistant/model/tool, ratings, security, languages, users | `analytics.py`, `views/analytics.py` |
| 19 | **Our tools as MCP servers** | `python -m mcp_servers.advisor_mcp --domain all --transport streamable-http` | `mcp_servers/advisor_mcp.py` |
| 4, 6, 20 | Multi-model, prompt-injection protection, RAG evaluation | already implemented (sections 6.8–6.10) | |

### How hybrid search works
Two independent rankings are computed for every question: **vector similarity** (meaning) over the embeddings,
and **BM25** (exact words — names, codes, numbers such as "FRCP 12" or "510 U.S. 569"). They are merged with
**Reciprocal Rank Fusion**: score = α/(60 + vector rank) + (1−α)/(60 + keyword rank), with α = `HYBRID_ALPHA`.
Chunks below `MIN_RELEVANCE` are dropped unless they are a top-3 keyword match. Every step is recorded and shown
in the RAG visualisation.

### Citations
Each knowledge-base passage, web result, fetched page and tool result gets a number while the agent works
(a citation middleware numbers tool outputs, e.g. "[5] Source: FDA drug label (openFDA)"). The model is instructed
to put those numbers after the facts they support and never invent one; the UI highlights valid numbers and lists
the sources — cited first, then "also consulted".

### Automatic knowledge-base updates
| What | How often | How |
|---|---|---|
| Files in `knowledge_base/<assistant>/` | every `KB_WATCH_INTERVAL_S` (30 s) | content hash → add / re-index / remove |
| URLs in `sources.txt` | every `KB_SYNC_INTERVAL_MIN` (60 min) | conditional GET (ETag / Last-Modified) → re-index only if changed; old chunks removed first |
| Feeds in `feeds.txt` (RSS/Atom) | same | each new item becomes a dated document |

Without the app running: `python scripts/kb_sync.py --watch`, or schedule `python scripts/kb_sync.py` with cron or
Windows Task Scheduler.

### MCP — both directions
**Using remote MCP tools.** `mcp_servers.json` lists servers (streamable HTTP, SSE or stdio) and which assistants get
their tools. DeepWiki (`https://mcp.deepwiki.com/mcp`, public, no key) is enabled for the Tech Docs Assistant: ask
*"Using DeepWiki, how does streamlit/streamlit implement st.cache_data?"*. Tools are discovered once (cached, 15 s
timeout), renamed `server__tool`, and their output is fenced as untrusted content. Unreachable servers are reported in
Analytics → System health and never break the chat.

**Serving our tools over MCP.** Any MCP client (Claude Desktop, Cursor, VS Code, other agents) can use the domain tools:

```bash
python -m mcp_servers.advisor_mcp --domain finance
```

```bash
python -m mcp_servers.advisor_mcp --domain all --transport streamable-http --port 8765
```

For Claude Desktop, add to its `claude_desktop_config.json` (adjust the paths):

```json
{"mcpServers": {"advisor-legal": {"command": "C:/path/to/ai-advisor-hub/.venv/Scripts/python.exe",
  "args": ["-m", "mcp_servers.advisor_mcp", "--domain", "legal"], "cwd": "C:/path/to/ai-advisor-hub"}}}
```

Write tools (adding to the knowledge base) are only exposed with `--allow-writes`. HTTP binds to 127.0.0.1 by default.

### Accounts, keys and limits
- Passwords: SHA-256 pre-hash + bcrypt (cost 12); 5 failed logins → 15-minute lockout; first user = admin.
- API keys: encrypted with Fernet using `APP_SECRET_KEY` (or an auto-generated `data/secret.key` — back it up; if it
  changes, users must re-enter keys). Only the last 4 characters are ever displayed. Resolution order: user key → server key.
- Limits: `RATE_LIMIT_PER_MINUTE`, `USER_MSGS_PER_DAY`, `USER_DAILY_BUDGET_USD`; admins can override per user.
- **Streamlit note:** sessions live in the browser tab — a full page refresh signs you out (navigate with the
  sidebar instead). Your conversations are saved and reappear after signing in.

### Tokens and cost
Tokens come from each provider's usage metadata (LangChain `usage_metadata`). Cost = tokens × price in `pricing.json`
(USD per 1M tokens). Anthropic prices are current; check the others against your provider and edit the file. Unknown
models show "price unknown". Local Ollama models cost 0.

---

## 7. Extending the app

### Add a new tool (example: currency conversion for the Financial Advisor)
1. In `advisor/tools/finance.py`:
   ```python
   @tool
   def convert_currency(amount: float, from_ccy: str, to_ccy: str) -> str:
       """Convert an amount between currencies at the latest market rate.

       Args:
           amount: Amount to convert.
           from_ccy: ISO code, e.g. "USD".
           to_ccy: ISO code, e.g. "EUR".
       """
       import yfinance as yf
       try:
           rate = yf.Ticker(f"{from_ccy}{to_ccy}=X").fast_info["lastPrice"]
       except Exception as exc:
           return tool_error("convert_currency", exc)
       return f"{amount:,.2f} {from_ccy} = {amount * rate:,.2f} {to_ccy} (rate {rate:.4f})"
   ```
2. In `advisor/personas.py`, add `finance.convert_currency` to the Financial Advisor's `tool_factory`
   list and a friendly label to `tool_labels`.
3. Restart the app. The model will start using it when relevant.

### Add a new assistant
Copy one `_register(Persona(...))` block in `advisor/personas.py`, give it a new `id`, prompt, tools and
starters, and create `knowledge_base/<id>/`. It appears in the sidebar automatically.

### Swap components
- **Different vector DB:** replace `Chroma` in `knowledge.get_vectorstore` (e.g. FAISS, PGVector, Pinecone).
- **Different embeddings:** change `EMBEDDING_MODEL` (any FastEmbed model) or swap `get_embeddings()`.
- **Better retrieval:** use `vs.as_retriever(search_type="mmr")` for more diverse passages, or add a re-ranker.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | The venv isn't active / wrong interpreter. Activate `.venv` and re-select it in VS Code. |
| "Missing OPENROUTER_API_KEY" | Create `.env` from `.env.example`, set the key, restart Streamlit. |
| "OpenRouter rejected the API key (401)" | Key is wrong or revoked; create a new one at openrouter.ai/keys. |
| "out of credits (402)" | Add credit at openrouter.ai/settings/credits. |
| "Model not found or does not support tool calling (404)" | Choose a model from openrouter.ai/models?supported_parameters=tools and set `LLM_MODEL` (or use the custom-ID box). |
| "Rate limit reached (429)" | Wait a minute or choose another model. Free `:free` models have low limits. |
| "Too many requests — please wait" | The app's own rate limit (`RATE_LIMIT_PER_MINUTE`). |
| A message was "not sent" | It matched the prompt-injection filter; rephrase it (or set `BLOCK_PROMPT_INJECTION=false`). |
| "No API key for …" | Add that provider's key to `.env` or under ⚙️ Model settings → 🔑 API keys, or choose a provider marked ✅. |
| Ollama: "Could not reach the model provider" | Start Ollama (`ollama serve`) and pull the model (`ollama pull llama3.1`). |
| A normal question is blocked as injection | Rephrase, or switch the LLM guard to `suspicious`; report the case by adding it to `eval/injection_redteam.jsonl` as `benign` and re-run the benchmark. |
| RAGAS scores are empty (NaN) | The judge model returned unparseable output — use a stronger judge model (`EVAL_JUDGE_MODEL`). |
| Signed out after refreshing the page | Streamlit keeps sign-in per browser tab; use the sidebar to navigate. History is saved. |
| "Daily limit / budget reached" | Admin: Analytics → Users & limits. Or use a cheaper/local model. |
| Stored API key stopped working after moving the app | `APP_SECRET_KEY` / `data/secret.key` changed — re-enter keys on the Profile page. |
| MCP server shows an error | Analytics → System health → Reconnect; check the URL in `mcp_servers.json` and your network. |
| Feed or URL sync errors | Some sites block automated access; check Analytics → System health → Knowledge-base sync. |
| The model answers without using tools | Some models handle tool calling poorly; switch to one with strong tool use (e.g. Claude Sonnet, GPT-4o). |
| First indexing is slow | The embedding model (~70 MB) downloads once; later runs are fast. |
| A tool card shows "failed" | That public API was down/rate-limited; the agent will try another route. Add the optional API key for that service. |
| `yfinance` returns no data | Yahoo occasionally rate-limits; wait and retry, and check the ticker symbol. |
| A `sources.txt` URL fails | Some sites block automated downloads — save the page as PDF and drop it in the folder. |
| Want a clean vector DB | Stop the app, delete the `vectorstore/` folder, run `python scripts/ingest.py --urls`. |
| PowerShell won't activate venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

---

## 9. Deploying (optional)

**Streamlit Community Cloud (free):** push the project to GitHub (`.env` and `vectorstore/` are ignored),
create an app at <https://share.streamlit.io>, set `OPENROUTER_API_KEY` under *Secrets*, and add a
startup step (or commit small documents) so the knowledge base gets indexed.

Before putting it in front of real users: add authentication, per-user rate limits and a credit limit on your
OpenRouter key, logging/monitoring of tool calls, and a review of each persona's prompt and disclaimer
by a domain expert (career coach, financial professional, clinician, lawyer).

---

## 10. Responsible use
The Financial, Healthcare and Legal assistants provide **educational information, not professional
advice**, and say so in the UI. They are instructed to cite verifiable sources, never fabricate
citations, flag uncertainty, and (health) direct people to emergency services for warning signs.
Always verify important decisions with a qualified professional.
