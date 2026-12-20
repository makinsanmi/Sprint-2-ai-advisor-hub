# AI Advisor Hub — User guide

## What is AI Advisor Hub?
AI Advisor Hub is a web app with five specialist AI assistants: Career Consultant, Technical Docs Assistant, Financial Advisor, Healthcare Information and Legal Research Assistant. Each assistant answers from its own knowledge base (documents) and can use live tools such as job search, stock data, FDA drug labels, PubMed or case law. Answers include numbered source citations.

## Getting started
1. Sign in, or create an account on the login page. The first account created becomes the administrator.
2. Choose an assistant in the left sidebar of the Advisor chat page.
3. Click one of the example questions under "Try one of these", or type your own question in the message box at the bottom and press Enter.
4. Read the answer. Citation numbers like [2] point to the sources listed under the answer.
5. Rate the answer with the thumbs up or thumbs down buttons to help improve the app.

## How do I choose an assistant?
Use the round buttons in the sidebar on the Advisor chat page. Career Consultant helps with career changes, skills and job search. Technical Docs Assistant helps with programming libraries and frameworks. Financial Advisor analyses market data and investment scenarios (education, not advice). Healthcare Information gives medical information from official sources such as the FDA, NIH and PubMed (not a diagnosis). Legal Research Assistant finds case law and regulations and calculates deadlines (not legal advice). Each assistant keeps its own conversations.

## Reading an answer
- The progress line shows what the assistant is doing, for example "Step 2: Searching live job postings".
- Tool cards show each tool the assistant used: what it asked for and what came back. A green tick means success, a warning sign means the tool failed, and a shield means the security policy blocked the call.
- Charts appear for tool results that contain data: price history with moving averages, growth comparisons, correlation heatmaps, investment projections, adverse-event counts, résumé keyword matches, legal deadline timelines and job posting tables.
- Citation numbers such as [3] appear right after facts. The Sources list under the answer shows what each number refers to: a knowledge-base passage (with document, page and relevance), a web page, or a live data source.
- "How this answer was retrieved" shows the retrieval process step by step (see RAG visualisation).
- Small notes show the security check result, any personal data that was hidden, the model used, tokens and estimated cost.

## What do the citation numbers mean?
Every passage from the knowledge base, every web result and every tool result gets a number. The assistant writes the number in square brackets after the fact it supports, for example "Analytical thinking is the top core skill [2]." Open the Sources section under the answer to see the source for each number. Numbers marked as cited were used in the answer; others were consulted but not cited.

## RAG visualisation: how was this answer retrieved?
RAG means retrieval-augmented generation: the assistant searches documents first, then answers from what it found. Open "How this answer was retrieved" under an answer to see: the search query the assistant used, the retrieval strategy (similarity, MMR, keyword or hybrid), how long each step took, a chart of the candidate passages with their scores, which passages were selected and why others were dropped (below the relevance threshold, or beyond top-k). The RAG explorer page lets you run any query yourself and see the same steps, plus a map of all passages and where your query lands among them.

## What are the retrieval strategies?
- Similarity: finds passages whose meaning is closest to the question (vector embeddings).
- MMR (maximal marginal relevance): like similarity but avoids picking near-duplicate passages.
- Keyword (BM25): finds passages containing the exact words, which is good for names, codes and numbers such as "FRCP 12".
- Hybrid: combines similarity and keyword rankings with reciprocal rank fusion. Usually the most robust.
The administrator chooses the default strategy and can run an A/B test to compare strategies.

## Conversation history
Every conversation is saved automatically to your account. Open the History page, or the History section in the chat sidebar, to see past conversations for the current assistant. Click a conversation to continue it; the assistant remembers the full context. You can rename, search, archive or delete conversations. Start a fresh conversation with the New chat button.

## How do I export a conversation?
Use the Export menu in the chat sidebar or on the History page. Formats: PDF (formatted document with sources), CSV (one row per message, opens in Excel), JSON (complete structured data including tools, citations and token usage) and Markdown (plain text). Exports include the sources and the disclaimer.

## Knowledge base management
Each assistant has its own knowledge base. In the chat sidebar under Knowledge base you can upload files (PDF, Word, text, Markdown, CSV, HTML up to 25 MB), add a web page or PDF by URL, re-index the assistant's folder, see the indexed sources and remove a source. Uploaded files are checked for safety, and passages containing prompt-injection text are cleaned before indexing.

## Automatic knowledge base updates
The knowledge base updates itself in the background. Files added to, changed in or deleted from the folder knowledge_base/<assistant>/ are detected within about 30 seconds. Web pages listed in sources.txt are re-checked every hour and re-indexed only if they changed. Live news feeds listed in feeds.txt (RSS or Atom, for example new federal rules or library release notes) add each new item automatically. The sidebar shows when the knowledge base was last synced, and the Sync now button runs an update immediately.

## Choosing an AI model
Open Model settings in the chat sidebar. Choose a provider (OpenRouter, OpenAI, Anthropic, Google Gemini or a local Ollama model) and a model. A green tick means an API key is available. You can set a fallback model that is used automatically if the main model fails. Your default model can be saved on the Profile page.

## API keys
You can use the server's keys if the administrator configured them, or add your own on the Profile page under API keys. Your keys are encrypted before they are stored, are never shown again in full, and can be tested with the Test button or deleted at any time. Your own key is always used before the server key.

## Tokens and cost
Under every answer you can see the number of input and output tokens and the estimated cost. The sidebar shows your usage over the last 24 hours against your daily message limit and daily budget. Costs are estimates based on the price list in pricing.json; your provider's bill is authoritative. Local Ollama models are free.

## Limits
To protect the budget there is a limit on messages per minute, messages per day and spending per day. When you reach a limit you will see a message explaining it. An administrator can raise limits for individual users on the Analytics page.

## Languages
The assistant can reply in many languages. On the Profile page choose your answer language, or leave it on Auto to get answers in the language you write in. The app interface is available in English, Spanish, French, German and Portuguese; choose it in the same place.

## Personalisation
On the Profile page you can set your display name, preferred language, default assistant, default model, answer style (concise, balanced or detailed), your expertise level (beginner, intermediate or expert) and a short "about me" text, for example your current job or goals. The assistants use this to tailor their answers.

## Giving feedback
Use the thumbs up and thumbs down buttons under each answer. Feedback is shown on the Analytics page and is used to compare retrieval strategies in A/B tests.

## Analytics dashboard
The Analytics page shows your usage: messages, tokens, cost, response time, errors, which assistants, models and tools are used most, answer ratings and languages. Administrators see all users and also get the A/B test results, security events, system health checks, recent errors, logs and user management.

## A/B testing of retrieval strategies
When enabled by the administrator, each user is assigned to one retrieval strategy (for example similarity or hybrid). The Analytics page compares strategies on answer ratings, response time and cost, and shows whether the difference is statistically significant. The RAG evaluation page compares the same strategies offline on the golden question set.

## MCP tools
MCP (Model Context Protocol) is a standard way to connect AI assistants to tools. The Technical Docs Assistant can use tools from the public DeepWiki MCP server to read and ask questions about the documentation of any public GitHub repository. Tool cards show these as MCP tools. The app's own tools can also be run as MCP servers so other AI apps such as Claude Desktop can use them.

## Security and privacy
Messages are checked before they reach the AI. Messages that try to trick the assistant (prompt injection) are blocked. Personal data such as email addresses, phone numbers and card numbers is hidden before it is sent to the AI provider. Each assistant has safety rules, for example an emergency banner in the Healthcare assistant. Web links are checked so the app cannot be used to reach private networks. Passwords and API keys are stored encrypted or hashed. The Security lab page lets you test how a message would be scored.

## Is this professional advice?
No. The Financial, Healthcare and Legal assistants provide educational information, not personal financial, medical or legal advice. Always check important decisions with a qualified professional. In a medical emergency call your local emergency number.

## Troubleshooting
- "No API key for this model": add a key on the Profile page or choose a provider marked with a green tick.
- "Rate limit" or "Daily budget reached": wait, choose a cheaper or local model, or ask an administrator to raise your limits.
- "This message looks like a prompt-injection attempt": rephrase your question in plain words.
- The answer says the knowledge base has no relevant passages: add documents to the knowledge base or ask a more specific question.
- A tool card shows a warning: the external service was unavailable; the assistant will try another route.
- Charts or citations missing: they only appear when a tool returned data or the knowledge base was searched.
- Forgot your password: ask the administrator to reset your account.
