# Quick reference: Streamlit + LangChain chat apps

## Streamlit essentials
- Streamlit reruns the whole script from top to bottom on every user interaction.
- `st.session_state` persists values across reruns within a browser session (e.g. chat history).
- `st.chat_input("...")` renders a chat box pinned to the bottom and returns the submitted text (or None).
- `st.chat_message("user" | "assistant")` is a container that renders a chat bubble with an avatar.
- `st.write_stream(generator)` or an `st.empty()` placeholder updated in a loop can stream tokens.
- `@st.cache_resource` caches global, unserialisable resources (models, DB connections, LLM clients) shared across sessions.
- `@st.cache_data` caches serialisable results of functions (dataframes, API responses), returning a copy each time.
- `st.status("label")` shows a collapsible status container for long-running steps; `.update(label=..., state="complete")` finishes it.
- Run an app with `streamlit run app.py`; config lives in `.streamlit/config.toml`; secrets in `.streamlit/secrets.toml`.

## LangChain essentials (v1)
- `from langchain.agents import create_agent` builds a tool-calling agent graph: `create_agent(model, tools, system_prompt=...)`.
- Define tools with the `@tool` decorator from `langchain_core.tools`; the function docstring and type hints become the tool schema the LLM sees, so write clear descriptions.
- Chat models: `from langchain_anthropic import ChatAnthropic` (Claude), invoke with a list of messages.
- `agent.invoke({"messages": [...]})` returns the final state; `agent.stream(..., stream_mode="messages")` streams tokens; `stream_mode="updates"` streams per-step updates (model turns, tool results).
- RAG: load documents (document loaders) → split (`RecursiveCharacterTextSplitter`) → embed → store in a vector store (e.g. Chroma) → retrieve with `similarity_search` and pass the passages to the LLM, often via a retriever tool.
