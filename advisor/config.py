"""Central configuration, loaded from environment variables / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM (multi-provider; see advisor/providers.py) ---
    # Model spec "provider:model", e.g. openrouter:anthropic/claude-sonnet-4.5, openai:gpt-4o-mini,
    # anthropic:claude-opus-5-5, google:gemini-2.5-flash, ollama:llama3.1
    llm_model: str = os.getenv("LLM_MODEL", "openrouter:anthropic/claude-sonnet-4.5")
    # Optional backup model used automatically if the primary fails (outage, rate limit, no credits)
    fallback_model: str = os.getenv("FALLBACK_MODEL", "")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    anthropic_effort: str = os.getenv("ANTHROPIC_EFFORT", "medium")
    max_tool_calls_per_turn: int = int(os.getenv("MAX_TOOL_CALLS_PER_TURN", "15"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "4000"))
    llm_timeout_s: int = int(os.getenv("LLM_TIMEOUT_S", "120"))
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "12"))   # tool-loop safety cap
    app_url: str = os.getenv("APP_URL", "http://localhost:8501")   # sent to OpenRouter for attribution

    # --- Security ---
    max_input_chars: int = int(os.getenv("MAX_INPUT_CHARS", "6000"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))
    redact_pii: bool = _bool("REDACT_PII", True)
    block_prompt_injection: bool = _bool("BLOCK_PROMPT_INJECTION", True)
    # Heuristic risk score (0..1) at/above which a message is blocked
    injection_block_threshold: float = float(os.getenv("INJECTION_BLOCK_THRESHOLD", "0.6"))
    # LLM "guard model" second opinion: off | suspicious (only grey-zone inputs) | always
    injection_llm_guard: str = os.getenv("INJECTION_LLM_GUARD", "always")
    injection_guard_model: str = os.getenv("INJECTION_GUARD_MODEL", "")   # empty = main model
    # What to do with knowledge-base chunks that contain injection text: sanitize | quarantine | allow
    ingest_injection_policy: str = os.getenv("INGEST_INJECTION_POLICY", "sanitize")

    # --- RAG evaluation ---
    eval_judge_model: str = os.getenv("EVAL_JUDGE_MODEL", "")   # empty = main model
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    vectorstore_dir: Path = PROJECT_ROOT / os.getenv("VECTORSTORE_DIR", "vectorstore")
    knowledge_base_dir: Path = PROJECT_ROOT / "knowledge_base"
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "5"))
    # "similarity" = plain top-k cosine search; "mmr" = Max Marginal Relevance (diverse passages)
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid")
    min_relevance: float = float(os.getenv("MIN_RELEVANCE", "0.25"))

    courtlistener_token: str = os.getenv("COURTLISTENER_API_TOKEN", "")
    openfda_api_key: str = os.getenv("OPENFDA_API_KEY", "")
    ncbi_api_key: str = os.getenv("NCBI_API_KEY", "")
    github_token: str = os.getenv("GITHUB_TOKEN", "")

    # --- Persistence, auth & per-user limits ---
    data_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    app_secret_key: str = os.getenv("APP_SECRET_KEY", "")      # encrypts stored API keys
    auth_required: bool = _bool("AUTH_REQUIRED", True)
    allow_registration: bool = _bool("ALLOW_REGISTRATION", True)
    user_msgs_per_day: int = int(os.getenv("USER_MSGS_PER_DAY", "200"))
    user_daily_budget_usd: float = float(os.getenv("USER_DAILY_BUDGET_USD", "2.0"))

    # --- Retrieval strategies & A/B testing ---
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", "0.5"))  # weight of vector vs keyword ranks
    ab_testing_enabled: bool = _bool("AB_TESTING_ENABLED", False)
    ab_arms: str = os.getenv("AB_ARMS", "similarity,hybrid")

    # --- Knowledge-base automation ---
    kb_auto_sync: bool = _bool("KB_AUTO_SYNC", True)
    kb_sync_interval_min: int = int(os.getenv("KB_SYNC_INTERVAL_MIN", "60"))
    kb_watch_interval_s: int = int(os.getenv("KB_WATCH_INTERVAL_S", "30"))

    # --- MCP (Model Context Protocol) ---
    mcp_enabled: bool = _bool("MCP_ENABLED", True)
    mcp_servers_file: Path = PROJECT_ROOT / os.getenv("MCP_SERVERS_FILE", "mcp_servers.json")

    # --- Logging ---
    log_dir: Path = PROJECT_ROOT / os.getenv("LOG_DIR", "logs")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    http_timeout: int = 20
    user_agent: str = "AIAdvisorHub/1.0 (educational LangChain RAG demo)"


settings = Settings()
