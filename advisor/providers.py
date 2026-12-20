"""Multi-model support: one registry, many LLM providers, all through LangChain.

A model is identified by a "spec" string  "<provider>:<model id>", e.g.
    openrouter:anthropic/claude-sonnet-4.5
    openai:gpt-4o-mini
    anthropic:claude-opus-5-5
    google:gemini-2.5-flash
    ollama:llama3.1
Every provider returns a LangChain BaseChatModel with tool calling, so the
agent, the RAG evaluation and the injection guard work with any of them.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel

from .config import settings


class ConfigurationError(RuntimeError):
    """Missing or invalid configuration (safe to show to the user)."""


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    env_key: str                      # env var holding the API key (or base URL for Ollama)
    models: dict[str, str]            # model id -> description (suggestions; custom IDs allowed)
    default_model: str
    key_url: str
    models_url: str
    key_prefix: str = ""
    needs_key: bool = True
    notes: str = ""
    extra: dict = field(default_factory=dict)


PROVIDERS: dict[str, Provider] = {
    "openrouter": Provider(
        id="openrouter", label="OpenRouter (300+ models, one key)", env_key="OPENROUTER_API_KEY",
        models={
            "anthropic/claude-sonnet-4.5": "Claude Sonnet 4.5 — strong tool use",
            "openai/gpt-4o-mini": "GPT-4o mini — fast & cheap",
            "google/gemini-2.5-flash": "Gemini 2.5 Flash — fast, long context",
            "meta-llama/llama-3.3-70b-instruct": "Llama 3.3 70B — open weights",
        },
        default_model="anthropic/claude-sonnet-4.5", key_prefix="sk-or-",
        key_url="https://openrouter.ai/keys",
        models_url="https://openrouter.ai/models?supported_parameters=tools",
    ),
    "openai": Provider(
        id="openai", label="OpenAI", env_key="OPENAI_API_KEY",
        models={
            "gpt-4o-mini": "GPT-4o mini — fast & cheap",
            "gpt-4o": "GPT-4o — strong general model",
            "gpt-4.1": "GPT-4.1 — long context, strong tools",
            "gpt-5-mini": "GPT-5 mini — reasoning model",
        },
        default_model="gpt-4o-mini", key_prefix="sk-",
        key_url="https://platform.openai.com/api-keys",
        models_url="https://platform.openai.com/docs/models",
    ),
    "anthropic": Provider(
        id="anthropic", label="Anthropic (Claude)", env_key="ANTHROPIC_API_KEY",
        models={
            "claude-opus-5-5": "Claude Opus 5.5 — most capable",
            "claude-sonnet-5-5": "Claude Sonnet 5.5 — fast & capable",
            "claude-haiku-5-5": "Claude Haiku 5.5 — cheapest",
        },
        default_model="claude-opus-5-5", key_prefix="sk-ant-",
        key_url="https://console.anthropic.com/settings/keys",
        models_url="https://docs.claude.com/en/docs/about-claude/models",
    ),
    "google": Provider(
        id="google", label="Google Gemini", env_key="GOOGLE_API_KEY",
        models={
            "gemini-2.5-flash": "Gemini 2.5 Flash — fast",
            "gemini-2.5-pro": "Gemini 2.5 Pro — strongest reasoning",
        },
        default_model="gemini-2.5-flash",
        key_url="https://aistudio.google.com/apikey",
        models_url="https://ai.google.dev/gemini-api/docs/models",
    ),
    "ollama": Provider(
        id="ollama", label="Ollama (local, free, private)", env_key="OLLAMA_BASE_URL",
        models={
            "llama3.1": "Llama 3.1 8B — tool calling",
            "qwen2.5": "Qwen 2.5 7B — good tool calling",
            "mistral-nemo": "Mistral NeMo 12B",
        },
        default_model="llama3.1", needs_key=False,
        key_url="https://ollama.com/download",
        models_url="https://ollama.com/search?c=tools",
        notes="Install Ollama, then run `ollama pull llama3.1`. Data never leaves your machine.",
    ),
}

# OpenAI reasoning models and Claude 5-generation models reject custom sampling params.
_NO_TEMPERATURE = re.compile(r"^(o\d|gpt-5|claude-(opus|sonnet|haiku|fable)-5)", re.I)
_ANTHROPIC_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}


def parse_spec(spec: str) -> tuple[str, str]:
    """'provider:model' -> (provider, model). A bare 'provider/model' is treated as OpenRouter."""
    spec = (spec or "").strip()
    if ":" in spec and spec.split(":", 1)[0] in PROVIDERS:
        provider, model = spec.split(":", 1)
    elif "/" in spec:
        provider, model = "openrouter", spec
    else:
        raise ConfigurationError(f"Invalid model spec '{spec}'. Use 'provider:model', e.g. 'openai:gpt-4o-mini'.")
    if not model.strip():
        raise ConfigurationError(f"No model ID given in '{spec}'.")
    return provider, model.strip()


def make_spec(provider: str, model: str) -> str:
    return f"{provider}:{model}"


def get_api_key(provider_id: str, override: str | None = None) -> str:
    p = PROVIDERS[provider_id]
    if override:
        return override
    if p.id == "ollama":
        return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return os.getenv(p.env_key, "")


def is_configured(provider_id: str, override: str | None = None) -> bool:
    return not PROVIDERS[provider_id].needs_key or bool(get_api_key(provider_id, override))


def configured_providers() -> list[str]:
    return [pid for pid in PROVIDERS if is_configured(pid)]


def build_chat_model(spec: str, temperature: float | None = None, api_key: str | None = None,
                     streaming: bool = True, max_tokens: int | None = None) -> BaseChatModel:
    """Create a LangChain chat model for any supported provider."""
    provider_id, model = parse_spec(spec)
    if provider_id not in PROVIDERS:
        raise ConfigurationError(f"Unknown provider '{provider_id}'. Options: {', '.join(PROVIDERS)}")
    p = PROVIDERS[provider_id]
    key = get_api_key(provider_id, api_key)
    if p.needs_key and not key:
        raise ConfigurationError(f"{p.env_key} is not set. Get a key at {p.key_url} and add it to .env.")
    temperature = settings.llm_temperature if temperature is None else temperature
    max_tokens = max_tokens or settings.llm_max_tokens
    sampling = {} if _NO_TEMPERATURE.match(model) else {"temperature": temperature}

    if provider_id in {"openrouter", "openai"}:
        from langchain_openai import ChatOpenAI

        kwargs = dict(model=model, api_key=key, timeout=settings.llm_timeout_s, max_retries=3,
                      streaming=streaming, max_tokens=max_tokens, stream_usage=True, **sampling)
        if provider_id == "openrouter":
            kwargs.update(base_url=settings.openrouter_base_url,
                          default_headers={"HTTP-Referer": settings.app_url, "X-Title": "AI Advisor Hub"})
        return ChatOpenAI(**kwargs)

    if provider_id == "anthropic":
        from langchain_anthropic import ChatAnthropic

        kwargs = dict(model=model, api_key=key, timeout=settings.llm_timeout_s, max_retries=3,
                      streaming=streaming, max_tokens=max_tokens, **sampling)
        if _NO_TEMPERATURE.match(model):
            kwargs["effort"] = settings.anthropic_effort        # depth control replaces temperature
        if model in _ANTHROPIC_FALLBACK_MODELS:
            # if Claude's safety classifier declines, Anthropic retries on a fallback model server-side
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["model_kwargs"] = {"fallbacks": "default"}
        return ChatAnthropic(**kwargs)

    if provider_id == "google":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ConfigurationError("Run `pip install langchain-google-genai` to use Gemini.") from exc
        return ChatGoogleGenerativeAI(model=model, google_api_key=key, max_output_tokens=max_tokens,
                                      timeout=settings.llm_timeout_s, max_retries=3, **sampling)

    if provider_id == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ConfigurationError("Run `pip install langchain-ollama` to use local models.") from exc
        return ChatOllama(model=model, base_url=key, num_predict=max_tokens, **sampling)

    raise ConfigurationError(f"Provider '{provider_id}' is not implemented.")


def describe(spec: str) -> str:
    try:
        provider_id, model = parse_spec(spec)
    except ConfigurationError:
        return spec
    p = PROVIDERS.get(provider_id)
    return f"{p.label.split(' (')[0]} · {p.models.get(model, model)}" if p else spec
