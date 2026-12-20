"""Multi-language support.

* UI strings in 5 languages (English, Spanish, French, German, Portuguese) via t(key)
* Answers in 15 languages: the assistant replies in the user's chosen language, or
  (default "auto") in whatever language the user writes in
* Language detection (langdetect) for analytics and the "replying in …" indicator
"""

from __future__ import annotations

UI_LANGUAGES = {"en": "English", "es": "Español", "fr": "Français", "de": "Deutsch", "pt": "Português"}

_T: dict[str, dict[str, str]] = {
    "assistant": {"en": "Assistant", "es": "Asistente", "fr": "Assistant", "de": "Assistent", "pt": "Assistente"},
    "try_these": {"en": "Try one of these", "es": "Prueba una de estas", "fr": "Essayez l'une de ces questions",
                  "de": "Probieren Sie eine davon", "pt": "Experimente uma destas"},
    "ask": {"en": "Ask the {name}…", "es": "Pregunta al {name}…", "fr": "Posez une question au {name}…",
            "de": "Fragen Sie den {name}…", "pt": "Pergunte ao {name}…"},
    "knowledge_base": {"en": "Knowledge base", "es": "Base de conocimiento", "fr": "Base de connaissances",
                       "de": "Wissensbasis", "pt": "Base de conhecimento"},
    "documents": {"en": "Documents", "es": "Documentos", "fr": "Documents", "de": "Dokumente", "pt": "Documentos"},
    "chunks": {"en": "Chunks", "es": "Fragmentos", "fr": "Fragments", "de": "Abschnitte", "pt": "Trechos"},
    "conversation": {"en": "Conversation", "es": "Conversación", "fr": "Conversation", "de": "Unterhaltung",
                     "pt": "Conversa"},
    "new_chat": {"en": "New chat", "es": "Nuevo chat", "fr": "Nouveau chat", "de": "Neuer Chat", "pt": "Nova conversa"},
    "history": {"en": "History", "es": "Historial", "fr": "Historique", "de": "Verlauf", "pt": "Histórico"},
    "export": {"en": "Export", "es": "Exportar", "fr": "Exporter", "de": "Exportieren", "pt": "Exportar"},
    "sources": {"en": "Sources", "es": "Fuentes", "fr": "Sources", "de": "Quellen", "pt": "Fontes"},
    "thinking": {"en": "Thinking…", "es": "Pensando…", "fr": "Réflexion…", "de": "Denke nach…", "pt": "Pensando…"},
    "writing": {"en": "Writing answer…", "es": "Escribiendo la respuesta…", "fr": "Rédaction de la réponse…",
                "de": "Antwort wird geschrieben…", "pt": "Escrevendo a resposta…"},
    "helpful": {"en": "Was this helpful?", "es": "¿Te resultó útil?", "fr": "Cette réponse vous a-t-elle aidé ?",
                "de": "War das hilfreich?", "pt": "Isto foi útil?"},
    "model_settings": {"en": "Model settings", "es": "Ajustes del modelo", "fr": "Paramètres du modèle",
                       "de": "Modelleinstellungen", "pt": "Configurações do modelo"},
    "sign_out": {"en": "Sign out", "es": "Cerrar sesión", "fr": "Se déconnecter", "de": "Abmelden", "pt": "Sair"},
    "welcome": {"en": "Welcome back, {name}", "es": "Bienvenido de nuevo, {name}", "fr": "Bon retour, {name}",
                "de": "Willkommen zurück, {name}", "pt": "Bem-vindo de volta, {name}"},
    "usage_today": {"en": "Usage (24 h)", "es": "Uso (24 h)", "fr": "Utilisation (24 h)", "de": "Nutzung (24 h)",
                    "pt": "Uso (24 h)"},
    "rag_view": {"en": "How this answer was retrieved", "es": "Cómo se recuperó esta respuesta",
                 "fr": "Comment cette réponse a été retrouvée", "de": "Wie diese Antwort gefunden wurde",
                 "pt": "Como esta resposta foi recuperada"},
    "replying_in": {"en": "Replying in {language}", "es": "Respondiendo en {language}",
                    "fr": "Réponse en {language}", "de": "Antwort auf {language}", "pt": "Respondendo em {language}"},
}


def t(key: str, lang: str = "en", **fmt) -> str:
    entry = _T.get(key, {})
    text = entry.get(lang) or entry.get("en") or key
    return text.format(**fmt) if fmt else text


def ui_lang(pref: str | None) -> str:
    """UI language from the user's preference (falls back to English for answer-only languages)."""
    return pref if pref in UI_LANGUAGES else "en"


_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian",
          "nl": "Dutch", "yo": "Yoruba", "ha": "Hausa", "ig": "Igbo", "sw": "Swahili", "ar": "Arabic",
          "hi": "Hindi", "zh-cn": "Chinese", "zh-tw": "Chinese", "ja": "Japanese", "ko": "Korean", "ru": "Russian",
          "tr": "Turkish", "pl": "Polish"}


def detect_language(text: str) -> str | None:
    """ISO code of the message language, or None if too short/uncertain."""
    text = (text or "").strip()
    if len(text) < 12:
        return None
    try:
        from langdetect import DetectorFactory, detect_langs

        DetectorFactory.seed = 0          # deterministic results
        best = detect_langs(text)[0]
        return best.lang if best.prob >= 0.80 else None
    except Exception:
        return None


def language_name(code: str | None) -> str:
    return _NAMES.get(code or "", code or "unknown")
