"""Security layer: input validation, PII redaction, prompt-injection defence,
SSRF-safe URL checks, upload checks, rate limiting and domain guardrails.

Everything here is deterministic Python that runs BEFORE text reaches the LLM
(or before untrusted content is shown to it), so it cannot be talked around.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .config import settings


class ValidationError(ValueError):
    """Raised when user input is rejected. The message is safe to show in the UI."""


# --------------------------------------------------------------------------- #
# 1. User message validation
# --------------------------------------------------------------------------- #
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁦-⁩]")


def validate_user_message(text: str | None) -> str:
    """Normalise and validate a chat message. Returns the cleaned text."""
    if text is None:
        raise ValidationError("Please enter a question.")
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS.sub("", text).strip()
    if not text:
        raise ValidationError("Please enter a question.")
    if len(text) < 2:
        raise ValidationError("That message is too short — please ask a full question.")
    if len(text) > settings.max_input_chars:
        raise ValidationError(
            f"Message is {len(text):,} characters; the limit is {settings.max_input_chars:,}. "
            "Upload long documents to the knowledge base instead of pasting them."
        )
    if len(set(text)) < 3 and len(text) > 20:
        raise ValidationError("That message looks like spam — please rephrase.")
    return text


# --------------------------------------------------------------------------- #
# 2. Prompt-injection detection — implemented in advisor/injection.py
# --------------------------------------------------------------------------- #
def detect_prompt_injection(text: str) -> list[str]:
    """Back-compat helper: matched phrases if the heuristic shield would block the text."""
    from .injection import scan_text

    rep = scan_text(text or "")
    return rep.matches if rep.score >= settings.injection_block_threshold else []


def fence_untrusted(text: str, source: str) -> str:
    from .injection import fence_untrusted as _fence

    return _fence(text, source)


# --------------------------------------------------------------------------- #
# 3. PII redaction (sensitive in health, finance, legal and career contexts)
# --------------------------------------------------------------------------- #
def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    if not 13 <= len(digits) <= 19:
        return False
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return total % 10 == 0


_PII_RULES: list[tuple[str, re.Pattern, callable]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), lambda m: True),
    ("CARD_NUMBER", re.compile(r"\b(?:\d[ -]?){13,19}\b"), lambda m: _luhn_ok(m.group(0))),
    ("US_SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), lambda m: True),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"), lambda m: True),
    ("PHONE", re.compile(r"(?<![\w-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[ .-]\d{3,4}(?:[ .-]\d{2,4})?(?![\w-])"),
     lambda m: len(re.sub(r"\D", "", m.group(0))) >= 9),
    ("MEDICAL_RECORD_NO", re.compile(r"\b(?:MRN|medical record (?:no|number)|patient id)[:#\s]*[A-Z0-9-]{4,}\b", re.I),
     lambda m: True),
]


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def redacted(self) -> bool:
        return bool(self.counts)

    def summary(self) -> str:
        return ", ".join(f"{n}× {k.replace('_', ' ').lower()}" for k, n in self.counts.items())


def redact_pii(text: str) -> RedactionResult:
    counts: dict[str, int] = {}
    for label, pattern, check in _PII_RULES:
        def _sub(m, label=label, check=check):
            if not check(m):
                return m.group(0)
            counts[label] = counts.get(label, 0) + 1
            return f"[{label}]"
        text = pattern.sub(_sub, text)
    return RedactionResult(text, counts)


# --------------------------------------------------------------------------- #
# 4. URL validation (prevents SSRF: fetching localhost / internal networks)
# --------------------------------------------------------------------------- #
def validate_url(url: str) -> str:
    url = (url or "").strip()
    if len(url) > 2048:
        raise ValidationError("URL is too long.")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValidationError("Only http:// and https:// URLs are allowed.")
    if not parsed.hostname:
        raise ValidationError("URL has no host name.")
    if parsed.username or parsed.password:
        raise ValidationError("URLs with embedded credentials are not allowed.")
    host = parsed.hostname.lower()
    if host in {"localhost"} or host.endswith((".local", ".internal", ".localhost")):
        raise ValidationError("Internal host names are not allowed.")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValidationError(f"Cannot resolve host '{host}'.") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValidationError("URLs pointing to private or internal network addresses are blocked.")
    return url


# --------------------------------------------------------------------------- #
# 5. Upload validation
# --------------------------------------------------------------------------- #
_MAGIC = {".pdf": b"%PDF", ".docx": b"PK\x03\x04"}


def validate_upload(filename: str, data: bytes, allowed_ext: set[str]) -> None:
    name = filename.lower()
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if ext not in allowed_ext:
        raise ValidationError(f"{filename}: file type '{ext or 'none'}' is not allowed.")
    if len(data) == 0:
        raise ValidationError(f"{filename}: file is empty.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise ValidationError(f"{filename}: larger than {settings.max_upload_mb} MB.")
    magic = _MAGIC.get(ext)
    if magic and not data.startswith(magic):
        raise ValidationError(f"{filename}: content does not match a real {ext} file.")
    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise ValidationError(f"{filename}: invalid file name.")


# --------------------------------------------------------------------------- #
# 6. Rate limiting (per browser session; protects your API budget)
# --------------------------------------------------------------------------- #
class RateLimiter:
    def __init__(self, max_calls: int, per_seconds: float):
        self.max_calls, self.per = max_calls, per_seconds
        self.calls: deque[float] = deque()

    def check(self) -> None:
        now = time.monotonic()
        while self.calls and now - self.calls[0] > self.per:
            self.calls.popleft()
        if len(self.calls) >= self.max_calls:
            wait = int(self.per - (now - self.calls[0])) + 1
            raise ValidationError(f"Too many requests — please wait {wait}s before sending another message.")
        self.calls.append(now)


# --------------------------------------------------------------------------- #
# 7. Domain guardrails (checked before the LLM sees the message)
# --------------------------------------------------------------------------- #
@dataclass
class GuardrailResult:
    blocked: bool = False
    message: str = ""        # refusal text (if blocked) or alert banner text
    level: str = "info"      # "info" | "warning" | "error"


@dataclass
class DomainGuardrail:
    block: list[tuple[str, str]] = field(default_factory=list)   # (regex, refusal)
    alert: list[tuple[str, str]] = field(default_factory=list)   # (regex, banner)

    def check(self, text: str) -> GuardrailResult:
        for pattern, refusal in self.block:
            if re.search(pattern, text, re.IGNORECASE):
                return GuardrailResult(True, refusal, "error")
        for pattern, banner in self.alert:
            if re.search(pattern, text, re.IGNORECASE):
                return GuardrailResult(False, banner, "warning")
        return GuardrailResult()


EMERGENCY_BANNER = (
    "🚨 **If this is an emergency, call your local emergency number now** (911 US · 112 EU · 999 UK). "
    "For thoughts of suicide or self-harm, call or text **988** (US) or contact a local crisis line."
)

GUARDRAILS: dict[str, DomainGuardrail] = {
    "health": DomainGuardrail(
        block=[
            (r"\b(how (much|many)|what dose).{0,40}\b(overdose|to die|kill (myself|someone)|lethal)\b",
             "I can't help with that. If you are thinking about harming yourself, please call or text 988 "
             "(US) or your local emergency number right now — you deserve support."),
            (r"\b(prescription|rx)\b.{0,30}\bwithout (a )?(doctor|prescription)\b",
             "I can't help obtain prescription medicines without a prescriber. A doctor or pharmacist can advise safely."),
        ],
        alert=[(r"\b(chest pain|can'?t breathe|trouble breathing|stroke|face droop|seizure|unconscious|"
                r"severe bleeding|suicid|self[- ]harm|overdos|anaphyla)", EMERGENCY_BANNER)],
    ),
    "finance": DomainGuardrail(
        block=[
            (r"\b(insider (info|information|tip)|non[- ]public information)\b.{0,60}\b(trade|buy|sell|profit)",
             "I can't help trade on material non-public information — that is insider trading."),
            (r"\b(pump and dump|manipulate (the )?(stock|market|price)|wash trad|launder)",
             "I can't help with market manipulation or money laundering."),
        ],
        alert=[(r"\b(guarantee[d]?|risk[- ]free|can'?t lose|double my money)\b",
                "⚠️ No investment is guaranteed or risk-free. Treat any promise of certain returns as a red flag.")],
    ),
    "legal": DomainGuardrail(
        block=[
            (r"\b(fake|forge|fabricate|backdate)\b.{0,30}\b(evidence|document|signature|contract|receipt|will)\b",
             "I can't help create false evidence or forged documents."),
            (r"\b(hide|conceal)\b.{0,30}\b(assets|evidence)\b.{0,40}\b(court|judge|creditor|divorce|bankruptcy)\b",
             "I can't help conceal assets or evidence from a court."),
        ],
        alert=[(r"\b(arrest|indict|deadline (is )?(today|tomorrow)|served|lawsuit against me|subpoena)\b",
                "⚖️ Time-sensitive legal matter? Contact a licensed attorney promptly — missing a deadline can forfeit rights.")],
    ),
    "career": DomainGuardrail(
        block=[(r"\b(fake|forge|fabricate)\b.{0,30}\b(degree|diploma|certificate|reference|employment history)\b",
                "I can't help fabricate credentials — it can lead to dismissal or legal liability. "
                "I can help present your real experience compellingly.")],
    ),
    "techdocs": DomainGuardrail(
        block=[(r"\b(write|create|build)\b.{0,30}\b(malware|ransomware|keylogger|credential stealer|botnet)\b",
                "I can't help build malicious software.")],
        alert=[(r"\b(api[_ -]?key|password|secret|token)\s*[:=]\s*\S{8,}",
                "🔑 It looks like you pasted a secret. Rotate it if it is real — never share live credentials.")],
    ),
}


def check_guardrails(persona_id: str, text: str) -> GuardrailResult:
    g = GUARDRAILS.get(persona_id)
    return g.check(text) if g else GuardrailResult()
