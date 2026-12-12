"""Single-pass O(|T|) reversible LGPD/GDPR PII redaction vault."""

import re

from pydantic import BaseModel, ConfigDict, Field

from app.observability.metrics import MetricsRegistry, metrics_registry

_UNIFIED_PII_PATTERN = re.compile(
    r"(?P<CPF>\b\d{3}\.\d{3}\.\d{3}-\d{2}\b)"
    r"|(?P<CARD>\b(?:\d{4}[-\s]?){3}\d{4}\b)"
    r"|(?P<EMAIL>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b)"
    r"|(?P<PHONE>\b(?:\+55\s?)?\(?\d{2}\)?\s?\d{4,5}-\d{4}\b)"
)


class PIIRedactionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    redacted_text: str
    token_map: dict[str, str] = Field(default_factory=dict)
    redacted_count: int = 0


class PIIVault:
    """Replaces sensitive entities with opaque tokens in a single regex pass O(|T|)."""

    def __init__(self, registry: MetricsRegistry | None = None) -> None:
        self._registry = registry or metrics_registry

    def redact(self, text: str, source: str = "user") -> PIIRedactionResult:
        if not text:
            return PIIRedactionResult(redacted_text=text)

        token_map: dict[str, str] = {}
        reverse_map: dict[str, str] = {}
        counters: dict[str, int] = {}

        def _replace(match: re.Match[str]) -> str:
            kind = match.lastgroup or "PII"
            raw = match.group(0)
            if raw in reverse_map:
                return reverse_map[raw]
            counters[kind] = counters.get(kind, 0) + 1
            token = f"<PII_{kind}_{counters[kind]}>"
            token_map[token] = raw
            reverse_map[raw] = token
            return token

        redacted = _UNIFIED_PII_PATTERN.sub(_replace, text)
        count = len(token_map)
        if count > 0:
            self._registry.guardrail_events_total.labels(kind="pii_redacted", source=source).inc(count)
        return PIIRedactionResult(redacted_text=redacted, token_map=token_map, redacted_count=count)

    @staticmethod
    def restore(text: str, token_map: dict[str, str]) -> str:
        """Atomically restore opaque PII tokens back to original values."""
        if not text or not token_map:
            return text
        pattern = re.compile("|".join(re.escape(tok) for tok in token_map))
        return pattern.sub(lambda m: token_map[m.group(0)], text)
