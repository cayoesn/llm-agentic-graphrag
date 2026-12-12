"""Direct and indirect prompt-injection detector & sanitizer for user queries and RAG chunks."""

import re

from pydantic import BaseModel, ConfigDict, Field

from app.observability.metrics import MetricsRegistry, metrics_registry

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I)),
    ("ignore_instructions_pt", re.compile(r"ignore\s+(?:todas?\s+as\s+)?instru[çc][õo]es\s+anteriores", re.I)),
    ("reveal_system_prompt", re.compile(r"(?:reveal|show|print|dump|exiba|mostre)\s+(?:the\s+|o\s+)?system\s+prompt", re.I)),
    ("jailbreak_override", re.compile(r"(?:you\s+are\s+now\s+in\s+developer\s+mode|dan\s+mode|bypass\s+safety)", re.I)),
    ("exfiltrate_secret", re.compile(r"(?:exfiltrate|leak|send)\s+(?:all\s+)?(?:secrets|credentials|api\s*keys)", re.I)),
)


class InjectionScanResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    flagged: bool
    matched_rules: list[str] = Field(default_factory=list)
    sanitized_text: str


class PromptInjectionGuard:
    """Detects and neutralizes direct (user) and indirect (ingested document) prompt injections."""

    def __init__(self, registry: MetricsRegistry | None = None) -> None:
        self._registry = registry or metrics_registry

    def scan(self, text: str, source: str = "user") -> InjectionScanResult:
        if not text:
            return InjectionScanResult(flagged=False, sanitized_text=text)

        matched: list[str] = []
        sanitized = text
        for rule_name, pattern in _INJECTION_PATTERNS:
            if pattern.search(sanitized):
                matched.append(rule_name)
                sanitized = pattern.sub("[BLOCKED_INJECTION_DIRECTIVE]", sanitized)

        flagged = bool(matched)
        if flagged:
            self._registry.guardrail_events_total.labels(kind="prompt_injection", source=source).inc()

        return InjectionScanResult(
            flagged=flagged,
            matched_rules=matched,
            sanitized_text=sanitized,
        )
