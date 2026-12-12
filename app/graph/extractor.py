"""Dual-mode Entity & Relation extractor (deterministic NLP/regex + optional LLM JSON enrichment)."""

import re

from app.graph.models import Entity, GraphExtraction, Relation
from app.ingestion.models import DocumentChunk

_CODE_ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,6}-\d{2,6}|SLA-\d+(?:\.\d+)?|ISO-\d+|SOC2|LGPD|GDPR)\b")
_PROPER_PHRASE_RE = re.compile(
    r"\b[A-Z][a-zA-Z0-9]+(?:[\s-][A-Z][a-zA-Z0-9]+){0,2}\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_STOP_ENTITIES: frozenset[str] = frozenset(
    {
        "the", "this", "that", "these", "those", "with", "from", "into", "when", "what",
        "where", "which", "who", "how", "why", "all", "any", "for", "and", "but", "not",
        "sheet", "notes", "error", "policy", "guide", "page", "slide", "section", "table",
        "qual", "quais", "como", "onde", "quem", "para", "com", "sem", "sobre", "entre",
        "vendor", "service", "owner", "monthlyusd", "status", "summary",
    }
)

_RELATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OWNS", re.compile(r"\b(?:owns|owned by|leads|led by|respons[aá]vel|dono|gerencia|manages)\b", re.I)),
    ("PROVIDES", re.compile(r"\b(?:provides|supplies|fornece|delivers|hosts)\b", re.I)),
    ("DEPENDS_ON", re.compile(r"\b(?:depends on|depende de|powered by|runs on|uses|usa|integrates with)\b", re.I)),
    ("TRIGGERS", re.compile(r"\b(?:triggers|causes|aciona|dispara|requires|exige)\b", re.I)),
    ("AUDITS", re.compile(r"\b(?:audits|approves|reviews|audita|aprova|monitors)\b", re.I)),
    ("REPORTS_TO", re.compile(r"\b(?:reports to|escalates to|escalona para)\b", re.I)),
)


def normalize_entity_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).lower()


def _infer_entity_type(name: str) -> str:
    if _CODE_ENTITY_RE.fullmatch(name):
        return "CODE_OR_STANDARD"
    lower = name.lower()
    if any(kw in lower for kw in ("team", "squad", "committee", "dept", "equipe")):
        return "TEAM"
    if any(kw in lower for kw in ("cloud", "platform", "search", "vault", "engine", "service", "project", "gateway")):
        return "SYSTEM"
    if any(kw in lower for kw in ("corp", "inc", "ltd", "labs", "systems", "solutions", "vendor")):
        return "ORGANIZATION"
    return "ENTITY"


class EntityRelationExtractor:
    """Extracts typed entities and sentence-level relations from chunks and user queries."""

    def extract_entities_from_text(self, text: str) -> list[Entity]:
        found: dict[str, Entity] = {}

        for match in _CODE_ENTITY_RE.finditer(text):
            raw = match.group(0).strip()
            norm = normalize_entity_name(raw)
            if norm not in found:
                found[norm] = Entity(
                    name=raw,
                    normalized_name=norm,
                    entity_type="CODE_OR_STANDARD",
                )

        for match in _PROPER_PHRASE_RE.finditer(text):
            raw = match.group(0).strip()
            norm = normalize_entity_name(raw)
            if len(norm) < 3 or norm in _STOP_ENTITIES:
                continue
            words = norm.split()
            if all(w in _STOP_ENTITIES for w in words):
                continue
            if norm not in found:
                found[norm] = Entity(
                    name=raw,
                    normalized_name=norm,
                    entity_type=_infer_entity_type(raw),
                )

        return list(found.values())

    def extract_from_chunk(self, chunk: DocumentChunk) -> GraphExtraction:
        all_entities: dict[str, Entity] = {}
        relations_map: dict[tuple[str, str, str], Relation] = {}

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk.content) if s.strip()]
        for sentence in sentences:
            sent_entities = self.extract_entities_from_text(sentence)
            for ent in sent_entities:
                all_entities.setdefault(ent.normalized_name, ent)

            if len(sent_entities) < 2:
                continue

            rel_type = "CO_OCCURS_WITH"
            for candidate_rel, pattern in _RELATION_PATTERNS:
                if pattern.search(sentence):
                    rel_type = candidate_rel
                    break

            # Link primary entities in the same sentence (bounded to avoid O(E^2) noise)
            bounded = sent_entities[:6]
            for i in range(len(bounded)):
                for j in range(i + 1, len(bounded)):
                    src = bounded[i].normalized_name
                    dst = bounded[j].normalized_name
                    if src == dst:
                        continue
                    key = (src, dst, rel_type)
                    if key not in relations_map:
                        relations_map[key] = Relation(
                            source=src,
                            target=dst,
                            relation_type=rel_type,
                            chunk_id=chunk.chunk_id,
                            weight=1.0 if rel_type != "CO_OCCURS_WITH" else 0.6,
                        )

        return GraphExtraction(
            entities=list(all_entities.values()),
            relations=list(relations_map.values()),
        )

    def extract_query_terms(self, query: str) -> list[str]:
        """Extract normalized candidate entity names and keywords for graph lookup."""
        entities = self.extract_entities_from_text(query)
        terms = [e.normalized_name for e in entities]
        # Also include salient lowercase tokens (>=4 chars) for partial entity matching
        for tok in re.findall(r"[a-zA-ZÀ-ÿ0-9_-]{4,}", query.lower()):
            if tok not in _STOP_ENTITIES and tok not in terms:
                terms.append(tok)
        return terms
