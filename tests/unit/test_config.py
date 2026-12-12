"""Unit tests for typed application Settings."""

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_default_settings_values() -> None:
    settings = Settings()
    assert settings.opensearch_index == "knowledge_chunks"
    assert settings.rrf_k == 60
    assert settings.ebbinghaus_cold_threshold == 0.20
    assert settings.ebbinghaus_consolidation_threshold == 0.50
    assert settings.zip_max_depth == 3
    assert settings.zip_max_ratio == 100.0


def test_invalid_chunk_overlap_rejected() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(chunk_size=500, chunk_overlap=500)


def test_invalid_ebbinghaus_thresholds_rejected() -> None:
    with pytest.raises(ValidationError, match="ebbinghaus_consolidation_threshold"):
        Settings(ebbinghaus_cold_threshold=0.60, ebbinghaus_consolidation_threshold=0.50)
