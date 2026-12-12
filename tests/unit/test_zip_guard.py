"""Security tests for ZipSafetyGuard (Zip Slip, Zip Bomb, max depth, corrupted archives)."""

import io
import zipfile

import pytest

from app.ingestion.zip_guard import ZipSafetyGuard, ZipSecurityError


def _make_zip(files: dict[str, bytes], compress_type: int = zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compress_type) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_zip_safe_extract_nested_files() -> None:
    inner = _make_zip({"docs/policy.md": b"# SLA Policy\nUptime 99.95%."})
    outer = _make_zip(
        {
            "readme.txt": b"Top-level note",
            "nested/inner.zip": inner,
            "__MACOSX/._junk": b"ignore me",
        }
    )
    guard = ZipSafetyGuard(max_depth=3)
    entries = guard.safe_extract(outer, root_name="bundle.zip")

    paths = [e.archive_path for e in entries]
    assert "bundle.zip::readme.txt" in paths
    assert "bundle.zip::nested/inner.zip::docs/policy.md" in paths
    assert len(entries) == 2


def test_zip_slip_path_traversal_rejected() -> None:
    malicious = _make_zip({"../../etc/passwd": b"root:x:0:0"})
    guard = ZipSafetyGuard()
    with pytest.raises(ZipSecurityError) as exc:
        guard.safe_extract(malicious)
    assert exc.value.code == "path_traversal"


def test_zip_absolute_path_rejected() -> None:
    malicious = _make_zip({"/etc/shadow": b"secret"})
    guard = ZipSafetyGuard()
    with pytest.raises(ZipSecurityError) as exc:
        guard.safe_extract(malicious)
    assert exc.value.code == "path_traversal"


def test_zip_bomb_compression_ratio_rejected() -> None:
    # 500 KB of repeated zeros compresses to < 1 KB (>500x ratio)
    bomb = _make_zip({"bomb.txt": b"0" * 500_000})
    guard = ZipSafetyGuard(max_compression_ratio=50.0, ratio_check_min_bytes=100_000)
    with pytest.raises(ZipSecurityError) as exc:
        guard.safe_extract(bomb)
    assert exc.value.code == "zip_bomb_ratio"


def test_zip_bomb_total_size_rejected() -> None:
    payload = _make_zip({"big.txt": b"A" * 2048}, compress_type=zipfile.ZIP_STORED)
    guard = ZipSafetyGuard(max_uncompressed_bytes=1024)
    with pytest.raises(ZipSecurityError) as exc:
        guard.safe_extract(payload)
    assert exc.value.code == "zip_bomb_size"


def test_zip_excessive_nesting_depth_rejected() -> None:
    level4 = _make_zip({"leaf.txt": b"deep"})
    level3 = _make_zip({"l4.zip": level4})
    level2 = _make_zip({"l3.zip": level3})
    level1 = _make_zip({"l2.zip": level2})
    guard = ZipSafetyGuard(max_depth=3)
    with pytest.raises(ZipSecurityError) as exc:
        guard.safe_extract(level1)
    assert exc.value.code == "max_depth_exceeded"


def test_corrupted_zip_rejected() -> None:
    guard = ZipSafetyGuard()
    with pytest.raises(ZipSecurityError) as exc:
        guard.safe_extract(b"not-a-valid-zip-stream")
    assert exc.value.code == "corrupted_archive"
