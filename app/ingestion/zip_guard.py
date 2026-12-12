"""Security-hardened recursive ZIP extraction guarding against Zip Slip, Zip Bombs, and deep nesting."""

import io
import zipfile
from pathlib import PurePosixPath

from app.ingestion.models import ExtractedZipEntry


class ZipSecurityError(ValueError):
    """Raised when an uploaded ZIP archive violates security invariants."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ZipSafetyGuard:
    """Validates and unpacks ZIP archives completely in memory with strict safety bounds."""

    def __init__(
        self,
        max_files: int = 50,
        max_uncompressed_bytes: int = 50 * 1024 * 1024,
        max_compression_ratio: float = 100.0,
        max_depth: int = 3,
        ratio_check_min_bytes: int = 100_000,
    ) -> None:
        self.max_files = max_files
        self.max_uncompressed_bytes = max_uncompressed_bytes
        self.max_compression_ratio = max_compression_ratio
        self.max_depth = max_depth
        self.ratio_check_min_bytes = ratio_check_min_bytes

    def safe_extract(
        self,
        zip_bytes: bytes,
        root_name: str = "archive.zip",
    ) -> list[ExtractedZipEntry]:
        """Recursively unpack a ZIP archive while enforcing path, size, ratio, and depth limits."""
        entries: list[ExtractedZipEntry] = []
        state = {"total_bytes": 0, "total_files": 0}
        self._extract_recursive(
            zip_bytes=zip_bytes,
            prefix=root_name,
            depth=1,
            entries=entries,
            state=state,
        )
        return entries

    def _extract_recursive(
        self,
        zip_bytes: bytes,
        prefix: str,
        depth: int,
        entries: list[ExtractedZipEntry],
        state: dict[str, int],
    ) -> None:
        if depth > self.max_depth:
            raise ZipSecurityError(
                "max_depth_exceeded",
                f"Nested ZIP depth {depth} exceeds limit of {self.max_depth}.",
            )

        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile as exc:
            raise ZipSecurityError("corrupted_archive", f"Invalid or corrupted ZIP archive: {prefix}") from exc

        with zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue

                raw_name = info.filename.replace("\\", "/")
                if raw_name.startswith("__MACOSX/") or "/.DS_Store" in raw_name or raw_name == ".DS_Store":
                    continue

                self._validate_member_path(raw_name)

                state["total_files"] += 1
                if state["total_files"] > self.max_files:
                    raise ZipSecurityError(
                        "max_files_exceeded",
                        f"ZIP archive contains more than {self.max_files} files.",
                    )

                if info.file_size > self.ratio_check_min_bytes:
                    compressed = max(1, info.compress_size)
                    ratio = info.file_size / compressed
                    if ratio > self.max_compression_ratio:
                        raise ZipSecurityError(
                            "zip_bomb_ratio",
                            f"Suspicious compression ratio ({ratio:.1f}x > {self.max_compression_ratio}x) on '{raw_name}'.",
                        )

                if state["total_bytes"] + info.file_size > self.max_uncompressed_bytes:
                    raise ZipSecurityError(
                        "zip_bomb_size",
                        f"Uncompressed ZIP payload exceeds {self.max_uncompressed_bytes} bytes.",
                    )

                try:
                    data = self._read_bounded(zf, info, remaining=self.max_uncompressed_bytes - state["total_bytes"])
                except zipfile.BadZipFile as exc:
                    raise ZipSecurityError("corrupted_archive", f"Corrupted entry '{raw_name}' in {prefix}") from exc

                state["total_bytes"] += len(data)
                if len(data) > self.ratio_check_min_bytes:
                    compressed = max(1, info.compress_size)
                    if (len(data) / compressed) > self.max_compression_ratio:
                        raise ZipSecurityError(
                            "zip_bomb_ratio",
                            f"Actual decompressed ratio exceeds {self.max_compression_ratio}x on '{raw_name}'.",
                        )

                full_archive_path = f"{prefix}::{raw_name}"
                filename = PurePosixPath(raw_name).name

                if filename.lower().endswith(".zip"):
                    self._extract_recursive(
                        zip_bytes=data,
                        prefix=full_archive_path,
                        depth=depth + 1,
                        entries=entries,
                        state=state,
                    )
                else:
                    entries.append(
                        ExtractedZipEntry(
                            filename=filename,
                            archive_path=full_archive_path,
                            content=data,
                            depth=depth,
                        )
                    )

    @staticmethod
    def _validate_member_path(member_path: str) -> None:
        if member_path.startswith("/") or member_path.startswith("~") or ":" in member_path.split("/")[0]:
            raise ZipSecurityError(
                "path_traversal",
                f"Absolute path forbidden in ZIP archive: '{member_path}'.",
            )
        posix = PurePosixPath(member_path)
        if any(part == ".." for part in posix.parts):
            raise ZipSecurityError(
                "path_traversal",
                f"Path traversal ('..') forbidden in ZIP archive: '{member_path}'.",
            )

    @staticmethod
    def _read_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, remaining: int) -> bytes:
        with zf.open(info, "r") as stream:
            chunk = stream.read(remaining + 1)
            if len(chunk) > remaining:
                raise ZipSecurityError(
                    "zip_bomb_size",
                    f"Decompressed stream for '{info.filename}' exceeded safety byte cap.",
                )
            return chunk
