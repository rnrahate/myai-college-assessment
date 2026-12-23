"""Upload validation: actual content inspection, size/page quotas and quarantine heuristics.

Validation always happens BEFORE a file becomes the current submission pointer.
Files failing validation are rejected; the previous valid file stays untouched.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any

from app.core.exceptions import (
    PayloadTooLargeError,
    QuarantinedFileError,
    UnsupportedMediaError,
    ValidationAppError,
)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".jpg", ".jpeg", ".png"}
EICAR = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ \-()]+")
_PDF_DANGEROUS = [b"/JavaScript", b"/JS", b"/Launch", b"/OpenAction", b"/EmbeddedFile", b"/RichMedia", b"/XFA"]


@dataclass
class UploadInfo:
    data: bytes
    filename: str
    content_type: str
    extension: str
    detected_type: str
    size: int
    sha256: str
    pages: int
    warnings: list[str] = field(default_factory=list)


def sanitize_filename(filename: str) -> str:
    name = (filename or "upload").replace("\\", "/").split("/")[-1].strip()
    name = _SAFE_NAME.sub("_", name)[:120] or "upload"
    return name


def _detect_type(data: bytes, filename: str) -> str:
    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:4] == b"PK\x03\x04":
        return "docx"
    if data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise UnsupportedMediaError("Legacy .doc files are not supported; convert to PDF or DOCX.")
    if data[:5].lower() == b"<!doc" or data[:6].lower() == b"<html>" or data[:5].lower() == b"<?xml":
        raise UnsupportedMediaError("HTML/XML uploads are not accepted.")
    return "unknown"


def _zip_ratio_and_entries(data: bytes) -> tuple[list[str], int, int]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise UnsupportedMediaError("Corrupt DOCX/ZIP container.") from exc
    names = zf.namelist()
    total_uncompressed = sum(max(0, i.file_size) for i in zf.infolist())
    total_compressed = sum(max(0, i.compress_size) for i in zf.infolist()) or 1
    return names, total_uncompressed, total_uncompressed // total_compressed


def _docx_page_count(data: bytes) -> int:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        if "docProps/app.xml" in zf.namelist():
            xml = zf.read("docProps/app.xml").decode("utf-8", errors="ignore")
            m = re.search(r"<Pages>(\d+)</Pages>", xml)
            if m:
                return max(1, int(m.group(1)))
    except Exception:
        pass
    return 1


def inspect_upload(
    data: bytes,
    filename: str,
    content_type: str | None = None,
    *,
    max_bytes: int = 25 * 1024 * 1024,
    max_pages: int = 60,
    allowed_types: set[str] | None = None,
) -> UploadInfo:
    """Validate raw upload bytes. Raises typed errors on any violation."""
    if not data:
        raise ValidationAppError("Uploaded file is empty.")
    if len(data) > max_bytes:
        raise PayloadTooLargeError(
            f"File exceeds the {max_bytes // (1024 * 1024)} MB limit.",
            details={"size": len(data), "max_bytes": max_bytes},
        )
    if EICAR in data:
        raise QuarantinedFileError("File matched a malware test signature and was quarantined.")
    clean_name = sanitize_filename(filename)
    ext = "." + clean_name.rsplit(".", 1)[-1].lower() if "." in clean_name else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedMediaError(
            "Only PDF, DOCX, JPG/JPEG and PNG files are accepted.", details={"extension": ext}
        )
    detected = _detect_type(data, clean_name)
    if detected == "unknown":
        raise UnsupportedMediaError("File content does not match an accepted format (magic bytes check failed).")
    ext_map = {"pdf": {".pdf"}, "png": {".png"}, "jpeg": {".jpg", ".jpeg"}, "docx": {".docx"}}
    if ext not in ext_map[detected]:
        raise UnsupportedMediaError(
            f"File extension {ext} does not match detected content type {detected}.",
            details={"extension": ext, "detected": detected},
        )
    if allowed_types is not None and detected not in allowed_types:
        raise UnsupportedMediaError(f"Content type {detected} is not allowed for this upload.", details={"detected": detected})

    warnings: list[str] = []
    pages = 1
    if detected == "pdf":
        lowered = data.lower()
        if b"javascript" in lowered and any(tok in data for tok in _PDF_DANGEROUS):
            raise QuarantinedFileError("PDF contains active/scripted content and was quarantined.")
        if b"/launch" in lowered or b"/embeddedfile" in lowered:
            raise QuarantinedFileError("PDF contains embedded files or launch actions and was quarantined.")
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(io.BytesIO(data))
        except (PdfReadError, Exception) as exc:
            raise UnsupportedMediaError("PDF could not be parsed safely.") from exc
        if reader.is_encrypted:
            raise UnsupportedMediaError("Encrypted/password-protected PDFs are not accepted.")
        pages = len(reader.pages)
        if pages == 0:
            raise ValidationAppError("PDF contains no pages.")
        if pages > max_pages:
            raise PayloadTooLargeError(
                f"PDF has {pages} pages, exceeding the {max_pages}-page limit.",
                details={"pages": pages, "max_pages": max_pages},
            )
    elif detected == "docx":
        names, total_uncompressed, ratio = _zip_ratio_and_entries(data)
        if "word/document.xml" not in names or "[Content_Types].xml" not in names:
            raise UnsupportedMediaError("ZIP container is not a valid DOCX document.")
        if total_uncompressed > 200 * 1024 * 1024 or ratio > 200:
            raise QuarantinedFileError("DOCX expansion ratio/size is unsafe (possible archive bomb).")
        lower_names = [n.lower() for n in names]
        if any("vbaproject.bin" in n or "activex" in n or n.startswith("word/embeddings/") for n in lower_names):
            raise QuarantinedFileError("DOCX contains macros, ActiveX or embedded objects and was quarantined.")
        try:
            from docx import Document

            doc = Document(io.BytesIO(data))
            _ = len(doc.paragraphs)
        except Exception as exc:
            raise UnsupportedMediaError("DOCX could not be parsed safely.") from exc
        pages = _docx_page_count(data)
        if pages > max_pages:
            raise PayloadTooLargeError(f"DOCX exceeds the {max_pages}-page limit.", details={"pages": pages})
    elif detected in {"png", "jpeg"}:
        from PIL import Image

        try:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
            with Image.open(io.BytesIO(data)) as img2:
                w, h = img2.size
        except Exception as exc:
            raise UnsupportedMediaError("Image could not be decoded safely.") from exc
        if w * h > 40_000_000:
            raise PayloadTooLargeError("Image pixel dimensions are too large.")
        if w < 20 or h < 20:
            raise ValidationAppError("Image is too small to be a legible document.")
        pages = 1

    normalized_ct = {
        "pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "png": "image/png",
        "jpeg": "image/jpeg",
    }[detected]
    return UploadInfo(
        data=data,
        filename=clean_name,
        content_type=normalized_ct,
        extension=ext,
        detected_type=detected,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        pages=pages,
        warnings=warnings,
    )


def preview_bytes(info: dict[str, Any], data: bytes) -> dict[str, Any]:
    """Build safe preview payload metadata for a stored document."""
    return {
        "document_id": info.get("id"),
        "file_id": info.get("file_id"),
        "filename": info.get("filename"),
        "content_type": info.get("content_type"),
        "size": info.get("size"),
        "pages": info.get("pages", 1),
        "sha256": info.get("sha256"),
        "version": info.get("version", 1),
    }
