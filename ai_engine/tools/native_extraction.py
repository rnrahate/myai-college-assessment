"""Native document inspection and licence-safe extraction.

PDF text/images come from pypdf (BSD); DOCX from python-docx; images are inspected
with Pillow. PyMuPDF is NOT used unless the owner explicitly approves its AGPL/commercial
licence (settings.allow_pymupdf and settings.pymupdf_license_approved). With the default
backend, scanned PDF pages use embedded page images for hosted OCR; pages that contain
no extractable text or image are reported as unresolved (never hallucinated).
"""

from __future__ import annotations

import io
import zipfile
from typing import Any

_MIN_NATIVE_CHARS = 40


def _image_mime(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    return "image/png"


def _extract_pdf(data: bytes, max_pages: int) -> tuple[list[dict[str, Any]], list[str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages: list[dict[str, Any]] = []
    warnings: list[str] = []
    total = len(reader.pages)
    if total > max_pages:
        from app.core.exceptions import PayloadTooLargeError

        raise PayloadTooLargeError(f"PDF has {total} pages, exceeding the {max_pages}-page limit.")
    for i, page in enumerate(reader.pages):
        page_no = i + 1
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
            warnings.append(f"page {page_no}: native text extraction failed")
        try:
            images = list(page.images)
        except Exception:
            images = []
        image_count = len(images)
        stripped = text.strip()
        if len(stripped) >= _MIN_NATIVE_CHARS:
            kind = "mixed" if image_count else "native"
            needs_ocr = False
            reason = "native_text_available"
            if image_count:
                reason = "native_text_with_embedded_images"
        elif stripped and image_count == 0:
            kind = "native"
            needs_ocr = False
            reason = "short_native_text_no_images"
        elif image_count:
            kind = "scanned"
            needs_ocr = True
            reason = "scanned_or_image_only_page"
        else:
            kind = "empty"
            needs_ocr = True
            reason = "no_text_or_image_on_page"
        pages.append(
            {
                "page_no": page_no,
                "source_kind": kind,
                "native_text": text,
                "text": text,
                "needs_ocr": needs_ocr,
                "ocr_status": "not_needed" if not needs_ocr else "pending",
                "ocr_provider": None,
                "confidence": None,
                "embedded_images": image_count,
                "needs_review": False,
                "reason": reason,
            }
        )
    return pages, warnings


def _extract_pdf_page_image(data: bytes, page_no: int) -> tuple[bytes, str] | None:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if page_no < 1 or page_no > len(reader.pages):
        return None
    try:
        images = list(reader.pages[page_no - 1].images)
    except Exception:
        return None
    if not images:
        return None
    best = max(images, key=lambda im: len(im.data))
    raw = best.data
    mime = _image_mime(raw)
    if mime == "image/png" and not raw.startswith(b"\x89PNG"):
        # Unknown/unsupported embedded encoding (e.g. CMYK JPX) -> let Pillow normalise.
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as img:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                raw = buf.getvalue()
                mime = "image/png"
        except Exception:
            return None
    return raw, mime


def _extract_docx(data: bytes) -> tuple[list[dict[str, Any]], list[str]]:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts: list[str] = []
    for p in doc.paragraphs:
        if p.text and p.text.strip():
            parts.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = "\n".join(parts).strip()
    media: list[bytes] = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        for name in sorted(n for n in zf.namelist() if n.startswith("word/media/")):
            blob = zf.read(name)
            if blob[:8] == b"\x89PNG\r\n\x1a\n" or blob[:3] == b"\xff\xd8\xff":
                media.append(blob)
    except Exception:
        pass
    warnings: list[str] = []
    if len(text) >= _MIN_NATIVE_CHARS:
        pages = [
            {
                "page_no": 1,
                "source_kind": "mixed" if media else "native",
                "native_text": text,
                "text": text,
                "needs_ocr": False,
                "ocr_status": "not_needed",
                "ocr_provider": None,
                "confidence": None,
                "embedded_images": len(media),
                "needs_review": False,
                "reason": "native_text_available" if not media else "native_text_with_embedded_images",
            }
        ]
        return pages, warnings
    if media:
        pages = []
        for idx, _blob in enumerate(media):
            pages.append(
                {
                    "page_no": idx + 1,
                    "source_kind": "scanned",
                    "native_text": "",
                    "text": "",
                    "needs_ocr": True,
                    "ocr_status": "pending",
                    "ocr_provider": None,
                    "confidence": None,
                    "embedded_images": 1,
                    "needs_review": False,
                    "reason": "docx_image_only_page",
                }
            )
        return pages, warnings
    warnings.append("DOCX contained no extractable text")
    return (
        [
            {
                "page_no": 1,
                "source_kind": "empty",
                "native_text": text,
                "text": text,
                "needs_ocr": True,
                "ocr_status": "pending",
                "ocr_provider": None,
                "confidence": None,
                "embedded_images": 0,
                "needs_review": False,
                "reason": "no_text_in_document",
            }
        ],
        warnings,
    )


def _extract_image(data: bytes) -> tuple[list[dict[str, Any]], list[str]]:
    return (
        [
            {
                "page_no": 1,
                "source_kind": "image",
                "native_text": "",
                "text": "",
                "needs_ocr": True,
                "ocr_status": "pending",
                "ocr_provider": None,
                "confidence": None,
                "embedded_images": 1,
                "needs_review": False,
                "reason": "image_upload",
            }
        ],
        [],
    )


def extract_document(data: bytes, detected_type: str, *, max_pages: int = 60) -> dict[str, Any]:
    """Inspect a document's actual content and return a page-structured extraction skeleton."""
    if detected_type == "pdf":
        pages, warnings = _extract_pdf(data, max_pages)
    elif detected_type == "docx":
        pages, warnings = _extract_docx(data)
    elif detected_type in {"png", "jpeg", "jpg"}:
        pages, warnings = _extract_image(data)
    else:
        raise ValueError(f"Unsupported detected_type: {detected_type}")
    return {
        "pages": pages,
        "total_pages": len(pages),
        "native_chars": sum(len(p.get("native_text") or "") for p in pages),
        "needs_ocr_pages": [p["page_no"] for p in pages if p["needs_ocr"]],
        "warnings": warnings,
    }


def get_page_ocr_input(data: bytes, detected_type: str, page_no: int) -> tuple[bytes, str] | None:
    """Return (image_bytes, mime_type) for hosted OCR of a page that needs OCR, or None."""
    if detected_type in {"png", "jpeg", "jpg"}:
        return data, "image/jpeg" if detected_type in {"jpeg", "jpg"} else "image/png"
    if detected_type == "pdf":
        return _extract_pdf_page_image(data, page_no)
    if detected_type == "docx":
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
            media = [zf.read(n) for n in sorted(n for n in zf.namelist() if n.startswith("word/media/"))]
            media = [b for b in media if b[:8] == b"\x89PNG\r\n\x1a\n" or b[:3] == b"\xff\xd8\xff"]
            if 1 <= page_no <= len(media):
                raw = media[page_no - 1]
                return raw, _image_mime(raw)
        except Exception:
            return None
    return None
