"""Native extraction: text layer vs needs-OCR detection, OCR input selection."""

from __future__ import annotations

import pytest

from ai_engine.tools.native_extraction import extract_document, get_page_ocr_input
from tests.conftest import make_blank_pdf, make_text_pdf

LONG_TEXT = """PHY101 Midterm Examination
Q1. State Newton's second law of motion and define each term used. (4 marks)
Q2. A body of mass 5 kg is acted upon by a net force of 20 N. Calculate the acceleration. (6 marks)
"""


def test_text_pdf_is_extracted_natively() -> None:
    info = extract_document(make_text_pdf(LONG_TEXT), "pdf")
    assert info["total_pages"] == 1
    assert info["needs_ocr_pages"] == []
    assert "Newton" in info["pages"][0]["text"]
    assert info["pages"][0]["needs_ocr"] is False


def test_blank_pdf_pages_need_ocr() -> None:
    info = extract_document(make_blank_pdf(2), "pdf")
    assert info["total_pages"] == 2
    assert info["needs_ocr_pages"] == [1, 2]
    assert info["pages"][0]["reason"] in {"no_text_or_image_on_page", "scanned_or_image_only_page"}


def test_short_native_text_without_images_is_not_sent_to_ocr() -> None:
    # Below the 40-char native threshold but with no embedded image there is nothing
    # for OCR to read: the page is flagged for review instead of being re-OCR'd.
    info = extract_document(make_text_pdf("Q1. hi"), "pdf")
    assert info["needs_ocr_pages"] == []
    assert info["pages"][0]["reason"] == "short_native_text_no_images"
    assert info["pages"][0]["ocr_status"] == "not_needed"


def test_page_limit_raises_payload_too_large() -> None:
    from app.core.exceptions import PayloadTooLargeError

    with pytest.raises(PayloadTooLargeError):
        extract_document(make_blank_pdf(3), "pdf", max_pages=2)


def test_ocr_input_is_none_for_page_without_image() -> None:
    # No embedded image -> the gateway falls back to sha256-keyed offline fixtures.
    assert get_page_ocr_input(make_blank_pdf(1), "pdf", 1) is None


def test_image_upload_uses_the_whole_file_as_ocr_input() -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    data, mime = get_page_ocr_input(png, "png", 1)  # type: ignore[misc]
    assert data == png
    assert mime == "image/png"
