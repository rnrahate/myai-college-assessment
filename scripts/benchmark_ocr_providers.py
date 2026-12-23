"""Benchmark script comparing PaddleOCR-VL-1.8 and MiniCPM-OCR-1.0.

Evaluates CER, WER, extraction completeness, latency, and cost/credits across
synthetic or authorized typed and handwritten English documents.

Usage:
    uv run python scripts/benchmark_ocr_providers.py --manifest data/ocr_benchmark.json
    uv run python scripts/benchmark_ocr_providers.py --dry-run

Does NOT claim production accuracy before real benchmark runs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from ai_engine.tools.minicpm_ocr import MiniCPMOCRAdapter
from ai_engine.tools.paddle_ocr import PaddleOCRAdapter
from app.core.config import get_settings


def _levenshtein(a: list[Any], b: list[Any]) -> int:
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        curr = [i]
        for j, y in enumerate(b, start=1):
            cost = 0 if x == y else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = list(reference.strip())
    hyp = list(hypothesis.strip())
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(_levenshtein(ref, hyp) / len(ref), 4)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = reference.strip().split()
    hyp = hypothesis.strip().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(_levenshtein(ref, hyp) / len(ref), 4)


def compute_completeness(reference: str, hypothesis: str) -> float:
    ref_tokens = set(reference.lower().split())
    if not ref_tokens:
        return 1.0
    hyp_tokens = set(hypothesis.lower().split())
    return round(len(ref_tokens & hyp_tokens) / len(ref_tokens), 4)


async def run_benchmark(manifest_path: Path | None, *, dry_run: bool = False) -> dict[str, Any]:
    settings = get_settings()
    if dry_run or manifest_path is None:
        sample_ref = "Newton's second law states that F = m * a."
        sample_hyp = "Newton's second law states that F = m * a."
        return {
            "mode": "dry_run",
            "providers": ["paddleocr_hosted", "modelbest"],
            "sample_metrics": {
                "cer": compute_cer(sample_ref, sample_hyp),
                "wer": compute_wer(sample_ref, sample_hyp),
                "completeness": compute_completeness(sample_ref, sample_hyp),
            },
            "note": "Provide --manifest pointing to a JSON list of {image_path, mime_type, ground_truth} to run live benchmarks.",
        }

    items = json.loads(await asyncio.to_thread(manifest_path.read_text, encoding="utf-8"))
    adapters: list[tuple[str, Any]] = []
    if settings.paddleocr_access_token.get_secret_value():
        adapters.append(
            (
                "paddleocr_hosted",
                PaddleOCRAdapter(
                    token=settings.paddleocr_access_token.get_secret_value(),
                    base_url=settings.paddleocr_api_url,
                    model=settings.paddleocr_model,
                    timeout_seconds=settings.ocr_request_timeout_seconds,
                ),
            )
        )
    if settings.modelbest_ocr_enabled and settings.modelbest_api_key.get_secret_value():
        adapters.append(
            (
                "modelbest",
                MiniCPMOCRAdapter(
                    api_key=settings.modelbest_api_key.get_secret_value(),
                    base_url=settings.modelbest_base_url,
                    model=settings.modelbest_ocr_model,
                    timeout_seconds=settings.ocr_request_timeout_seconds,
                    input_credits_per_1m=settings.modelbest_input_credits_per_1m,
                    output_credits_per_1m=settings.modelbest_output_credits_per_1m,
                ),
            )
        )

    results: list[dict[str, Any]] = []
    for item in items:
        img_path = Path(item["image_path"])
        data = await asyncio.to_thread(img_path.read_bytes)
        mime_type = item.get("mime_type", "image/png")
        ground_truth = str(item.get("ground_truth", ""))
        for provider_name, adapter in adapters:
            t0 = time.perf_counter()
            row: dict[str, Any] = {"file": img_path.name, "provider": provider_name}
            try:
                res = await adapter.recognize_page(image_bytes=data, mime_type=mime_type, filename=img_path.name)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                meta = res.raw_meta if isinstance(res.raw_meta, dict) else {}
                row.update(
                    {
                        "status": "ok",
                        "cer": compute_cer(ground_truth, res.text),
                        "wer": compute_wer(ground_truth, res.text),
                        "completeness": compute_completeness(ground_truth, res.text),
                        "latency_ms": elapsed_ms,
                        "input_tokens": meta.get("input_tokens", 0),
                        "output_tokens": meta.get("output_tokens", 0),
                        "credits_used": meta.get("credits_used"),
                        "billing_unit": meta.get("billing_unit", "quota" if provider_name == "paddleocr_hosted" else "usd"),
                    }
                )
            except Exception as exc:
                row.update(
                    {
                        "status": "error",
                        "error": type(exc).__name__,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                    }
                )
            results.append(row)
    return {"mode": "live", "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PaddleOCR and MiniCPM-OCR.")
    parser.add_argument("--manifest", type=Path, default=None, help="JSON manifest of benchmark documents.")
    parser.add_argument("--dry-run", action="store_true", help="Run metric self-check without live API calls.")
    args = parser.parse_args()
    report = asyncio.run(run_benchmark(args.manifest, dry_run=args.dry_run))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
