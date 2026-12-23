"""Create (or document) the Atlas Vector Search index for knowledge chunks.

Default mode is SAFE: it validates the index artifact against the runtime query scope
and prints step-by-step Atlas UI instructions. Nothing remote happens unless you pass
`--apply` AND Atlas Admin API credentials are configured.

Usage:
    uv run python -m scripts.create_vector_index            # validate + print instructions
    uv run python -m scripts.create_vector_index --apply    # Atlas Admin API (explicit opt-in)

`--apply` calls the Atlas Admin API (digest auth) to create/replace the index on the
configured cluster. It never touches data and never runs queries.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from scripts._common import banner, load_settings, mask

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_PATH = PROJECT_ROOT / "infrastructure" / "atlas" / "knowledge_vector_index.json"

EXPECTED_DIMENSION = 384
EXPECTED_SIMILARITY = "cosine"
REQUIRED_FILTERS = {
    "organization_id",
    "subject_id",
    "exam_id",
    "question_id",
    "question_no",
    "knowledge_version",
    "approved",
}


def validate_artifact(doc: dict[str, Any]) -> list[str]:
    """Return a list of validation problems (empty = valid)."""
    problems: list[str] = []
    if doc.get("type") != "vectorSearch":
        problems.append(f"type must be 'vectorSearch', got {doc.get('type')!r}")
    fields = (doc.get("definition") or {}).get("fields") or []
    vectors = [f for f in fields if f.get("type") == "vector"]
    filters = {f.get("path") for f in fields if f.get("type") == "filter"}
    if len(vectors) != 1:
        problems.append(f"exactly one vector field expected, got {len(vectors)}")
    else:
        vec = vectors[0]
        if vec.get("path") != "embedding":
            problems.append(f"vector path must be 'embedding' (runtime query path), got {vec.get('path')!r}")
        if vec.get("numDimensions") != EXPECTED_DIMENSION:
            problems.append(
                f"numDimensions must be {EXPECTED_DIMENSION} (BGE-small-en-v1.5), got {vec.get('numDimensions')!r}"
            )
        if vec.get("similarity") != EXPECTED_SIMILARITY:
            problems.append(f"similarity must be '{EXPECTED_SIMILARITY}', got {vec.get('similarity')!r}")
    missing = REQUIRED_FILTERS - filters
    if missing:
        problems.append(f"missing filter paths used by runtime queries: {sorted(missing)}")
    if not doc.get("name"):
        problems.append("index name is required")
    return problems


def print_atlas_instructions(settings: Any, doc: dict[str, Any]) -> None:
    banner("Atlas UI instructions (no remote call made)")
    print(f"Index name:    {doc.get('name')}")
    print(f"Collection:    {settings.vector_collection}")
    print(f"App database:  {settings.mongodb_database}")
    print(f"Cluster:       {settings.atlas_cluster_name or '<your cluster>'} (group {settings.atlas_group_id or '<project id>'})")
    print()
    print("1. Open Atlas UI -> your project -> Search -> Create Search Index.")
    print("2. Choose 'Atlas Search' -> JSON Editor (vectorSearch definition).")
    print(f"3. Paste the contents of: {ARTIFACT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"4. Set database = {settings.mongodb_database}, collection = {settings.vector_collection}.")
    print("5. Create the index and wait for it to build (status -> READY).")
    print("6. Set ATLAS_VECTOR_SEARCH_ENABLED=true to route queries through Atlas")
    print("   (otherwise the deterministic local cosine fallback in vector_search.py is used).")
    print()
    print("Or run with --apply to create it via the Atlas Admin API (requires")
    print("ATLAS_PUBLIC_KEY / ATLAS_PRIVATE_KEY / ATLAS_GROUP_ID / ATLAS_CLUSTER_NAME).")


async def apply_via_admin_api(settings: Any, doc: dict[str, Any]) -> int:
    """Create/replace the index via the Atlas Admin API (explicit opt-in)."""
    public_key = settings.atlas_public_key.get_secret_value()
    private_key = settings.atlas_private_key.get_secret_value()
    group_id = settings.atlas_group_id
    cluster = settings.atlas_cluster_name
    missing = [
        name
        for name, ok in (
            ("ATLAS_PUBLIC_KEY", bool(public_key)),
            ("ATLAS_PRIVATE_KEY", bool(private_key)),
            ("ATLAS_GROUP_ID", bool(group_id)),
            ("ATLAS_CLUSTER_NAME", bool(cluster)),
        )
        if not ok
    ]
    if missing:
        print(f"[error] missing Atlas Admin API settings: {', '.join(missing)}")
        return 1

    import httpx

    url = (
        f"https://cloud.mongodb.com/api/atlas/v2/groups/{group_id}"
        f"/clusters/{cluster}/search/indexes/{settings.mongodb_database}/{settings.vector_collection}"
    )
    payload = {
        "name": doc["name"],
        "type": doc.get("type", "vectorSearch"),
        "definition": doc.get("definition", {}),
    }
    banner("Atlas Admin API (explicit --apply)")
    print(f"POST {url}")
    print(f"public key: {mask(public_key)}  private key: {mask(private_key)}")
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                json=payload,
                auth=httpx.DigestAuth(public_key, private_key),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
    except Exception as exc:
        print(f"[error] request failed: {type(exc).__name__}: {exc}")
        return 1
    if resp.status_code in (200, 201):
        print(f"OK: index '{doc['name']}' submitted (HTTP {resp.status_code}).")
        print("Monitor build status in Atlas UI -> Search -> Indexes.")
        return 0
    if resp.status_code == 409:
        print(f"Index '{doc['name']}' already exists (HTTP 409).")
        print("Delete/re-create it in the Atlas UI if the definition changed.")
        return 0
    print(f"[error] Atlas Admin API returned HTTP {resp.status_code}: {resp.text[:300]}")
    return 1


def main_sync(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate/document/create the Atlas Vector Search index.")
    parser.add_argument("--apply", action="store_true", help="Create the index via the Atlas Admin API (opt-in).")
    args = parser.parse_args(argv)

    settings = load_settings()
    if not ARTIFACT_PATH.exists():
        print(f"[error] index artifact not found: {ARTIFACT_PATH}")
        return 1
    doc = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))

    banner("knowledge_vector_index validation")
    problems = validate_artifact(doc)
    if problems:
        for p in problems:
            print(f"[invalid] {p}")
        return 1
    print(f"artifact:   {ARTIFACT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"index:      {doc['name']}  (vector: embedding, {EXPECTED_DIMENSION}-dim, {EXPECTED_SIMILARITY})")
    print(f"filters:    {', '.join(sorted(REQUIRED_FILTERS))}")
    print(f"collection: {settings.vector_collection} @ {settings.mongodb_database}")
    print(f"atlas_vector_search_enabled: {settings.atlas_vector_search_enabled}")
    print("validation: OK (matches runtime query scope)")

    if not args.apply:
        print_atlas_instructions(settings, doc)
        print("\nNo remote call was made (pass --apply to create via the Atlas Admin API).")
        return 0

    if not settings.atlas_vector_search_enabled:
        print("\n[note] ATLAS_VECTOR_SEARCH_ENABLED=false; the index can still be created,")
        print("       but queries keep using the local cosine fallback until you enable it.")
    import asyncio

    return int(asyncio.run(apply_via_admin_api(settings, doc)))


def main(argv: list[str] | None = None) -> int:
    return main_sync(argv)


if __name__ == "__main__":
    sys.exit(main())
