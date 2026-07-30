#!/usr/bin/env python3
"""Validate the integrity of generated artifacts.

Usage: python -m scripts.validate --artifact ./artifacts
"""

import argparse
import json
import sys
from pathlib import Path


def validate_artifact(artifact_dir: str) -> dict:
    """Check artifact directory for completeness and integrity."""
    root = Path(artifact_dir)
    results = {"passed": [], "failed": [], "warnings": []}

    checks = [
        # (description, rule, required)
        ("Artifact directory exists", lambda: root.exists(), True),
        ("Database SQL dump", lambda: (root / "database.sql").exists() or (root / "exports").exists(), True),
        ("Schema documentation", lambda: (root / "database_schema.md").exists(), True),
        ("Media index JSON", lambda: (root / "media_index.json").exists(), True),
        ("Embeddings directory", lambda: (root / "embeddings").exists(), True),
        ("Captions directory", lambda: (root / "captions").exists(), False),
        ("Vision metadata directory", lambda: (root / "vision").exists(), False),
        ("Quality metrics directory", lambda: (root / "quality").exists(), False),
        ("Statistics directory", lambda: (root / "statistics").exists(), True),
        ("Duplicate groups", lambda: (root / "duplicates").exists(), True),
        ("Campaigns directory", lambda: (root / "campaigns").exists(), False),
        ("Summary file", lambda: (root / "SUMMARY.md").exists(), True),
        ("Artifact README", lambda: (root / "README.md").exists(), True),
        ("Restore script", lambda: (root / "restore.sh").exists(), True),
    ]

    for desc, check, required in checks:
        try:
            if check():
                results["passed"].append(desc)
            elif required:
                results["failed"].append(f"{desc} — MISSING")
            else:
                results["warnings"].append(f"{desc} — not found (optional)")
        except Exception as e:
            if required:
                results["failed"].append(f"{desc} — ERROR: {e}")
            else:
                results["warnings"].append(f"{desc} — error: {e}")

    # Content checks
    try:
        # Check media index
        media_index = root / "media_index.json"
        if media_index.exists():
            with open(media_index) as f:
                data = json.load(f)
            if len(data) > 0:
                results["passed"].append(f"Media index has {len(data)} entries")
            else:
                results["failed"].append("Media index is empty")

        # Check embeddings
        import numpy as np
        embeddings_file = root / "embeddings" / "embeddings.npy"
        if embeddings_file.exists():
            vectors = np.load(embeddings_file)
            results["passed"].append(f"Embeddings: {len(vectors)} vectors × {vectors.shape[1]}d")
        else:
            results["warnings"].append("Embeddings NPY not found (may be JSON-only export)")

        # Check statistics
        stats_file = root / "statistics" / "summary.json"
        if stats_file.exists():
            with open(stats_file) as f:
                stats = json.load(f)
            results["passed"].append(
                f"Statistics: {stats.get('villas', 0)} villas, "
                f"{stats.get('media', {}).get('unique', 0)} images"
            )

        # Check restore script is executable
        restore_script = root / "restore.sh"
        if restore_script.exists() and restore_script.stat().st_mode & 0o111:
            results["passed"].append("Restore script is executable")
        else:
            results["warnings"].append("Restore script is not executable")

    except Exception as e:
        results["failed"].append(f"Content validation error: {e}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Validate artifact integrity")
    parser.add_argument(
        "--artifact", default="./artifacts", help="Path to artifact directory"
    )
    args = parser.parse_args()

    print("Media Intelligence — Artifact Validation")
    print("=" * 60)

    results = validate_artifact(args.artifact)

    if results["passed"]:
        print("\n✓ PASSED:")
        for r in results["passed"]:
            print(f"  ✓ {r}")

    if results["warnings"]:
        print("\n⚠ WARNINGS:")
        for r in results["warnings"]:
            print(f"  ⚠ {r}")

    if results["failed"]:
        print("\n✗ FAILED:")
        for r in results["failed"]:
            print(f"  ✗ {r}")

    print("\n" + "=" * 60)
    print(f"Total: {len(results['passed'])} passed, "
          f"{len(results['warnings'])} warnings, "
          f"{len(results['failed'])} failed")

    if results["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
