#!/usr/bin/env python3
"""Download all required models to the local cache.

Usage: python -m scripts.download_models
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from cache.model_cache import ModelCache


def main():
    print("Media Intelligence — Model Download")
    print("=" * 50)

    cache = ModelCache()
    cache.download_all()

    status = cache.verify()
    for model, ok in status.items():
        print(f"  {model}: {'✓' if ok else '✗ MISSING'}")

    size_mb = cache.get_cache_size() / (1024 * 1024)
    print(f"\nTotal cache size: {size_mb:.1f} MB")
    print("=" * 50)
    print("Models ready.")


if __name__ == "__main__":
    main()
