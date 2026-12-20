"""Build / refresh the vector database from the knowledge_base folders.

Usage (from the project root, with the venv active):
    python scripts/ingest.py                      # all personas, local files only
    python scripts/ingest.py --urls               # also download URLs in each sources.txt
    python scripts/ingest.py --persona career --urls
    python scripts/ingest.py --persona legal --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from advisor import knowledge  # noqa: E402
from advisor.config import settings  # noqa: E402
from advisor.personas import PERSONAS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persona", choices=list(PERSONAS), help="Only this assistant (default: all)")
    ap.add_argument("--urls", action="store_true", help="Also fetch URLs listed in sources.txt")
    ap.add_argument("--reset", action="store_true", help="Delete the collection before indexing")
    args = ap.parse_args()

    for pid in [args.persona] if args.persona else list(PERSONAS):
        p = PERSONAS[pid]
        folder = settings.knowledge_base_dir / pid
        print(f"\n{p.icon}  {p.name}  →  collection '{p.collection}'")
        if args.reset:
            knowledge.reset_collection(p.collection)
            print("   collection reset")
        r = knowledge.ingest_directory(p.collection, folder)
        print(f"   files: {r.files} indexed, {r.chunks} chunks")
        errors = list(r.errors)
        if args.urls:
            urls = knowledge.read_sources_file(folder)
            ru = knowledge.ingest_urls(p.collection, urls)
            print(f"   urls:  {ru.files}/{len(urls)} indexed, {ru.chunks} chunks")
            errors += ru.errors
        for e in errors:
            print(f"   ! {e}")
        stats = knowledge.collection_stats(p.collection)
        print(f"   total in collection: {stats['chunks']} chunks from {len(stats['sources'])} sources")


if __name__ == "__main__":
    main()
