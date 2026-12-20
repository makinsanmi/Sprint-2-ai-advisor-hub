"""Keep the knowledge bases up to date without the app running.

    python scripts/kb_sync.py                 # one pass: folders + sources.txt URLs + feeds.txt
    python scripts/kb_sync.py --local-only    # folders only (no network)
    python scripts/kb_sync.py --watch         # run forever (folder watch every 30 s, remote hourly)

Schedule the one-pass form with cron / Windows Task Scheduler for unattended updates.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from advisor import kb_sync  # noqa: E402
from advisor.config import settings  # noqa: E402
from advisor.personas import PERSONAS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persona", choices=list(PERSONAS))
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    pids = [args.persona] if args.persona else list(PERSONAS)
    last_remote = 0.0
    while True:
        remote = not args.local_only and time.time() - last_remote >= settings.kb_sync_interval_min * 60
        for pid in pids:
            r = kb_sync.sync_persona(pid, remote=remote)
            print(f"[{time.strftime('%H:%M:%S')}] {PERSONAS[pid].name:<26} {r.summary()}")
            for e in r.errors:
                print("   !", e)
        if remote:
            last_remote = time.time()
        if not args.watch:
            break
        time.sleep(settings.kb_watch_interval_s)


if __name__ == "__main__":
    main()
