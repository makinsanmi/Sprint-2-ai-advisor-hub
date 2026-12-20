"""Automated & real-time knowledge-base updates.

* Folder watch (every KB_WATCH_INTERVAL_S, default 30 s): new, changed or deleted files
  in knowledge_base/<assistant>/ are detected by content hash and re-indexed / removed.
* Source refresh (every KB_SYNC_INTERVAL_MIN, default 60 min): every URL in sources.txt
  is re-checked with conditional requests (ETag / Last-Modified); changed pages are
  re-indexed (old chunks removed first, so nothing goes stale).
* Live feeds (same schedule): RSS/Atom feeds in feeds.txt add each new item (title,
  date, summary, link) as a dated document — e.g. new federal rules, FDA announcements,
  library release notes.

State lives in the kb_sources table; every run is logged as a 'kb_sync' event.
Run in the app (background thread) or standalone:  python scripts/kb_sync.py --watch
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from langchain_core.documents import Document

from . import db, knowledge
from .config import settings
from .observability import log, log_event
from .personas import PERSONAS

_lock = threading.Lock()
MAX_FEED_ITEMS = 25


@dataclass
class SyncReport:
    persona: str
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    chunks: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)

    def summary(self) -> str:
        return (f"{len(self.added)} added · {len(self.updated)} updated · {len(self.removed)} removed · "
                f"{self.unchanged} unchanged" + (f" · {len(self.errors)} errors" if self.errors else ""))


def _sha(data: bytes | str) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def _state(collection: str) -> dict[str, dict]:
    return {r["source"]: r for r in db.query("SELECT * FROM kb_sources WHERE collection = ?", (collection,))}


def _save(collection: str, source: str, kind: str, **fields) -> None:
    t = db.now()
    row = {"content_hash": None, "etag": None, "last_modified": None, "chunks": None, "status": "ok",
           "error": None, "last_changed": None, **fields}
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO kb_sources (collection, source, kind, content_hash, etag, last_modified, chunks, status, "
            "error, last_checked, last_changed) VALUES (?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(collection, source) DO UPDATE SET content_hash=COALESCE(excluded.content_hash, content_hash),"
            " etag=COALESCE(excluded.etag, etag), last_modified=COALESCE(excluded.last_modified, last_modified),"
            " chunks=COALESCE(excluded.chunks, chunks), status=excluded.status, error=excluded.error,"
            " last_checked=excluded.last_checked, last_changed=COALESCE(excluded.last_changed, last_changed)",
            (collection, source, kind, row["content_hash"], row["etag"], row["last_modified"], row["chunks"],
             row["status"], row["error"], t, row["last_changed"]))


def _forget(collection: str, source: str) -> None:
    with db.tx() as conn:
        conn.execute("DELETE FROM kb_sources WHERE collection = ? AND source = ?", (collection, source))


def _replace(collection: str, source: str, docs: list[Document]) -> int:
    knowledge.delete_source(collection, source)          # drop stale chunks first
    return knowledge.add_documents(collection, docs)


# --------------------------------------------------------------------------- #
# 1) Folder watch
# --------------------------------------------------------------------------- #
def sync_folder(persona_id: str, report: SyncReport | None = None) -> SyncReport:
    p = PERSONAS[persona_id]
    report = report or SyncReport(persona_id)
    folder = settings.knowledge_base_dir / persona_id
    state = {k: v for k, v in _state(p.collection).items() if v["kind"] == "file"}
    files = {f.name: f for f in sorted(folder.glob("*")) if f.is_file()
             and f.suffix.lower() in knowledge.SUPPORTED_EXTENSIONS
             and f.name.lower() not in {"sources.txt", "feeds.txt", "readme.md"}} if folder.exists() else {}
    for name, path in files.items():
        try:
            digest = _sha(path.read_bytes())
            prev = state.get(name)
            if prev and prev["content_hash"] == digest:
                report.unchanged += 1
                _save(p.collection, name, "file", content_hash=digest)
                continue
            n = _replace(p.collection, name, knowledge.load_file(path))
            report.chunks += n
            (report.updated if prev else report.added).append(name)
            _save(p.collection, name, "file", content_hash=digest, chunks=n, last_changed=db.now())
        except Exception as exc:
            report.errors.append(f"{name}: {exc}")
            _save(p.collection, name, "file", status="error", error=str(exc)[:300])
    for name in set(state) - set(files):                 # deleted from the folder
        knowledge.delete_source(p.collection, name)
        _forget(p.collection, name)
        report.removed.append(name)
    return report


# --------------------------------------------------------------------------- #
# 2) URL refresh (conditional GET)
# --------------------------------------------------------------------------- #
def sync_urls(persona_id: str, report: SyncReport | None = None) -> SyncReport:
    p = PERSONAS[persona_id]
    report = report or SyncReport(persona_id)
    state = _state(p.collection)
    urls = knowledge.read_sources_file(settings.knowledge_base_dir / persona_id)
    for url in urls:
        prev = state.get(url)
        headers = {}
        if prev and prev.get("etag"):
            headers["If-None-Match"] = prev["etag"]
        if prev and prev.get("last_modified"):
            headers["If-Modified-Since"] = prev["last_modified"]
        try:
            resp = knowledge.fetch_url(url, headers)
            if resp is None:                              # 304 Not Modified
                report.unchanged += 1
                _save(p.collection, url, "url")
                continue
            digest = _sha(resp.content)
            if prev and prev["content_hash"] == digest:
                report.unchanged += 1
                _save(p.collection, url, "url", etag=resp.headers.get("ETag"),
                      last_modified=resp.headers.get("Last-Modified"))
                continue
            n = _replace(p.collection, url, knowledge.docs_from_response(url, resp))
            report.chunks += n
            (report.updated if prev else report.added).append(url)
            _save(p.collection, url, "url", content_hash=digest, etag=resp.headers.get("ETag"),
                  last_modified=resp.headers.get("Last-Modified"), chunks=n, last_changed=db.now())
        except Exception as exc:
            report.errors.append(f"{url}: {type(exc).__name__}: {str(exc)[:150]}")
            _save(p.collection, url, "url", status="error", error=str(exc)[:300])
    return report


# --------------------------------------------------------------------------- #
# 3) Live RSS / Atom feeds
# --------------------------------------------------------------------------- #
def read_feeds_file(persona_id: str) -> list[str]:
    f = settings.knowledge_base_dir / persona_id / "feeds.txt"
    if not f.exists():
        return []
    return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def parse_feed(xml_bytes: bytes) -> list[dict]:
    """Minimal RSS 2.0 + Atom parser -> [{title, link, published, summary}]."""
    root = ET.fromstring(xml_bytes)
    strip = lambda t: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t or "")).strip()  # noqa: E731
    items = []
    for it in root.iter():
        tag = it.tag.split("}")[-1]
        if tag not in {"item", "entry"}:
            continue
        def get(*names):  # NB: an Element with no children is falsy, so never use `or` on Elements
            for name in names:
                el = next((c for c in it if c.tag.split("}")[-1] == name), None)
                if el is not None:
                    return el
            return None

        link_el = get("link")
        link = (link_el.get("href") if link_el is not None and link_el.get("href") else
                (link_el.text or "").strip() if link_el is not None else "")
        title = get("title")
        summ = get("description", "summary", "content")
        date = get("pubDate", "published", "updated")
        items.append({"title": strip(title.text if title is not None else ""), "link": link,
                      "published": (date.text or "").strip() if date is not None else "",
                      "summary": strip("".join(summ.itertext()) if summ is not None else "")[:4000]})
    return items


def sync_feeds(persona_id: str, report: SyncReport | None = None) -> SyncReport:
    p = PERSONAS[persona_id]
    report = report or SyncReport(persona_id)
    state = _state(p.collection)
    for feed in read_feeds_file(persona_id):
        try:
            resp = knowledge.fetch_url(feed)
            items = parse_feed(resp.content)[:MAX_FEED_ITEMS]
        except Exception as exc:
            report.errors.append(f"feed {feed}: {type(exc).__name__}: {str(exc)[:150]}")
            _save(p.collection, feed, "feed", status="error", error=str(exc)[:300])
            continue
        new = 0
        for it in items:
            if not it["link"] or it["link"] in state:
                continue
            text = f"{it['title']}\nPublished: {it['published']}\n\n{it['summary']}"
            doc = Document(page_content=text, metadata={"source": it["link"], "title": it["title"],
                                                        "published": it["published"], "feed": feed})
            n = knowledge.add_documents(p.collection, [doc])
            report.chunks += n
            report.added.append(it["link"])
            _save(p.collection, it["link"], "feed_item", content_hash=_sha(text), chunks=n, last_changed=db.now())
            new += 1
        _save(p.collection, feed, "feed", last_changed=db.now() if new else None)
    return report


# --------------------------------------------------------------------------- #
# Orchestration + background scheduler
# --------------------------------------------------------------------------- #
def is_busy() -> bool:
    return _lock.locked()


def sync_persona(persona_id: str, remote: bool = True, blocking: bool = True) -> SyncReport | None:
    """Sync one assistant. With blocking=False, returns None immediately if a sync is running."""
    if not _lock.acquire(blocking=blocking):
        return None
    try:
        t0 = time.perf_counter()
        report = sync_folder(persona_id)
        if remote:
            sync_urls(persona_id, report)
            sync_feeds(persona_id, report)
        if report.changed or report.errors:
            log_event("kb_sync", persona=persona_id, status="error" if report.errors else "ok",
                      latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                      detail={"added": len(report.added), "updated": len(report.updated),
                              "removed": len(report.removed), "errors": report.errors[:5]})
        return report
    finally:
        _lock.release()


def sync_all(remote: bool = True) -> list[SyncReport]:
    return [sync_persona(pid, remote) for pid in PERSONAS]


def status(persona_id: str) -> list[dict]:
    return db.query("SELECT source, kind, status, chunks, error, last_checked, last_changed FROM kb_sources "
                    "WHERE collection = ? AND kind != 'feed_item' ORDER BY kind, source",
                    (PERSONAS[persona_id].collection,))


class Scheduler:
    """Background thread: fast local folder watch + slower remote refresh."""

    STARTUP_DELAY_S = 120   # let the app start (and index starter docs) before the first remote refresh

    def __init__(self, watch_s: int, remote_min: int):
        self.watch_s, self.remote_s = max(5, watch_s), max(60, remote_min * 60)
        self.last_remote = time.time() - self.remote_s + self.STARTUP_DELAY_S
        self.last_run = 0.0
        self.last_reports: list[SyncReport] = []
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="kb-sync", daemon=True)

    def start(self) -> "Scheduler":
        self.thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            remote = time.time() - self.last_remote >= self.remote_s
            try:
                self.last_reports = sync_all(remote=remote)
                if remote:
                    self.last_remote = time.time()
                self.last_run = time.time()
            except Exception as exc:  # keep the scheduler alive
                log.warning("kb sync loop error: %s", exc)
            self._stop.wait(self.watch_s)


def start_scheduler() -> Scheduler | None:
    if not settings.kb_auto_sync:
        return None
    return Scheduler(settings.kb_watch_interval_s, settings.kb_sync_interval_min).start()
