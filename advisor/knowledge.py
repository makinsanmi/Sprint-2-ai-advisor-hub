"""Knowledge Base -> Vector Database (the RAG half of the architecture).

Each persona gets its own Chroma collection, so the Career bot never retrieves
legal documents and vice versa. Documents are:

    load (PDF / DOCX / TXT / MD / CSV / HTML / URL)
      -> split into overlapping chunks
      -> embedded locally with FastEmbed (no API key, runs on CPU)
      -> upserted into Chroma (persisted on disk in ./vectorstore)
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings
from .security import validate_url

ProgressFn = Callable[[float, str], None]  # (fraction 0..1, message) -> None

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".html", ".htm"}


# --------------------------------------------------------------------------- #
# Embeddings + vector store
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Local, free embedding model (downloads ~70MB once, then cached)."""
    from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

    return FastEmbedEmbeddings(model_name=settings.embedding_model)


@lru_cache(maxsize=16)
def get_vectorstore(collection: str):
    from langchain_chroma import Chroma

    settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.vectorstore_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_file(path: Path, display_name: str | None = None) -> list[Document]:
    """Load one file into LangChain Documents (one per page for PDFs)."""
    path = Path(path)
    ext = path.suffix.lower()
    name = display_name or path.name
    if ext == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        docs = PyPDFLoader(str(path)).load()
    elif ext == ".docx":
        from langchain_community.document_loaders import Docx2txtLoader

        docs = Docx2txtLoader(str(path)).load()
    elif ext == ".csv":
        from langchain_community.document_loaders import CSVLoader

        docs = CSVLoader(str(path), encoding="utf-8").load()
    elif ext in {".html", ".htm"}:
        docs = [Document(page_content=html_to_text(path.read_text(encoding="utf-8", errors="ignore")))]
    elif ext in {".txt", ".md", ".markdown"}:
        docs = [Document(page_content=path.read_text(encoding="utf-8", errors="ignore"))]
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    for d in docs:
        d.metadata["source"] = name
        if "page" in d.metadata:  # PyPDF pages are 0-based
            d.metadata["page"] = int(d.metadata["page"]) + 1
    return [d for d in docs if d.page_content.strip()]


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = main.get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text)


def fetch_url(url: str, extra_headers: dict | None = None):
    """SSRF-checked, size-capped GET. Returns the response, or None on 304 Not Modified."""
    url = validate_url(url)  # blocks non-http(s), localhost and private networks (SSRF)
    headers = {"User-Agent": settings.user_agent, **(extra_headers or {})}
    resp = requests.get(url, timeout=60, headers=headers, allow_redirects=True, stream=True)
    if resp.status_code == 304:
        return None
    resp.raise_for_status()
    validate_url(resp.url)  # re-check after redirects
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if int(resp.headers.get("content-length") or 0) > max_bytes:
        raise ValueError(f"Remote file is larger than {settings.max_upload_mb} MB")
    body = resp.raw.read(max_bytes + 1, decode_content=True)
    if len(body) > max_bytes:
        raise ValueError(f"Remote file is larger than {settings.max_upload_mb} MB")
    resp._content, resp._content_consumed = body, True
    return resp


def docs_from_response(url: str, resp) -> list[Document]:
    ctype = resp.headers.get("content-type", "").lower()
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(resp.content)
        try:
            return load_file(Path(tmp.name), display_name=url)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    title = BeautifulSoup(resp.text, "html.parser").title
    doc = Document(page_content=html_to_text(resp.text),
                   metadata={"source": url, "title": title.get_text(strip=True) if title else url})
    return [doc] if doc.page_content.strip() else []


def load_url(url: str) -> list[Document]:
    """Download a web page or PDF from a URL."""
    return docs_from_response(url, fetch_url(url))


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
@dataclass
class IngestReport:
    files: int = 0
    chunks: int = 0
    flagged: int = 0          # chunks containing prompt-injection text (sanitised or quarantined)
    errors: list[str] = field(default_factory=list)


LAST_FLAGGED = {"count": 0}   # flagged count from the most recent add_documents call


def _chunk_id(doc: Document) -> str:
    key = f"{doc.metadata.get('source')}|{doc.metadata.get('page', '')}|{doc.page_content}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def add_documents(collection: str, docs: Iterable[Document]) -> int:
    """Split + embed + upsert. Deterministic IDs make re-ingesting idempotent."""
    from .injection import scan_chunks

    chunks = _splitter().split_documents(list(docs))
    chunks, LAST_FLAGGED["count"] = scan_chunks(chunks)   # indirect prompt-injection defence
    if not chunks:
        return 0
    ids, unique = [], []
    for c in chunks:
        cid = _chunk_id(c)
        if cid not in ids:
            ids.append(cid)
            unique.append(c)
    get_vectorstore(collection).add_documents(unique, ids=ids)
    bump_version(collection)
    return len(unique)


def ingest_paths(collection: str, paths: Iterable[Path], progress: ProgressFn | None = None) -> IngestReport:
    report = IngestReport()
    paths = list(paths)
    for i, p in enumerate(paths):
        if progress:
            progress(i / max(len(paths), 1), f"Embedding {Path(p).name} ({i + 1}/{len(paths)})")
        try:
            report.chunks += add_documents(collection, load_file(p))
            report.flagged += LAST_FLAGGED["count"]
            report.files += 1
        except Exception as exc:  # keep going on bad files
            report.errors.append(f"{Path(p).name}: {exc}")
    return report


def ingest_directory(collection: str, directory: Path, progress: ProgressFn | None = None) -> IngestReport:
    files = sorted(
        p for p in Path(directory).rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and p.name.lower() not in {"sources.txt", "feeds.txt", "readme.md"}
    )
    return ingest_paths(collection, files, progress)


def ingest_urls(collection: str, urls: Iterable[str], progress: ProgressFn | None = None) -> IngestReport:
    report = IngestReport()
    urls = [u.strip() for u in urls if u.strip() and not u.strip().startswith("#")]
    for i, url in enumerate(urls):
        if progress:
            progress(i / max(len(urls), 1), f"Downloading + embedding {url[:60]} ({i + 1}/{len(urls)})")
        try:
            report.chunks += add_documents(collection, load_url(url))
            report.flagged += LAST_FLAGGED["count"]
            report.files += 1
        except Exception as exc:
            report.errors.append(f"{url}: {exc}")
    return report


def read_sources_file(directory: Path) -> list[str]:
    f = Path(directory) / "sources.txt"
    if not f.exists():
        return []
    return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


# --------------------------------------------------------------------------- #
# Retrieval: similarity · MMR · keyword (BM25) · hybrid (RRF fusion)
# --------------------------------------------------------------------------- #
RETRIEVAL_MODES = {
    "similarity": "Dense vector search (cosine similarity of embeddings)",
    "mmr": "Maximal Marginal Relevance: relevant AND diverse passages",
    "keyword": "BM25 keyword search (exact terms, names, codes)",
    "hybrid": "Vector + BM25 fused with Reciprocal Rank Fusion",
}
_VERSION: dict[str, int] = {}
_BM25_CACHE: dict[str, tuple[int, object, list[str], list[str], list[dict]]] = {}
_STOP = set("""a an and are as at be by for from has have how i in is it its of on or that the this to was what
when where which who why will with you your do does can should""".split())
RRF_K = 60


def bump_version(collection: str) -> None:
    _VERSION[collection] = _VERSION.get(collection, 0) + 1


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9.+#%-]*[a-z0-9%]|[a-z0-9]", text.lower()) if t not in _STOP]


def _bm25(collection: str):
    """BM25 index over every chunk of a collection (rebuilt only after the collection changes)."""
    from rank_bm25 import BM25Okapi

    version = _VERSION.get(collection, 0)
    cached = _BM25_CACHE.get(collection)
    if cached and cached[0] == version:
        return cached[1:]
    data = get_vectorstore(collection).get(include=["documents", "metadatas"])
    ids, docs, metas = data.get("ids") or [], data.get("documents") or [], data.get("metadatas") or []
    index = BM25Okapi([tokenize(d) or ["_"] for d in docs]) if docs else None
    _BM25_CACHE[collection] = (version, index, ids, docs, [m or {} for m in metas])
    return index, ids, docs, [m or {} for m in metas]


def _cos(a, b) -> float:
    import numpy as np

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d else 0.0


@dataclass
class SearchResult:
    hits: list[tuple[Document, float]]
    trace: dict


def search_with_trace(collection: str, query: str, k: int | None = None, mode: str | None = None,
                      min_relevance: float | None = None, alpha: float | None = None) -> SearchResult:
    """Run retrieval and record every intermediate step (for the RAG visualisation)."""
    import time

    import numpy as np

    k = k or settings.retrieval_k
    mode = (mode or settings.retrieval_mode).lower()
    if mode not in RETRIEVAL_MODES:
        mode = "similarity"
    threshold = settings.min_relevance if min_relevance is None else min_relevance
    alpha = settings.hybrid_alpha if alpha is None else alpha
    pool = k * 4
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    vs = get_vectorstore(collection)
    coll = vs._collection
    cands: dict[str, dict] = {}

    # 1) embed the query
    q_emb = get_embeddings().embed_query(query)
    timings["embed"] = (time.perf_counter() - t0) * 1000

    # 2) dense vector search
    t1 = time.perf_counter()
    n_total = coll.count()
    if mode != "keyword" and n_total:
        res = coll.query(query_embeddings=[q_emb], n_results=min(pool, n_total),
                         include=["documents", "metadatas", "distances", "embeddings"])
        for rank, (cid, doc, meta, dist, emb) in enumerate(zip(res["ids"][0], res["documents"][0],
                                                                 res["metadatas"][0], res["distances"][0],
                                                                 res["embeddings"][0]), 1):
            cands[cid] = {"id": cid, "text": doc, "meta": meta or {}, "emb": emb,
                          "vector_rank": rank, "vector_score": max(0.0, min(1.0, 1 - float(dist)))}
    timings["vector"] = (time.perf_counter() - t1) * 1000

    # 3) keyword search (BM25)
    t2 = time.perf_counter()
    if mode in {"keyword", "hybrid"} and n_total:
        index, ids, docs, metas = _bm25(collection)
        q_tokens = tokenize(query)
        if index is not None and q_tokens:
            scores = index.get_scores(q_tokens)
            top = [i for i in np.argsort(scores)[::-1][:pool] if scores[i] > 0]
            max_s = float(scores[top[0]]) if top else 1.0
            missing = [ids[i] for i in top if ids[i] not in cands]
            embs = {}
            if missing:
                got = coll.get(ids=missing, include=["embeddings"])
                embs = dict(zip(got["ids"], got["embeddings"]))
            for rank, i in enumerate(top, 1):
                c = cands.setdefault(ids[i], {"id": ids[i], "text": docs[i], "meta": metas[i],
                                              "emb": embs.get(ids[i])})
                c["bm25_rank"], c["bm25_score"] = rank, round(float(scores[i]) / max_s, 4)
                if c.get("vector_score") is None and c.get("emb") is not None:
                    c["vector_score"] = max(0.0, min(1.0, _cos(q_emb, c["emb"])))
    timings["keyword"] = (time.perf_counter() - t2) * 1000

    # 4) fusion / ranking
    t3 = time.perf_counter()
    for c in cands.values():
        v = alpha / (RRF_K + c["vector_rank"]) if c.get("vector_rank") else 0.0
        b = (1 - alpha) / (RRF_K + c["bm25_rank"]) if c.get("bm25_rank") else 0.0
        c["fused"] = v + b
        c.setdefault("vector_score", 0.0)
    if mode == "similarity":
        ordered = sorted(cands.values(), key=lambda c: c.get("vector_rank", 10**6))
    elif mode == "keyword":
        ordered = sorted(cands.values(), key=lambda c: c.get("bm25_rank", 10**6))
    elif mode == "hybrid":
        ordered = sorted(cands.values(), key=lambda c: -c["fused"])
    else:  # mmr: greedy relevance-minus-redundancy selection over the vector pool
        pool_c = sorted(cands.values(), key=lambda c: c.get("vector_rank", 10**6))
        chosen: list[dict] = []
        lam = 0.6
        while pool_c and len(chosen) < k:
            def mmr_score(c):
                red = max((_cos(c["emb"], s["emb"]) for s in chosen), default=0.0)
                return lam * c["vector_score"] - (1 - lam) * red
            best = max(pool_c, key=mmr_score)
            best["mmr_score"] = round(mmr_score(best), 4)
            chosen.append(best)
            pool_c.remove(best)
        ordered = chosen + pool_c
    for rank, c in enumerate(ordered, 1):
        c["final_rank"] = rank
    # 5) threshold + top-k selection
    selected: list[dict] = []
    for c in ordered:
        keyword_strong = mode in {"hybrid", "keyword"} and c.get("bm25_rank", 99) <= 3
        if len(selected) >= k:
            c["decision"] = "beyond top-k"
        elif c["vector_score"] < threshold and not keyword_strong and mode != "keyword":
            c["decision"] = f"below relevance {threshold:.2f}"
        else:
            c["decision"] = "selected"
            selected.append(c)
    timings["fusion"] = (time.perf_counter() - t3) * 1000
    timings["total"] = (time.perf_counter() - t0) * 1000

    hits = [(Document(page_content=c["text"], metadata=dict(c["meta"]), id=c["id"]), round(c["vector_score"], 4))
            for c in selected]
    trace = {
        "query": query, "collection": collection, "mode": mode, "k": k, "threshold": threshold, "alpha": alpha,
        "pool": pool, "n_chunks": n_total, "query_tokens": tokenize(query)[:30],
        "timings_ms": {key: round(v, 1) for key, v in timings.items()},
        "candidates": [{
            "id": c["id"], "source": c["meta"].get("source", "unknown"), "page": c["meta"].get("page"),
            "snippet": c["text"][:220], "vector_rank": c.get("vector_rank"),
            "vector_score": round(c.get("vector_score", 0.0), 4), "bm25_rank": c.get("bm25_rank"),
            "bm25_score": c.get("bm25_score"), "fused": round(c.get("fused", 0.0), 5),
            "final_rank": c.get("final_rank"), "decision": c.get("decision"),
            "injection_risk": c["meta"].get("injection_risk"),
        } for c in ordered[: max(pool, k)]],
    }
    return SearchResult(hits=hits, trace=trace)


def search(collection: str, query: str, k: int | None = None, mode: str | None = None,
           min_relevance: float | None = None) -> list[tuple[Document, float]]:
    """(document, relevance 0..1) pairs, best first. See search_with_trace for the modes."""
    return search_with_trace(collection, query, k, mode, min_relevance).hits


def collection_stats(collection: str) -> dict:
    """Chunk count and list of distinct sources in a collection."""
    data = get_vectorstore(collection).get(include=["metadatas"])
    sources: dict[str, int] = {}
    for md in data.get("metadatas") or []:
        src = (md or {}).get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1
    return {"chunks": len(data.get("ids") or []), "sources": sources}


def delete_source(collection: str, source: str) -> None:
    get_vectorstore(collection).delete(where={"source": source})
    bump_version(collection)


def reset_collection(collection: str) -> None:
    vs = get_vectorstore(collection)
    vs.reset_collection()
    bump_version(collection)
