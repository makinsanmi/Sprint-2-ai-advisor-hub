# Knowledge base

One folder per assistant. Anything you drop here (PDF, DOCX, TXT, MD, CSV, HTML) is chunked,
embedded and stored in that assistant's vector-database collection.

- `*.md` files here are short **starter notes** so the app works on first run.
- `sources.txt` lists authoritative URLs (web pages or PDFs). Click **🔄 Re-index folder + sources.txt**
  in the sidebar, or run `python scripts/ingest.py --persona career --urls`, to download and index them.
- For best results, add the full original documents (e.g. the complete WEF *Future of Jobs Report* PDF).
