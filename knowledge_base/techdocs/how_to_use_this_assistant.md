# Technical documentation knowledge base

This collection is meant to hold official documentation for the frameworks and libraries you work with.

## Ways to add documentation
1. Add documentation URLs to `knowledge_base/techdocs/sources.txt` and click "Re-index folder + sources.txt".
2. Paste a docs URL into the sidebar "add a web page / PDF URL" box.
3. Ask the assistant: "Learn <url>" — it calls the add_docs_to_knowledge_base tool.
4. Drop exported docs (PDF, Markdown, HTML) into `knowledge_base/techdocs/`.

## Good practice for technical answers
- Always check the installed and latest version of a library; APIs change between major versions.
- Prefer official documentation and release notes over blog posts.
- Pin versions in requirements.txt / package.json for reproducible builds.
- Read the migration guide before upgrading across a major version.
