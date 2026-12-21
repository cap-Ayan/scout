"""Scout's MCP server: the research tools the agent may call. Runs over stdio; app.py starts it."""
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DOCS = Path(__file__).parent / "docs"
mcp = FastMCP("scout-tools")


def doc_files() -> list[Path]:
    return sorted(f for f in DOCS.rglob("*") if f.suffix.lower() in {".md", ".txt"})


@mcp.tool()
def web_search(query: str, limit: int = 3) -> list[dict]:
    """Search the web (Wikipedia) and return pages with title, url and an introduction.
    Use 2 to 4 words naming a topic, like an encyclopedia title (e.g. "HNSW vector index"): every word must match, so long queries find nothing."""
    # shortcut: Wikipedia only (free, keyless, real URLs); swap in a search API for the open web.
    params = urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": limit,
        "prop": "extracts|info", "exintro": 1, "explaintext": 1, "inprop": "url", "format": "json",
    })
    request = urllib.request.Request(
        f"https://en.wikipedia.org/w/api.php?{params}", headers={"User-Agent": "scout-research-agent/0.1"}
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        pages = json.load(response).get("query", {}).get("pages", {}).values()
    return [
        {"title": p["title"], "url": p["fullurl"], "text": p.get("extract", "")[:2500]}
        for p in sorted(pages, key=lambda p: p.get("index", 0))
        if p.get("extract")
    ]


@mcp.tool()
def search_docs(query: str, limit: int = 3) -> list[dict]:
    """Search the team's internal notes (docs folder) and return the best-matching paragraphs."""
    # shortcut: word-overlap scoring; use embeddings (like DocuMind) once docs/ gets large.
    words = set(re.findall(r"\w{3,}", query.lower()))
    hits = []
    for f in doc_files():
        paragraphs = re.split(r"\n\s*\n", f.read_text(encoding="utf-8", errors="ignore"))
        for i, paragraph in enumerate(paragraphs, 1):
            score = sum(w in paragraph.lower() for w in words)
            if score:
                hits.append((score, f"{f.relative_to(DOCS).as_posix()} ¶{i}", paragraph.strip()[:2500]))
    hits.sort(key=lambda h: -h[0])
    return [{"title": title, "url": None, "text": text} for _, title, text in hits[:limit]]


if __name__ == "__main__":
    mcp.run()
