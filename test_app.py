"""Offline checks (no Gemini calls): pip install httpx && python test_app.py"""
import json
import os

os.environ.setdefault("GEMINI_API_KEY", "test")

from fastapi.testclient import TestClient  # noqa: E402

import app  # noqa: E402
import mcp_server  # noqa: E402


def test_search_docs_ranks_matching_paragraph_first():
    hits = mcp_server.search_docs("HNSW index")
    assert hits and "HNSW" in hits[0]["text"]
    assert hits[0]["url"] is None and hits[0]["title"].startswith("vector-search-notes.md ¶")


def test_add_sources_dedupes_and_numbers():
    sources = []
    first = app.add_sources(sources, [{"title": "A", "url": "u1", "text": ""}, {"title": "B", "url": None, "text": ""}])
    again = app.add_sources(sources, [{"title": "A2", "url": "u1", "text": ""}, {"title": "C", "url": "u3", "text": ""}])
    assert [s["n"] for s in first] == [1, 2]
    assert again == [{"n": 3, "title": "C", "url": "u3"}]
    assert "[3] C" in app.report_prompt("t", sources)


def test_run_calls_tools_over_mcp_and_never_runs_unknown_tools():
    client = TestClient(app.app)
    assert client.post("/api/run", json={"topic": "abc", "steps": []}).status_code == 422
    res = client.post("/api/run", json={"topic": "abc", "steps": [
        {"tool": "shell", "query": "rm -rf /"},
        {"tool": "search_docs", "query": "zzqx nothing matches"},
    ]})
    events = [json.loads(line) for line in res.text.splitlines()]
    assert events[0] == {"type": "step", "index": 0, "status": "failed", "message": "Unknown tool shell"}
    assert {"type": "step", "index": 1, "status": "done", "found": []} in events
    assert events[-1]["type"] == "error"  # nothing found, so Gemini is never called


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
