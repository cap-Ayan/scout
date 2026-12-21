# Scout

An AI agent that researches a topic across the web and your internal docs. It plans its steps, calls tools through an MCP server, and writes a cited report, with **your approval before any tool runs**.

**Stack:** Python · FastAPI · LangChain · Google Gemini (free tier) · MCP

## How it works

```
topic ─► FastAPI opens an MCP session to mcp_server.py and lists its tools
      ─► Gemini (LangChain, structured output) plans 3–6 steps, each a tool call + query
      ─► you review: edit queries, switch tools, add or remove steps, approve
      ─► only the approved steps run, as MCP tool calls:
             web_search  → Wikipedia search
             search_docs → keyword search over docs/*.md|*.txt
      ─► sources are deduplicated and numbered [1] [2] …
      ─► Gemini writes a grounded report from those sources only, streamed to the page
```

- **Human in the loop:** the model only proposes a plan. The server runs only steps the person approved, and only tools the MCP server actually exposes; anything else is skipped.
- **MCP:** tools live in a separate MCP server ([mcp_server.py](mcp_server.py)), loaded into LangChain with `langchain-mcp-adapters`. Add servers in `MultiServerMCPClient` in [app.py](app.py) and their tools appear in the planner's prompt.
- **Grounded:** the report prompt contains only the retrieved sources and tells the model to say so when they don't cover something.
- **Streaming:** progress per step and report tokens stream to the browser as NDJSON.

## Run it

Requirements: Python 3.10+, a Gemini API key (free at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)).

```bash
cd scout
pip install -r requirements.txt
cp .env.example .env          # put your key in GEMINI_API_KEY
python -m uvicorn app:app --reload
```

Open http://localhost:8000. Drop your own notes into `docs/` to make them searchable.

Tests (offline, no Gemini calls): `pip install httpx && python test_app.py`

## Why Wikipedia instead of Google Search?

Gemini's built-in Google Search tool has no free-tier quota on `gemini-3.5-flash`, and free scraping-based search libraries return redirect links that can't be cited. Wikipedia's API is free, keyless and gives real URLs. To search the open web, change `web_search` in `mcp_server.py` to call a search API.
