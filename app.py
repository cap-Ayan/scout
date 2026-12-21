"""Scout: a research agent. Gemini (through LangChain) plans the steps, a person approves them, the steps run
as tool calls on Scout's MCP server, then Gemini writes a report that cites every source it used."""
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent

for line in (ROOT / ".env").read_text().splitlines() if (ROOT / ".env").exists() else []:
    key, sep, value = line.partition("=")
    if sep and not key.startswith("#"):
        os.environ.setdefault(key.strip(), value.strip())

API_KEY = os.environ.get("GEMINI_API_KEY") or sys.exit(
    "Set GEMINI_API_KEY in scout/.env (free key: https://aistudio.google.com/apikey)"
)
# Retries ride out free-tier rate limits (429) and server errors (5xx).
llm = ChatGoogleGenerativeAI(model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash"), api_key=API_KEY, max_retries=5)

# Add more MCP servers here; their tools become available to the planner.
mcp_client = MultiServerMCPClient({
    "scout": {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(ROOT / "mcp_server.py")],
        "env": {**os.environ, "PYTHONUTF8": "1"},  # Windows pipes default to cp1252 and mangle non-ASCII titles
    },
})


@asynccontextmanager
async def mcp_tools():
    """One MCP session per request; yields the server's tools as LangChain tools, by name."""
    async with mcp_client.session("scout") as session:
        yield {tool.name: tool for tool in await load_mcp_tools(session)}


class Step(BaseModel):
    tool: str = Field(min_length=1, max_length=64, description="Name of the tool to call")
    query: str = Field(min_length=1, max_length=200, description="Short search query")
    why: str = Field(default="", max_length=300, description="One sentence on why this step helps")


class Plan(BaseModel):
    steps: list[Step]


class PlanRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)


class RunRequest(PlanRequest):
    steps: list[Step] = Field(min_length=1, max_length=8)


def plan_prompt(topic: str, tools: dict) -> str:
    listed = "\n".join(f"- {name}: {tool.description}" for name, tool in tools.items())
    return (
        f"Plan research on this topic: {topic}\n\n"
        f"Write 3 to 6 steps. Each step calls one of these tools with a search query:\n{listed}\n\n"
        "Keep each query short, like text typed into a search box, and say in one sentence why the step helps."
    )


def report_prompt(topic: str, sources: list[dict]) -> str:
    numbered = "\n\n".join(f"[{i}] {s['title']}\n{s['text']}" for i, s in enumerate(sources, 1))
    return (
        f"Write a research report in Markdown on: {topic}\n\n"
        "Use only the sources below and cite them inline as [1], [2]. If the sources don't cover part of the "
        "topic, say so instead of guessing. Start with a short summary paragraph, then sections with ## headings. "
        "Don't add a list of sources at the end; the app shows it.\n\nSources:\n\n" + numbered
    )


def parse_results(content) -> list[dict]:
    """MCP returns one text block of JSON per result item."""
    blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
    return [json.loads(b["text"]) for b in blocks if b.get("type") == "text" and b.get("text", "").strip()]


def add_sources(sources: list[dict], found: list[dict]) -> list[dict]:
    """Appends results not seen before and returns the new ones with their citation numbers."""
    seen = {s["url"] or s["title"] for s in sources}
    new = []
    for s in found:
        if (s["url"] or s["title"]) not in seen:
            seen.add(s["url"] or s["title"])
            sources.append(s)
            new.append({"n": len(sources), "title": s["title"], "url": s["url"]})
    return new


app = FastAPI(title="Scout")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.post("/api/plan")
async def plan(req: PlanRequest) -> list[Step]:
    async with mcp_tools() as tools:
        try:
            result = await llm.with_structured_output(Plan).ainvoke(plan_prompt(req.topic, tools))
        except Exception as error:
            raise HTTPException(status_code=502, detail=f"Gemini: {error}")
        steps = [s for s in (result.steps if result else []) if s.tool in tools][:8]
    if not steps:
        raise HTTPException(status_code=502, detail="Gemini returned no usable plan. Try rewording the topic.")
    return steps


@app.post("/api/run")
async def run(req: RunRequest):
    """Calls only the steps the person approved, then streams the report as NDJSON events."""

    async def events():
        def event(**data) -> str:
            return json.dumps(data) + "\n"

        sources: list[dict] = []
        try:
            async with mcp_tools() as tools:
                for i, step in enumerate(req.steps):
                    if step.tool not in tools:
                        yield event(type="step", index=i, status="failed", message=f"Unknown tool {step.tool}")
                        continue
                    yield event(type="step", index=i, status="running")
                    try:
                        found = add_sources(sources, parse_results(await tools[step.tool].ainvoke({"query": step.query})))
                        yield event(type="step", index=i, status="done", found=found)
                    except Exception as error:  # one failed search shouldn't sink the report
                        yield event(type="step", index=i, status="failed", message=str(error)[:300])
            if not sources:
                yield event(type="error", message="No step found anything. Edit the queries and try again.")
                return
            async for chunk in llm.astream(report_prompt(req.topic, sources)):
                if chunk.text:
                    yield event(type="token", text=chunk.text)
            yield event(type="done")
        except Exception as error:
            yield event(type="error", message=f"Gemini: {str(error)[:300]}")

    return StreamingResponse(events(), media_type="application/x-ndjson")
