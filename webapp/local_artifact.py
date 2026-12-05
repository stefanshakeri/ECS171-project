"""Run the browser version of the demo (webapp/artifact/) on localhost.

    .venv/bin/uvicorn webapp.local_artifact:app --port 8001     # then open http://localhost:8001

The page is the same one published on claude.ai: networks train in the browser, and every
file in webapp/artifact/ is served unchanged. On claude.ai the page reaches Claude through
the viewer's account; here a small script (local_claude.js, added to the page when it is
served) gives the page the same `claude.use("sample")` function, backed by POST
/api/sample, which calls the Claude API with ANTHROPIC_API_KEY from .env. Without a key
the page behaves as it does for a signed-out viewer: random search and replays still run.

Only listen on localhost: /api/sample spends your API credits for whoever can reach it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARTIFACT = HERE / "artifact"
load_dotenv(ROOT / ".env")

ALLOWED_MODELS = {"claude-opus-5-5"}
DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
SHELL = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
         '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
         '<script src="local_claude.js"></script></head><body>{page}</body></html>')

app = FastAPI(title="LLM HPO demo (local)")
_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic | None:
    global _client
    if _client is None and os.environ.get("ANTHROPIC_API_KEY"):
        _client = anthropic.Anthropic(max_retries=2)
    return _client


@app.get("/", response_class=HTMLResponse)
def index():
    return SHELL.format(page=(ARTIFACT / "index.html").read_text(encoding="utf-8"))


@app.get("/local_claude.js")
def shim():
    return HTMLResponse((HERE / "local_claude.js").read_text(encoding="utf-8"),
                        media_type="text/javascript; charset=utf-8")


@app.get("/api/local-config")
def config():
    return {"llm_available": client() is not None, "model": DEFAULT_MODEL}


def _error_code(e: Exception) -> str:
    if isinstance(e, anthropic.RateLimitError):
        return "rate_limited"
    if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return "not_granted"
    return "unavailable"


@app.post("/api/sample")
async def sample(request: Request):
    """Stream Claude's answer as JSON lines: {"text": whole answer so far} ... then
    {"done": true, "text", "model", "truncated"} or {"error": code, "message", "text"}."""
    c = client()
    if c is None:
        return JSONResponse({"error": "sampling_disabled", "message": "No ANTHROPIC_API_KEY set"}, 503)
    body = await request.json()
    prompt = body.get("input")
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    elif isinstance(prompt, list) and prompt:
        messages = [{"role": m["role"], "content": str(m["content"])} for m in prompt]
    else:
        return JSONResponse({"error": "bad_request", "message": "input is required"}, 400)
    model = body.get("model") if body.get("model") in ALLOWED_MODELS else DEFAULT_MODEL
    effort = body.get("effort") if body.get("effort") in ("low", "medium", "high") else "medium"

    def stream():
        text = ""
        try:
            with c.beta.messages.stream(
                model=model, max_tokens=MAX_TOKENS, messages=messages,
                thinking={"type": "adaptive"}, output_config={"effort": effort},
            ) as s:
                for ev in s:
                    if ev.type == "content_block_delta" and getattr(ev.delta, "type", "") == "text_delta":
                        text += ev.delta.text
                        yield json.dumps({"text": text}) + "\n"
                final = s.get_final_message()
            if final.stop_reason == "refusal":
                yield json.dumps({"error": "refused", "message": "Claude declined", "text": text}) + "\n"
            elif not text.strip():
                yield json.dumps({"error": "empty_completion", "message": "Empty reply", "text": text}) + "\n"
            else:
                yield json.dumps({"done": True, "text": text, "model": final.model,
                                  "truncated": final.stop_reason == "max_tokens"}) + "\n"
        except Exception as e:  # reported to the page, which stops the LLM lane
            yield json.dumps({"error": _error_code(e), "message": f"{type(e).__name__}: {e}",
                              "text": text}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


app.mount("/", StaticFiles(directory=ARTIFACT), name="artifact")
