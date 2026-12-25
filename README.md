# FAQ RAG + MCP Tool

Answers questions from a small set of FAQ files, cites its sources, and exposes this as one MCP tool, `ask_faq`.

## Contents
- `rag_core.py` — RAG core
- `mcp_server.py` — MCP server exposing `ask_faq`
- `faqs/` — tiny sample corpus
- `requirements.txt`

## Quick Start
Needs Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY=sk-...

# Optional model overrides (these are the defaults)
# export EMBED_MODEL=text-embedding-3-small
# export LLM_MODEL=gpt-6-luna

# Run a quick CLI smoke test
python rag_core.py

# Configure your MCP client to spawn the server
# command: /absolute/path/to/.venv/bin/python
# args: [/absolute/path/to/mcp_server.py]
# env: { OPENAI_API_KEY: "sk-..." }
```

For Cursor, that configuration goes in `.cursor/mcp.json`. Enable `faq-rag` in the MCP settings afterwards, then ask: "Use the ask_faq tool: how do I reset my password?"

```json
{
  "mcpServers": {
    "faq-rag": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["/absolute/path/to/mcp_server.py"],
      "env": { "OPENAI_API_KEY": "sk-..." }
    }
  }
}
```

## The tool
- **Input:** `question` (string, required) and `top_k` (1–10, default 4)
- **Output:** exactly two keys

```json
{"answer": "Use the reset link on the login page. [faq_auth.md]", "sources": ["faq_auth.md", "faq_sso.md"]}
```

## Design decisions
| Decision | Why | Trade-off |
|---|---|---|
| Chunk by question, then by sentence, up to 200 characters | Fixed slices cut words in half and mix unrelated answers | Assumes FAQ-shaped markdown |
| Repeat the question on every chunk | Every part of a long answer still names its topic | Full chunks can slightly exceed 200 characters |
| Cosine similarity over an in-memory matrix | Exact and instant for 6 chunks; no database to run | FAQs are re-embedded at each launch |
| Always return two `sources` when available | Required by the brief; files the answer cites come first | The second file may be only loosely related |
| Answer only from the FAQs, or say "I don't know" | Avoids made-up answers | No help beyond the FAQs |
| Newer default models than the starter | `gpt-3.5-turbo` has been [retired](https://developers.openai.com/api/docs/deprecations) | |

**Extras:** model calls time out after 20 seconds and retry twice (`OPENAI_TIMEOUT`, `OPENAI_MAX_RETRIES`). One log line per question goes to stderr, without the question text.

**Tests** (offline, no key needed): `pip install -r requirements-dev.txt && pytest`
