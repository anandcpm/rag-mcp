# FAQ RAG + MCP Tool

Answers questions from a small set of FAQ files, cites its sources, and exposes this as one MCP tool, `ask_faq`.

## Contents
- `rag_core.py` — RAG core
- `mcp_server.py` — MCP server exposing `ask_faq`
- `faqs/` — tiny sample corpus
- `requirements.txt`

## Quick Start
You need Python 3.10 or newer, an OpenAI API key and an internet connection. Check with `python3 --version`: the Python built into macOS can be older, and the install then fails with "No matching distribution found for mcp". If so, install a current version from [python.org](https://www.python.org/downloads/) and open a new terminal.

```bash
git clone https://github.com/anandcpm/rag-mcp.git
cd rag-mcp

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY=sk-...   # your own key

# Optional model overrides (these are the defaults)
# export EMBED_MODEL=text-embedding-3-small
# export LLM_MODEL=gpt-6-luna

# Run a quick CLI smoke test
python rag_core.py
```

At the prompt, enter `How do I reset my password?`. The wording may vary slightly, but you should see:

```json
{
  "answer": "Use the reset link on the login page. [faq_auth.md]",
  "sources": [
    "faq_auth.md",
    "faq_sso.md"
  ]
}
```

On Windows, use `py -m venv .venv`, `.venv\Scripts\activate` and, in PowerShell, `$env:OPENAI_API_KEY="sk-..."`. If your key has no access to a default model, set `LLM_MODEL` or `EMBED_MODEL` to one it can use.

### Connect an MCP client
The client starts the server itself, so there is nothing to keep running. For Cursor:

1. Open the `rag-mcp` folder in Cursor and create `.cursor/mcp.json` inside it. Replace `/path/to/rag-mcp` with the output of `pwd`, and add your key; the client does not see the `export` above.

   ```json
   {
     "mcpServers": {
       "faq-rag": {
         "command": "/path/to/rag-mcp/.venv/bin/python",
         "args": ["/path/to/rag-mcp/mcp_server.py"],
         "env": { "OPENAI_API_KEY": "sk-..." }
       }
     }
   }
   ```

2. Turn on `faq-rag` in Cursor's MCP settings. It should list one tool, `ask_faq`.
3. In a new chat, ask: "Use the ask_faq tool: how do I reset my password?"

Git ignores `.cursor/`, so your key is not committed. Other MCP clients use the same `command`, `args` and `env`. On Windows, the command is `.venv\\Scripts\\python.exe` inside the folder, with backslashes doubled in the JSON.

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
