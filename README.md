# FAQ RAG + MCP Tool

Answers questions from a small set of markdown FAQs, cites the source files, and exposes this as one MCP tool, `ask_faq`.

| File | Role |
|---|---|
| `rag_core.py` | RAG core: chunk, embed, retrieve, generate, cite |
| `mcp_server.py` | MCP wrapper: the `ask_faq` tool over stdio, validation, error messages |
| `faqs/` | Sample corpus |
| `tests/` | Offline tests; they never call OpenAI |
| `plan.md` | Requirements and how the build was phased |
| `docs/index.html` | [Interactive walkthrough](https://anandcpm.github.io/rag-mcp/) of the architecture and data flow. Open the HTML file locally to preview it. |

## Quick start

Requires Python 3.10 or newer. Python 3.13 is recommended. Check your installed version with `python3 --version`. If you're using an older version, install a supported Python release before creating the virtual environment.

You'll also need an OpenAI API key with access to the configured models. Run steps 1–4 in the same Terminal window.

### 1. Clone the repository

```bash
git clone https://github.com/anandcpm/rag-mcp.git
cd rag-mcp
```

### 2. Create the virtual environment and install dependencies

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python --version  # Expect Python 3.13.x
python -m pip install -r requirements.txt
```

### 3. Enter your API key

In macOS Terminal (zsh), run this block and paste your key at the prompt. Press Enter. The key stays hidden.

```bash
read -s "OPENAI_API_KEY?Enter OpenAI API key: "
export OPENAI_API_KEY
echo
```

### 4. Connect the server to Cursor

There is no server to start yourself: the MCP client launches it. From the `rag-mcp` folder, run this block to create Cursor's config with your own paths and key.

```bash
mkdir -p .cursor
cat > .cursor/mcp.json <<EOF_CONFIG
{
  "mcpServers": {
    "faq-rag": {
      "command": "$PWD/.venv/bin/python",
      "args": ["$PWD/mcp_server.py"],
      "env": { "OPENAI_API_KEY": "$OPENAI_API_KEY" }
    }
  }
}
EOF_CONFIG
```

The file contains your key. Git ignores `.cursor/`, so it isn't committed. Other MCP clients need the same `command`, `args` and `env`.

### 5. Test with MCP Client (Cursor)

Once the project-specific MCP configuration is created, follow these steps:

1. Open Cursor.
2. Select **File → Open Folder** and choose the local `rag-mcp` repository.
3. Select **Customize** from the left sidebar, then select the **MCPs** tab.
4. Locate **faq-rag** and open its configuration.
5. Enable the server using the toggle. Confirm that the source is `rag-mcp/.cursor/mcp.json` and the status is **Connected**.
6. Confirm that the `ask_faq` tool is listed and enabled.
7. Click **Done**.

#### Test the MCP tool

Start a new Agent chat and enter:

> Use the ask_faq tool to answer: How do I reset my password?

Confirm that Cursor invokes the `ask_faq` tool rather than reading the FAQ files directly.

The expected result is guidance to use the password reset link on the login page, citing `faq_auth.md`. Expand the tool response to verify both the `answer` and `sources` fields.

Cursor starts the MCP server automatically as a local subprocess. No separate server launch is required.

Once the smoke test passes, try the additional scenarios below. See [Results](#results) for expected outcomes.

| Test | Example | Expected |
|---|---|---|
| Multi-document retrieval | How do I reset my password and turn on SSO? | The answer cites both `faq_auth.md` and `faq_sso.md`. |
| Equity vesting | How much of my equity is vested after 3 years? | 55% vested, citing `faq_employee.md`. |
| Missing information | What is the dress code? | The answer says the FAQs don't provide the information and cites no file. |
| Retrieval with `top_k=1` | When are equity grants reviewed? | March, citing `faq_employee.md`, with at least two distinct files in `sources`. |
| Input validation | Blank question or `top_k=11` | Tool error |

Cursor words the final reply itself, so it may leave out a citation or correct an invalid `top_k` before calling the tool.

**Quick check without Cursor** — In the Terminal window from step 3, run the RAG core on its own.

```bash
echo "How do I reset my password?" | python rag_core.py
```

Expect this answer, though the wording can vary:

```json
{"answer": "Use the reset link on the login page. [faq_auth.md]", "sources": ["faq_auth.md", "faq_sso.md"]}
```

To reuse the key in a file, put `OPENAI_API_KEY=sk-...` in `.env` (ignored by Git) and load it with `set -a; source .env; set +a`.

Tests: `pip install -r requirements-dev.txt && pytest`.

## MCP tool

`ask_faq` takes `{"question": string, "top_k"?: integer}`. `question` can't be blank; `top_k` is 1 to 10, default 4. The tool is marked read-only.

| Result | When | Content |
|---|---|---|
| Success | The question was answered, including “I don't know” | `{"answer": "...", "sources": ["..."]}`, never any other keys |
| Tool error | Blank or missing `question`, `top_k` out of range or not an integer | A message naming the field |
| Tool error | Anything that fails on our side, including OpenAI errors | `the FAQ service could not answer; see the server log`; details go to the server log only |

## Configuration

All from environment variables. The server refuses to start without `OPENAI_API_KEY`. For an MCP client, set them under `env` in its config.

| Variable | Default | |
|---|---|---|
| `EMBED_MODEL` | `text-embedding-3-small` | |
| `LLM_MODEL` | `gpt-6-luna` | |
| `FAQ_DIR` | `./faqs` | |
| `CHUNK_SIZE` | `200` | Maximum characters of answer text per chunk |
| `TOP_K_DEFAULT` | `4` | |
| `OPENAI_TIMEOUT` | `20` | Seconds per attempt |
| `OPENAI_MAX_RETRIES` | `2` | Retries on timeouts, rate limits and server errors |

## How it works

1. **Chunk.** Each file is split into question/answer entries, and each answer into sentence-aligned chunks of up to 200 characters. Every chunk starts with its document title and question.
2. **Embed.** At launch, all chunks are embedded in one request and kept in memory as a matrix of unit-length rows.
3. **Retrieve.** The question is embedded the same way. A matrix product gives the cosine similarities, and the top 4 chunks are kept.
4. **Generate.** The model answers only from those chunks, cites filenames inline, or says it doesn't know.
5. **Cite.** `sources` lists the files the answer cites, topped up to two with the next best retrieved file.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Split by question, then sentence | Plain 200-character slices cut words in half and mix unrelated answers | Assumes FAQ-shaped markdown |
| Repeat the question on every chunk | The second half of a long answer still names its topic | Full chunks run slightly over 200 characters (longest: 222) |
| In-memory matrix, no vector database | Exact and instant for 6 chunks, with nothing to deploy | Re-embeds the corpus on every launch |
| Add a chunk from a second file when the top 4 share one | Meets the two-source rule without losing a better match | That file may be only loosely related |
| Cited files first in `sources` | Shows what supports the answer; invented filenames are ignored | An "I don't know" answer still lists two files |
| Index built at launch, not import | A bad key or empty corpus stops the server at once; tests stay offline | Launch needs OpenAI to be reachable |
| Out-of-range `top_k` is rejected | The limits are in the tool schema, so the client can see them and correct itself | The client may need a second call |
| MCP SDK limited to 1.x | The starter was written for it; 2.x renames the server class it imports | Moving to 2.x is a later change |
| Newer default models than the starter | [OpenAI lists](https://developers.openai.com/api/docs/deprecations) `gpt-3.5-turbo` as shut down on 2026-10-23 | |

**Extras.** Model calls have a timeout and retries. The log goes to stderr, because stdout carries the MCP messages. It has one line per question with the time taken and the similarity scores, but not the question text, which may be personal.

## Results

These are the expected results when the tool is called directly. Each question should return only `answer` and `sources`, and at least two distinct filenames in `sources`. The wording can vary between runs.

| Question | `top_k` | Expected answer | Citation checks |
|---|---|---|---|
| How do I reset my password? | 4 (default) | Use the reset link on the “login page”. | `faq_auth.md` in the answer and first in `sources` |
| How much of my equity is vested after 3 years? | 4 (default) | “55%” is vested. | `faq_employee.md` in the answer and first in `sources` |
| How do I reset my password and turn on SSO? | 4 (default) | Use the reset link on the “login page” and contact your “admin” to enable SSO. | `faq_auth.md` and `faq_sso.md` in the answer |
| What is the dress code? | 4 (default) | I don't know based on the FAQs. | No `.md` in the answer |
| When are equity grants reviewed? | 1 | Grants are reviewed annually in “March”. | `faq_employee.md` in the answer and first in `sources` |

The first four requests omit `top_k`. The last explicitly sets `top_k` to 1. When the selected passages cover only one file, retrieval adds the best passage from another file.

### Edge case tests

These check that the tool rejects bad input with a clear message. Cursor may correct a bad value before calling the tool, so you might not see every error there.

| Test | Example | Expected |
|---|---|---|
| Blank question | A question with only spaces | Tool error: `question` is required. |
| Missing question | No question sent | Tool error: `question` field required. |
| `top_k` above the limit | What is the PTO policy? with `top_k=11` | Tool error: `top_k` should be less than or equal to 10. |
| `top_k` below the minimum | What is the PTO policy? with `top_k=0` | Tool error: `top_k` should be greater than or equal to 1. |
| `top_k` not a number | What is the PTO policy? with `top_k=abc` | Tool error: `top_k` should be a valid integer. |

## Scaling this up

Roughly in the order the need would appear:

1. **Evaluation set:** a file of questions with expected sources, run on every change.
2. **Similarity floor:** skip the model call when nothing scores well. Use a labeled evaluation set to choose a cutoff.
3. **Persistent index:** a vector store such as pgvector, re-embedding only the files that changed.
4. **Hybrid search and reranking:** once there are enough documents for near-misses to matter.
5. **Service concerns:** HTTP transport, authentication, rate limits, and metrics before sharing it beyond one machine.

## Troubleshooting

If the install fails with `No matching distribution found for mcp[cli]`, you're probably running Python 3.9 or older, such as the version built into macOS. The MCP SDK requires Python 3.10 or newer.

Install the recommended Python 3.13 with [Homebrew](https://brew.sh/). If you already have Python 3.13, skip this command.

```bash
brew install python@3.13
```

If the old virtual environment is active, run `deactivate`. From the `rag-mcp` directory, move it aside with `mv .venv .venv-old`. Resume Quick start at step 2 to create a new environment.

If you have Python 3.10, 3.11, 3.12 or 3.14 instead, use its command in step 2, such as `python3.12 -m venv .venv`.

If Cursor can't connect to `faq-rag`, check that `.cursor/mcp.json` has full paths and your key, then reload the server in the MCP settings. Run step 4 again if you move the folder.
