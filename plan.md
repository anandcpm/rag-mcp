# Build plan

One PR at a time, each branched from `main` after the previous one has merged.
Every PR leaves the MCP server runnable and is verified before it is opened.

## Requirements

| # | Requirement | Phase |
|---|---|---|
| R1 | Ingest a directory of FAQ markdown files | 1 |
| R2 | Chunks of ~200 characters | 1 |
| R3 | Cosine-similarity retrieval, top 4 chunks by default | 2 |
| R4 | LLM answer grounded in the retrieved content | 2 |
| R5 | Cite at least 2 distinct source filenames when available | 2 |
| R6 | One MCP tool, `ask_faq`, over stdio | 1 (make the starter launch), 3 |
| R7 | Input: `question` required; `top_k` optional, default 4, 1–10 accepted | 3 |
| R8 | Output: exactly `answer` and `sources`, no extra fields | 3 |
| R9 | Config from environment; fail fast without an API key | 3 (key check already in starter) |

## Phases

Three PRs in total, after the base commit.

| Phase | Scope | Done when |
|---|---|---|
| 0. Base (no PR) | Unmodified starter | On `main`, and its behaviour recorded below |
| 1. Ingestion | `_chunk_text`, `_load_and_chunk_faqs`; limit the MCP SDK version so the starter server launches | Every FAQ answer is in the chunks, each chunk names its question, sizes are ~200; an MCP client can launch the server and call the tool |
| 2. RAG core | Embeddings, cosine top-k ranking, grounded generation, the two-source rule | The right file ranks first for a known question; live answers are correct and cited; an unanswerable question gets "I don't know" |
| 3. MCP wrapper and finish | Closed input and output schemas, readable tool errors, index built at launch, model-call timeouts and retries, logging to stderr only, README with client setup and design decisions | A real stdio client gets the right result for good and bad input; a clean clone works by following the README |

## Findings from running the base

- **The server does not launch on a fresh install.** `mcp[cli]>=1.2.0` has no upper limit, so it installs a newer major version of the MCP SDK, which renamed the `FastMCP` class the starter imports. Phase 1 limits it to `<2`, the version the starter was written for, and leaves `mcp_server.py` unchanged.
- The tool's structured output is nested under an extra `result` field and allows any key inside it, but R8 asks for exactly `answer` and `sources`. Fixed in phase 3.
- `top_k` of 0 or 11 is silently replaced with 4, and the 1–10 range is missing from the input schema, so a client cannot know about it. Fixed in phase 3.
- When OpenAI rejects a call, its raw error text is passed on to the MCP client. Phase 3 returns a short message and logs the details instead.
- `ndarray | None` needs **Python 3.10+**; macOS ships 3.9. Documented in phase 3.
- `ask_faq_core` returns `sources[:2]` in alphabetical order, which can drop the best match. Fixed in phase 2.
- The starter's default `gpt-3.5-turbo` was shut down on 2026-10-23 according to [OpenAI's deprecations page](https://developers.openai.com/api/docs/deprecations). Phase 2 moves the defaults to `gpt-6-luna` and `text-embedding-3-small`.

## Out of scope

Vector database, reranking, hybrid search, HTTP transport, authentication,
streaming. The corpus is a few kilobytes and the client launches the server
locally, so these would add moving parts without improving the answers.
