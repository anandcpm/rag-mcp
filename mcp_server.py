import logging
import os
from typing import Annotated, List

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

import rag_core

# Fail fast on missing key so errors are crisp
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set")

# Logs go to stderr (the default): stdout carries the MCP messages.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpx2", "mcp"):  # one line per HTTP call or MCP message is noise
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("server")

mcp = FastMCP("faq-rag")


class FaqAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")  # exactly these two keys

    answer: str
    sources: List[str]


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))  # clients may ask for approval otherwise
def ask_faq(
    question: str,
    top_k: Annotated[int, Field(ge=1, le=10, description="How many FAQ chunks to retrieve")] = rag_core.TOP_K_DEFAULT,
) -> FaqAnswer:
    """Answer a question from the FAQ corpus and cite at least two files.

    Says it doesn't know when the FAQs do not cover the question.
    """
    q = (question or "").strip()
    if not q:
        raise ValueError("`question` is required")
    try:
        return FaqAnswer(**rag_core.ask_faq_core(q, top_k=top_k))
    except Exception:
        # Input is already checked, so this is our fault or OpenAI's. Log the
        # details; the client only gets a short message.
        log.exception("ask_faq failed")
        raise RuntimeError("the FAQ service could not answer; see the server log") from None


if __name__ == "__main__":
    # Build the index first, so a bad key or an empty FAQ directory stops the launch.
    rag_core._preload()
    # STDIO transport (client launches this as a subprocess)
    mcp.run(transport="stdio")
