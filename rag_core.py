import os
import re
import json
import logging
import textwrap
import time
from typing import Dict, List, Tuple
from pathlib import Path

import numpy as np
from openai import OpenAI

# --- Config ---
FAQ_DIR = os.getenv("FAQ_DIR", str(Path(__file__).parent / "faqs"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-6-luna")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "4"))
OPENAI_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "20"))  # seconds per attempt
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "2"))  # the SDK backs off between attempts
MIN_SOURCES = 2  # cite at least this many distinct files when the corpus has them

log = logging.getLogger("rag")

# Initialize the OpenAI client (fail fast if key missing)
_API_KEY = os.getenv("OPENAI_API_KEY")
if not _API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set")
client = OpenAI(api_key=_API_KEY, timeout=OPENAI_TIMEOUT, max_retries=OPENAI_MAX_RETRIES)

# Globals (preloaded when the server launches): one list entry and one matrix row per chunk
_CHUNKS: List[str] = []
_SOURCES: List[str] = []
_CHUNK_EMBEDS: np.ndarray | None = None  # shape: (N, d), unit-length rows

# ---------------- Core utilities ----------------
def _chunk_text(text: str, size: int = CHUNK_SIZE) -> List[str]:
    """Split text into fixed-size chunks and return the list of chunks.

    `size` is a maximum: whole sentences are packed together, and only an
    over-long sentence is split, between words where possible.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    # textwrap also collapses whitespace, and hard-cuts a word longer than `size`.
    pieces = [p for s in sentences for p in textwrap.wrap(s, size, break_on_hyphens=False)]

    chunks: List[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + 1 + len(piece) <= size:
            chunks[-1] += " " + piece
        else:
            chunks.append(piece)
    return chunks

def _split_entries(markdown: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Parse an FAQ file into (title, [(question, answer), ...]).

    Handles both styles in the corpus: a "## Question" heading followed by a
    paragraph, and "Q: ..." / "A: ..." lines.
    """
    title = ""
    entries: List[Tuple[str, List[str]]] = []
    for line in markdown.splitlines():
        line = line.strip()
        if not title and not entries and line.startswith("# "):
            title = line[2:].strip()
        elif m := re.match(r"(?:#{1,6}\s+|Q:\s*)(.+)", line):
            entries.append((m.group(1), []))
        elif line:
            if not entries:
                entries.append(("", []))  # text before the first question
            entries[-1][1].append(re.sub(r"^A:\s*", "", line))
    return title, [(question, " ".join(answer)) for question, answer in entries]

def _load_and_chunk_faqs(faq_dir: str) -> Tuple[List[str], List[str]]:
    """Load *.md files, chunk each, and return (chunks, matching_source_filenames).

    Each chunk starts with its title and question (not counted in CHUNK_SIZE),
    so every part of a long answer still names its topic.
    """
    chunks: List[str] = []
    sources: List[str] = []
    for path in sorted(Path(faq_dir).glob("*.md")):  # sorted: same order every run
        title, entries = _split_entries(path.read_text(encoding="utf-8"))
        for question, answer in entries:
            header = " | ".join(part for part in (title, question) if part)
            for piece in _chunk_text(answer):
                chunks.append(f"{header}\n{piece}".strip())
                sources.append(path.name)
    return chunks, sources

def _embed_texts(texts: List[str]) -> np.ndarray:
    """Create embeddings for texts and return a (N, d) float32 numpy array.

    Rows are unit length, so a dot product gives the cosine similarity.
    """
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

def _embed_query(q: str) -> np.ndarray:
    """Create an embedding for the query and return a (d,) float32 vector.

    Unit length, like the rows from _embed_texts.
    """
    return _embed_texts([q])[0]

def _retrieve(q_emb: np.ndarray, top_k: int) -> List[int]:
    """Return chunk indices, best match first: the top_k, plus source backfill.

    If the top_k chunks cover fewer than MIN_SOURCES files, the best chunk from
    the next file is added. It is added, not swapped in, so meeting the citation
    rule never costs the model a more relevant chunk.
    """
    sims = _CHUNK_EMBEDS @ q_emb  # cosine if rows are normalized (they are, in _embed_texts)
    ranked = np.argsort(-sims, kind="stable").tolist()
    picked = ranked[:top_k]
    files = {_SOURCES[i] for i in picked}
    for i in ranked[top_k:]:
        if len(files) >= MIN_SOURCES:
            break
        if _SOURCES[i] not in files:
            picked.append(i)
            files.add(_SOURCES[i])
    return picked

SYSTEM_PROMPT = """Answer the question using only the FAQ excerpts in the context.
- Cite the file each fact comes from in square brackets, e.g. [faq_example.md].
- Cite every excerpt you use, and none that you do not use.
- If the excerpts do not contain the answer, say "I don't know based on the FAQs." and cite nothing.
- Answer in one to three sentences."""

def _generate_answer(context: str, question: str) -> str:
    """Call the chat model to answer using only context and cite filenames.

    The rules are in SYSTEM_PROMPT; an empty reply raises an error.
    """
    # No temperature: reasoning models such as the default one do not take it.
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    answer = (resp.choices[0].message.content or "").strip()
    if not answer:
        raise RuntimeError("The chat model returned an empty answer")
    return answer

def _pick_sources(answer: str, retrieved: List[str]) -> List[str]:
    """Return the files the answer cites, topped up to MIN_SOURCES with the next best."""
    cited = [name for name in retrieved if name in answer]
    others = [name for name in retrieved if name not in cited]
    return cited + others[:max(0, MIN_SOURCES - len(cited))]

# ---------------- Public API ----------------
def ask_faq_core(question: str, top_k: int = TOP_K_DEFAULT) -> Dict[str, object]:
    q = (question or "").strip()
    if not q:
        raise ValueError("question is required")
    if top_k <= 0:
        top_k = TOP_K_DEFAULT

    if _CHUNK_EMBEDS is None:
        _preload()

    start = time.perf_counter()
    q_emb = _embed_query(q)
    top_idx = _retrieve(q_emb, top_k)
    context = "\n\n".join(f"From {_SOURCES[i]}:\n{_CHUNKS[i]}" for i in top_idx)
    answer = _generate_answer(context, q)
    retrieved = list(dict.fromkeys(_SOURCES[i] for i in top_idx))  # distinct, best first
    # Log scores, not the question: questions may contain personal details.
    hits = [f"{_SOURCES[i]}:{_CHUNK_EMBEDS[i] @ q_emb:.2f}" for i in top_idx]
    log.info("answered in %.1fs, hits=%s", time.perf_counter() - start, hits)
    return {"answer": answer, "sources": _pick_sources(answer, retrieved)}

# ---------------- Module preload ----------------
def _preload() -> None:
    """Load and chunk FAQs, compute embeddings, L2-normalize rows, assign globals.

    Runs at server launch (or first use in the CLI), not at import, so tests
    stay offline.
    """
    global _CHUNKS, _SOURCES, _CHUNK_EMBEDS
    chunks, sources = _load_and_chunk_faqs(FAQ_DIR)
    if not chunks:
        raise RuntimeError(f"No FAQ content found in {FAQ_DIR}")
    embeds = _embed_texts(chunks)
    _CHUNKS, _SOURCES = chunks, sources
    _CHUNK_EMBEDS = embeds  # last, because it marks the index as ready
    log.info("indexed %d chunks from %d files", len(chunks), len(set(sources)))

# ---------------- Optional CLI runner ----------------
def main_cli():
    q = input("Enter your question: ")
    print(json.dumps(ask_faq_core(q), indent=2))

if __name__ == "__main__":
    main_cli()
