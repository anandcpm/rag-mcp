"""Shared test setup. Tests run offline against a fake OpenAI client."""
import os
import re
from types import SimpleNamespace as NS

import pytest

# rag_core refuses to import without a key. Always override it, so the tests
# can never spend money on a real one.
os.environ["OPENAI_API_KEY"] = "test-key"

import rag_core  # noqa: E402  (needs the key set above)

VOCAB = ["password", "reset", "sso", "enable", "pto", "notice", "equity", "vesting", "march"]


def fake_embed(text):
    found = re.findall(r"\w+", text.lower())
    return [float(found.count(word)) for word in VOCAB] + [0.1]  # never a zero vector


class FakeClient:
    """Embeds by keyword count and records the prompts it is sent."""

    def __init__(self):
        self.answer = "Use the reset link [faq_auth.md]."
        self.embed_calls = []
        self.prompts = []
        self.embeddings = NS(create=self._embed)
        self.chat = NS(completions=NS(create=self._chat))

    def _embed(self, model, input):
        self.embed_calls.append(input)
        return NS(data=[NS(embedding=fake_embed(text)) for text in input])

    def _chat(self, model, messages):
        self.prompts.append(messages[-1]["content"])
        return NS(choices=[NS(message=NS(content=self.answer))])


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(rag_core, "client", client)
    for name, empty in (("_CHUNKS", []), ("_SOURCES", []), ("_CHUNK_EMBEDS", None)):
        monkeypatch.setattr(rag_core, name, empty)
    return client
