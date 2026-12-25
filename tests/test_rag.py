"""Offline tests: a fake OpenAI client embeds by keyword and records the prompt."""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

import rag_core

VOCAB = ["password", "reset", "sso", "enable", "pto", "notice", "equity", "vesting", "march"]


def fake_embed(text):
    found = re.findall(r"\w+", text.lower())
    return [float(found.count(word)) for word in VOCAB] + [0.1]  # never a zero vector


class FakeClient:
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


def files_in(prompt):
    return re.findall(r"^From (.+):$", prompt, flags=re.M)


def test_embeddings_are_unit_length_float32(fake):
    vecs = rag_core._embed_texts(["reset password", "sso"])
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1)


@pytest.mark.parametrize("question, expected", [
    ("How do I reset my password?", "faq_auth.md"),
    ("How do I enable SSO?", "faq_sso.md"),
    ("How much PTO notice?", "faq_employee.md"),
])
def test_right_file_ranks_first(fake, question, expected):
    rag_core.ask_faq_core(question)
    assert files_in(fake.prompts[0])[0] == expected


def test_default_top_k_sends_four_chunks(fake):
    rag_core.ask_faq_core("How do I reset my password?")
    assert len(files_in(fake.prompts[0])) == 4


def test_second_file_is_added_without_dropping_a_better_chunk(fake):
    rag_core.ask_faq_core("equity vesting", top_k=2)
    files = files_in(fake.prompts[0])
    assert files[:2] == ["faq_employee.md"] * 2
    assert len(files) == 3 and files[2] != "faq_employee.md"


def test_result_has_exact_keys_and_cited_file_first(fake):
    fake.answer = "Ask your admin [faq_sso.md]."
    result = rag_core.ask_faq_core("How do I reset my password?", top_k=6)
    assert list(result) == ["answer", "sources"]
    assert result["sources"] == ["faq_sso.md", "faq_auth.md"]


def test_every_cited_file_is_listed():
    names = ["a.md", "b.md", "c.md"]
    assert rag_core._pick_sources("x [a.md] [b.md] [c.md]", names) == names


def test_cited_file_that_was_not_retrieved_is_ignored():
    assert rag_core._pick_sources("x [made_up.md]", ["a.md", "b.md", "c.md"]) == ["a.md", "b.md"]


def test_single_file_corpus_returns_one_source(fake, monkeypatch, tmp_path):
    (tmp_path / "only.md").write_text("Q: PTO?\nA: Yes.\n")
    monkeypatch.setattr(rag_core, "FAQ_DIR", str(tmp_path))
    assert rag_core.ask_faq_core("PTO?")["sources"] == ["only.md"]


def test_corpus_is_embedded_once(fake):
    rag_core.ask_faq_core("reset password")
    rag_core.ask_faq_core("enable sso")
    assert [len(batch) for batch in fake.embed_calls] == [6, 1, 1]


def test_empty_corpus_empty_question_and_empty_answer_are_errors(fake, monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        rag_core.ask_faq_core("  ")
    fake.answer = ""
    with pytest.raises(RuntimeError, match="empty answer"):
        rag_core.ask_faq_core("reset password")
    monkeypatch.setattr(rag_core, "_CHUNK_EMBEDS", None)
    monkeypatch.setattr(rag_core, "FAQ_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="No FAQ content"):
        rag_core.ask_faq_core("reset password")
