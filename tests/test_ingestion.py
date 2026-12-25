import pytest

from rag_core import FAQ_DIR, _chunk_text, _load_and_chunk_faqs


@pytest.mark.parametrize("text", ["", "  \n "])
def test_blank_text_gives_no_chunks(text):
    assert _chunk_text(text) == []


def test_sentences_stay_whole_and_are_packed_together():
    assert _chunk_text("One two. Three four. Five six.", size=20) == ["One two. Three four.", "Five six."]


def test_long_sentence_splits_between_words():
    text = "alpha beta gamma delta epsilon"
    chunks = _chunk_text(text, size=12)
    assert all(len(c) <= 12 for c in chunks)
    assert " ".join(chunks) == text


def test_word_longer_than_the_limit_is_cut_not_dropped():
    chunks = _chunk_text("x" * 25, size=10)
    assert [len(c) for c in chunks] == [10, 10, 5]


def test_corpus_chunks_are_labelled_with_file_and_question():
    chunks, sources = _load_and_chunk_faqs(FAQ_DIR)
    assert len(chunks) == len(sources)
    assert set(sources) == {"faq_auth.md", "faq_employee.md", "faq_sso.md"}
    assert chunks[sources.index("faq_auth.md")] == (
        "Auth FAQ | How do I reset my password?\nUse the reset link on the login page."
    )


def test_long_answer_repeats_its_question_and_loses_no_text():
    chunks, _ = _load_and_chunk_faqs(FAQ_DIR)
    pto = [c.split("\n", 1) for c in chunks if "unlimited PTO policy?" in c]
    assert len(pto) > 1
    assert all(len(body) <= 200 for _, body in pto)
    assert " ".join(body for _, body in pto) == (
        "TechFlow offers unlimited PTO with a minimum requirement of 15 days per year. "
        "Employees must get approval for time off exceeding 2 consecutive weeks. "
        "PTO requests require 2-week notice except for emergencies."
    )


def test_text_before_the_first_question_is_kept(tmp_path):
    (tmp_path / "a.md").write_text("# T\nIntro line.\n\nQ: Why?\nA: Because.\n")
    assert _load_and_chunk_faqs(str(tmp_path)) == (["T\nIntro line.", "T | Why?\nBecause."], ["a.md", "a.md"])


def test_only_markdown_files_are_loaded_in_name_order(tmp_path):
    for name in ("b.md", "a.md", "notes.txt"):
        (tmp_path / name).write_text("Q: Why?\nA: Because.\n")
    assert _load_and_chunk_faqs(str(tmp_path))[1] == ["a.md", "b.md"]
