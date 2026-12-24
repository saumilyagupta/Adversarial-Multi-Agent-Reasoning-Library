"""Retrieval, using a small deterministic embedder instead of a real model."""

import json
import logging
import pickle

import numpy as np
import pytest

from amar.RAG import DocumentLoader, Embedder, FAISSStore, IndexLoadError, TextChunker


class LetterEmbedder:
    model_name = "letters"

    def embed_query(self, text):
        v = np.zeros(128)
        for ch in text.lower():
            v[ord(ch) % 128] += 1
        return v / np.linalg.norm(v)

    def embed_texts(self, texts):
        return np.array([self.embed_query(t) for t in texts])


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.txt").write_text("zzz zzz zzz", encoding="utf-8")
    (d / "b.md").write_text("hello world", encoding="utf-8")
    (d / "skip.csv").write_text("no", encoding="utf-8")
    return d


@pytest.fixture
def saved(docs, tmp_path):
    index = tmp_path / "idx"
    FAISSStore.from_directory(str(docs), embedder=LetterEmbedder(), persist_directory=str(index))
    return index


def _open(index):
    return FAISSStore(embedder=LetterEmbedder(), persist_directory=str(index))


def test_search_finds_the_closest_document(docs):
    store = FAISSStore.from_directory(str(docs), embedder=LetterEmbedder())
    top = store.search("zzz", k=1)[0]
    assert top.content == "zzz zzz zzz" and top.source.endswith("a.txt")
    assert len(store.search("zzz", k=10)) == 2
    assert len(store.search("zzz", k=10, score_threshold=0.9)) == 1
    assert FAISSStore(embedder=LetterEmbedder()).search("x") == []


def test_rebuilding_does_not_duplicate(docs, saved):
    store = FAISSStore.from_directory(
        str(docs), embedder=LetterEmbedder(), persist_directory=str(saved))
    assert store.count == 2 and _open(saved).count == 2


def test_saved_index_reopens_with_same_results(saved):
    assert _open(saved).search("hello", k=1)[0].content == "hello world"


def test_pickle_index_is_refused_and_never_run(saved, tmp_path):
    marker = tmp_path / "ran"

    class Attack:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    (saved / "default_documents.json").unlink()
    (saved / "default_documents.pkl").write_bytes(pickle.dumps(Attack()))
    with pytest.raises(IndexLoadError, match="pickle"):
        _open(saved)
    assert not marker.exists()


@pytest.mark.parametrize("change", [
    lambda d: d.update(version=99),
    lambda d: d.update(embedding_model="other"),
    lambda d: d["documents"].pop(),
    lambda d: d.pop("documents"),
])
def test_unusable_index_raises(saved, change):
    path = saved / "default_documents.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(IndexLoadError):
        _open(saved)


def test_corrupt_files_raise(saved):
    (saved / "default_documents.json").write_text("{", encoding="utf-8")
    with pytest.raises(IndexLoadError):
        _open(saved)


def test_saving_an_empty_store_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        FAISSStore(embedder=LetterEmbedder()).save(str(tmp_path))


def test_search_with_context_includes_neighbours():
    store = FAISSStore(embedder=LetterEmbedder())
    text = "aaaa aaaa. bbbb bbbb. cccc cccc."
    store.add_chunks(TextChunker(chunk_size=12, chunk_overlap=0).chunk_text(text, source="s"))
    assert len(store.search_with_context("bbbb", k=1)) == 1
    assert len(store.search_with_context("bbbb", k=1, context_window=1)) == 3


@pytest.mark.parametrize("text", ["word " * 200, "x" * 950, "One. Two? Three! " * 40])
def test_chunks_respect_the_size_and_lose_no_words(text):
    chunks = TextChunker(chunk_size=100, chunk_overlap=20).chunk_text(text, source="s")
    assert all(len(c.content) <= 100 for c in chunks)
    assert {w for c in chunks for w in c.content.split()} >= set(text.split()) or "x" in text
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunker_rejects_overlap_not_below_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=10, chunk_overlap=10)


def test_loader_logs_unreadable_files_and_continues(docs, caplog, capsys):
    (docs / "bad.pdf").write_bytes(b"not a pdf")
    with caplog.at_level(logging.WARNING, logger="amar"):
        loaded = DocumentLoader().load_directory(str(docs))
    assert [d.metadata["file_name"] for d in loaded] == ["a.txt", "b.md"]
    assert "bad.pdf" in caplog.text and capsys.readouterr().out == ""


def test_loader_errors(docs):
    loader = DocumentLoader()
    with pytest.raises(FileNotFoundError):
        loader.load_file(str(docs / "none.txt"))
    with pytest.raises(ValueError, match="Unsupported"):
        loader.load_file(str(docs / "skip.csv"))
    with pytest.raises(FileNotFoundError):
        loader.load_directory(str(docs / "none"))


def test_loader_reads_pdf(tmp_path):
    from pypdf import PdfWriter
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(str(tmp_path / "blank.pdf"))
    assert DocumentLoader().load_file(str(tmp_path / "blank.pdf")).metadata["num_pages"] == 1


def test_embedder_uses_the_model(monkeypatch):
    import sys
    from types import SimpleNamespace

    class Model:
        def __init__(self, name, device=None):
            pass

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, text, **kw):
            return np.ones((len(text), 2)) if isinstance(text, list) else np.array([0.6, 0.8])

    module = SimpleNamespace(SentenceTransformer=Model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    e = Embedder()
    assert e.embedding_dimension == 2
    assert e.embed_texts(["a", "b"]).shape == (2, 2)
    assert e.embed_texts([]).size == 0
    assert e.similarity("a", "b") == pytest.approx(1.0)
