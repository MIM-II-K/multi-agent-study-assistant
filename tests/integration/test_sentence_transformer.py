"""SentenceTransformerEmbedder against a tiny randomly initialised BERT built on the fly (no download).

This checks the adapter's wiring (loading, dimension, normalisation, the query prompt, token counting);
retrieval quality with the real bge model is checked by the opt-in `-m embeddings` test below.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sentence_transformers")

from app.processing.embeddings import SentenceTransformerEmbedder  # noqa: E402

WORDS = ["breadth", "first", "search", "uses", "a", "queue", "depth", "stack", "dynamic", "programming",
         "represent", "this", "sentence", "for", "searching", "relevant", "passages", ":", "which", "?"]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    root = tmp_path_factory.mktemp("tiny")
    vocab = root / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    bert_dir = root / "bert"
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(bert_dir)
    config = BertConfig(vocab_size=5 + len(WORDS), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=37, max_position_embeddings=128)
    BertModel(config).save_pretrained(bert_dir)
    transformer = models.Transformer(str(bert_dir), max_seq_length=64)
    dim_fn = getattr(transformer, "get_embedding_dimension", None) or transformer.get_word_embedding_dimension
    pooling = models.Pooling(dim_fn(), pooling_mode="mean")
    out = root / "st"
    SentenceTransformer(modules=[transformer, pooling], device="cpu").save(str(out))
    return out


def test_adapter_wiring(tiny_model: Path) -> None:
    prefix = "represent this sentence for searching relevant passages : "
    emb = SentenceTransformerEmbedder(str(tiny_model), device="cpu", batch_size=4, query_prefix=prefix)
    assert emb.dimension == 32 and emb.model_name == str(tiny_model)
    docs = emb.embed_documents(["breadth first search uses a queue", "depth first search uses a stack"])
    assert docs.shape == (2, 32) and docs.dtype == np.float32
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    assert emb.embed_documents([]).shape == (0, 32)
    query = emb.embed_query("which search uses a queue ?")
    plain = emb.embed_documents(["which search uses a queue ?"])[0]
    assert query.shape == (32,) and not np.allclose(query, plain)  # the prompt changes the query vector
    assert emb.count_tokens("breadth first search") == 3


@pytest.mark.embeddings
def test_real_bge_model_ranks_relevant_passage_first() -> None:
    model = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    emb = SentenceTransformerEmbedder(model, query_prefix="Represent this sentence for searching relevant passages: ")
    passages = ["Breadth-first search explores a graph level by level using a queue.",
                "Dynamic programming stores answers to overlapping subproblems.",
                "The French Revolution began in 1789."]
    scores = emb.embed_documents(passages) @ emb.embed_query("Which graph traversal uses a queue?")
    assert int(np.argmax(scores)) == 0 and scores[0] > 0.5