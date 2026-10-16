"""Transformer backbone code paths on a tiny local RoBERTa (built offline in tmp_path; needs the
spacy-transformers venv, skipped elsewhere)."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("spacy_transformers")
pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from ecommerce_ner import badge_fast as bf  # noqa: E402
from ecommerce_ner import scale_study as ss  # noqa: E402
from test_scale_study import _rows  # noqa: E402


@pytest.fixture(scope="module")
def tiny_roberta(tmp_path_factory):
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast
    d = tmp_path_factory.mktemp("tiny_roberta")
    texts = [r["text"] for r in _rows(200, "P", 1)]
    bpe = tokenizers.ByteLevelBPETokenizer()
    bpe.train_from_iterator(texts, vocab_size=300, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    bpe.save_model(str(d))
    RobertaTokenizerFast(vocab_file=str(d / "vocab.json"), merges_file=str(d / "merges.txt")).save_pretrained(d)
    cfg = RobertaConfig(vocab_size=bpe.get_vocab_size(), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=130, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    RobertaModel(cfg).save_pretrained(d)
    return str(d)


@pytest.fixture(scope="module")
def data():
    return ss.ScaleData(pool=_rows(160, "P", 1), dev=_rows(24, "D", 2), test=_rows(40, "T", 3))


def _cfg(tiny, **kw):
    base = dict(backbone="transformer", sampler="badge", seed=0, n_base=40, batch=20, n_rounds=1, trf_model=tiny,
                trf_epochs=3.0, trf_titles_per_step=10, embed_batch_size=16, embed_dtype="float32")
    base.update(kw)
    return ss.ScaleRunConfig(**base)


def test_transformer_train_embed_and_run(tiny_roberta, data, tmp_path):
    cfg = _cfg(tiny_roberta)
    bb = ss.TransformerBackbone(cfg, gpu_id=-1)
    bb.setup()
    items = [data.pool[i] for i in ss.base_set(data.pool, 40, 0)]
    nlp, info = bb.train(items, data.dev, tmp_path / "w", seed=0)
    assert info["steps"] == 100 and info["dev_f"] is not None
    assert nlp.pipe_names == ["ner"]
    # the transformer config has use_upper = false: the BADGE layer is `lower`, exact, 3 slots x nO x nP x width
    layer = bf.scoring_layer(nlp)
    assert layer["kind"] == "lower" and layer["nF"] == 3 and layer["nP"] == 2
    texts = [r["text"] for r in data.pool[:12]]
    G, loss, spans = bf.batched_gradient_embeddings(nlp, texts, batch_size=5)
    assert G.shape == (12, layer["dim"]) and np.isfinite(G).all() and (np.abs(G).sum(axis=1) > 0).all()
    G1, _, _ = bf.batched_gradient_embeddings(nlp, texts, batch_size=1)
    np.testing.assert_allclose(G, G1, rtol=1e-3, atol=1e-5)          # batch-invariant, eval mode (no HF dropout)
    again, _, _ = bf.batched_gradient_embeddings(nlp, texts, batch_size=5)
    np.testing.assert_array_equal(G, again)                           # deterministic
    # eval-mode oracle loss is deterministic too
    exs = bf.make_examples(nlp, data.eval_items(data.test))
    assert bf.ner_oracle_loss(nlp, exs) == bf.ner_oracle_loss(nlp, exs) > 0
    ev = ss.evaluate_model(nlp, data, items)
    assert ev["test_loss"] > 0 and ev["test"]["per_category"]


def test_transformer_run_scale_run(tiny_roberta, data, tmp_path):
    cfg = _cfg(tiny_roberta)
    bb = ss.TransformerBackbone(cfg, gpu_id=-1)
    bb.setup()
    res = ss.run_scale_run(cfg, data, bb, tmp_path / "base", tmp_path / "run.json", device="cpu")
    assert res["complete"] and [c["labels"] for c in res["curve"]] == [40, 60]
    assert len(res["curve"][1]["selected"]["asins"]) == 20
    assert not (tmp_path / "run.ckpt").exists()            # transformer: no 500 MB checkpoint, retrain on resume
