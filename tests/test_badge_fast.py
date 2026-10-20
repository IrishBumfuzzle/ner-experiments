"""Batched BADGE gradient embeddings and torch k-means++ (CPU; no network)."""

import random

import numpy as np
import pytest
import spacy
from spacy.training import Example

torch = pytest.importorskip("torch")

from ecommerce_ner import badge_fast as bf  # noqa: E402
from ecommerce_ner.al_strategies import BadgeSampler, kmeanspp_seeding  # noqa: E402
from ecommerce_ner.config import PipelineConfig  # noqa: E402
from ecommerce_ner.model import EcommerceNERModel  # noqa: E402

BRANDS = ["Anker", "Spigen", "Ugreen", "Belkin", "Otterbox"]
TYPES = ["Case", "Charger", "Screen Protector", "Cable", "Holder"]
DEVICES = ["iPhone 13", "Galaxy S22", "Pixel 7"]
COLORS = ["Black", "Blue", "Clear", "Red"]


def _titles(n, seed=0):
    rnd = random.Random(seed)
    items = []
    for _ in range(n):
        b, t, d, c = rnd.choice(BRANDS), rnd.choice(TYPES), rnd.choice(DEVICES), rnd.choice(COLORS)
        text = f"{b} {t} for {d} {c}" if rnd.random() < 0.8 else f"{b} {c} {t}"
        ents = []
        for s, lab in ((b, "BRAND"), (t, "PRODUCT_TYPE"), (d, "COMPATIBLE_DEVICE"), (c, "COLOR_ATTR")):
            i = text.find(s)
            if i >= 0:
                ents.append((i, i + len(s), lab))
        items.append({"text": text, "entities": ents})
    return items


def _train(nlp, items, epochs=3):
    labels = PipelineConfig().taxonomy.all_labels
    ner = nlp.get_pipe("ner")
    for lab in labels:
        ner.add_label(lab)
    exs = []
    for it in items:
        doc = nlp.make_doc(it["text"])
        doc.ents = spacy.util.filter_spans([doc.char_span(s, e, label=l, alignment_mode="contract") for s, e, l in it["entities"]])
        exs.append(Example(nlp.make_doc(it["text"]), doc))
    spacy.util.fix_random_seed(0)
    opt = nlp.initialize(lambda: exs)
    for _ in range(epochs):
        random.shuffle(exs)
        for i in range(0, len(exs), 8):
            nlp.update(exs[i:i + 8], sgd=opt, drop=0.1)
    return nlp


@pytest.fixture(scope="module")
def upper_model():
    nlp = spacy.blank("en")
    nlp.add_pipe("ner")
    _train(nlp, _titles(120))
    return EcommerceNERModel(nlp=nlp)


def _lower_nlp(items):
    nlp = spacy.blank("en")
    nlp.add_pipe("ner", config={"model": {
        "@architectures": "spacy.TransitionBasedParser.v2", "state_type": "ner", "extra_state_tokens": False,
        "hidden_width": 24, "maxout_pieces": 2, "use_upper": False, "nO": None,
        "tok2vec": {"@architectures": "spacy.HashEmbedCNN.v2", "pretrained_vectors": None, "width": 32, "depth": 2,
                    "embed_size": 300, "window_size": 1, "maxout_pieces": 2, "subword_features": True}}})
    return _train(nlp, items)


@pytest.fixture(scope="module")
def lower_nlp():
    return _lower_nlp(_titles(120, seed=1))


EVAL_TEXTS = _titles(24, seed=5)
EVAL_TEXTS = [t["text"] for t in EVAL_TEXTS] + ["", "Zzzz qqq unknown words only", "Anker " * 12]


def test_batched_equals_per_title(upper_model):
    sampler = BadgeSampler(upper_model)
    G, loss, spans = bf.batched_gradient_embeddings(upper_model.nlp, EVAL_TEXTS, batch_size=7)
    assert G.shape[0] == len(EVAL_TEXTS) and np.isfinite(G).all()
    n_checked = 0
    for i, text in enumerate(EVAL_TEXTS):
        vec, ref_loss, ents = sampler.gradient_embedding(text)
        if vec is None:       # empty title
            assert not G[i].any() and loss[i] == 0 and spans[i] == []
            continue
        np.testing.assert_allclose(G[i], vec, rtol=1e-4, atol=1e-5)
        assert loss[i] == pytest.approx(ref_loss, rel=1e-4, abs=1e-6)
        assert spans[i] == [(e["start_char"], e["end_char"], e["label"]) for e in ents]
        n_checked += 1
    assert n_checked >= len(EVAL_TEXTS) - 1
    # the comparison is only meaningful if the gradients are not vanishing (an overfitted model would pass trivially)
    assert np.abs(G).max() > 0.05 and (np.abs(G).sum(axis=1) > 1e-3).sum() >= 20


def test_includes_title_without_predicted_entities(upper_model):
    """Zero entities predicted -> every step is an O action; the embedding is still finite and equal to the reference."""
    nlp = upper_model.nlp
    text = "Zzzz qqq unknown words only"
    G, loss, spans = bf.batched_gradient_embeddings(nlp, [text])
    vec, ref_loss, _ = BadgeSampler(upper_model).gradient_embedding(text)
    np.testing.assert_allclose(G[0], vec, rtol=1e-4, atol=1e-5)


def test_batch_size_invariance(upper_model, lower_nlp):
    for nlp in (upper_model.nlp, lower_nlp):
        ref, ref_loss, _ = bf.batched_gradient_embeddings(nlp, EVAL_TEXTS, batch_size=256)
        for bs in (1, 5):
            G, loss, _ = bf.batched_gradient_embeddings(nlp, EVAL_TEXTS, batch_size=bs)
            np.testing.assert_allclose(G, ref, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(loss, ref_loss, rtol=1e-4, atol=1e-6)


def test_scoring_layer_description(upper_model, lower_nlp):
    up = bf.scoring_layer(upper_model.nlp)
    assert up["kind"] == "upper" and up["dim"] == up["nO"] * up["nH"]
    lo = bf.scoring_layer(lower_nlp)
    assert lo["kind"] == "lower" and lo["nF"] == 3 and lo["nP"] == 2 and lo["nI"] == 24
    assert lo["dim"] == 3 * lo["nO"] * 2 * 24


def test_lower_preactivation_matches_spacy_state_vector(lower_nlp):
    ner = lower_nlp.get_pipe("ner")
    lower = ner.model.get_ref("lower")
    Wflat = bf._np(lower.get_param("W"))
    seen = []

    def on_step(idx, d, stepwise, states, h):
        ids = np.asarray(stepwise.get_token_ids(states))
        x = bf._np(stepwise.tokvecs)
        pre = bf.lower_preactivation(stepwise, lower, ids, x, Wflat)
        ref = bf._np(stepwise.state2vec.predict(ids))
        seen.append(np.abs(pre.max(axis=2) - ref).max())

    exs = bf.make_examples(lower_nlp, _titles(10, seed=9))
    bf.walk_oracle(lower_nlp, exs, on_step, batch_size=4)
    assert seen and max(seen) < 1e-4


def test_lower_gradient_matches_autograd(lower_nlp):
    """The batched lower-layer (transformer-style) embedding equals torch autograd of
    sum_t <d_t, maxout(sum_f W_f x_{id_f} + b)> w.r.t. W, per title, with padded slots excluded."""
    ner = lower_nlp.get_pipe("ner")
    lower = ner.model.get_ref("lower")
    nF, nO, nP, nI = (lower.get_dim(k) for k in ("nF", "nO", "nP", "nI"))
    texts = [t["text"] for t in _titles(6, seed=11)]
    G, _, _ = bf.batched_gradient_embeddings(lower_nlp, texts, batch_size=3)
    assert np.abs(G).max() > 0.05

    examples, _ = bf._pseudo_examples(lower_nlp, texts, 8)
    per_title = {i: [] for i in range(len(texts))}

    def on_step(idx, d, stepwise, states, h):
        ids = np.asarray(stepwise.get_token_ids(states))
        x = bf._np(stepwise.tokvecs).copy()
        for r, i in enumerate(idx):
            per_title[int(i)].append((ids[r].copy(), x, (d * np.asarray(stepwise._class_mask))[r].copy()))

    bf.walk_oracle(lower_nlp, examples, on_step, batch_size=3)
    W0 = torch.tensor(bf._np(lower.get_param("W")))
    for i in range(len(texts)):
        W = W0.clone().requires_grad_(True)
        total = torch.zeros(())
        for ids, x, d in per_title[i]:
            xt = torch.tensor(x)
            pre = torch.zeros(nO, nP)
            for f in range(nF):
                if ids[f] >= 0:
                    pre = pre + (W[f].reshape(nO * nP, nI) @ xt[ids[f]]).reshape(nO, nP)
            pre = pre + 0.0
            # b / padding are constants w.r.t. W but decide the argmax: add them for the forward pass
            const = torch.tensor(bf._np(lower.get_param("b"))).reshape(nO, nP)
            padv = torch.tensor(bf._np(lower.get_param("pad"))).reshape(nF, nO, nP)
            for f in range(nF):
                if ids[f] < 0:
                    const = const + padv[f]
            total = total + (torch.tensor(d) * (pre + const).max(dim=1).values).sum()
        total.backward()
        np.testing.assert_allclose(G[i], W.grad.numpy().ravel(), rtol=2e-3, atol=1e-4)


def test_oracle_loss_eval_mode_and_decreases(upper_model):
    nlp = upper_model.nlp
    items = _titles(40, seed=3)
    exs = bf.make_examples(nlp, items)
    a = bf.ner_oracle_losses(nlp, exs, batch_size=16)
    b = bf.ner_oracle_losses(nlp, exs, batch_size=3)
    np.testing.assert_allclose(a, b, rtol=1e-5)          # batch-invariant and deterministic
    assert (a >= 0).all() and a.mean() == pytest.approx(bf.ner_oracle_loss(nlp, exs), rel=1e-9)
    # an untrained model has a much larger oracle loss than the trained one
    fresh = spacy.blank("en")
    fresh.add_pipe("ner")
    for lab in PipelineConfig().taxonomy.all_labels:
        fresh.get_pipe("ner").add_label(lab)
    fresh.initialize(lambda: exs)
    assert bf.ner_oracle_loss(fresh, exs) > 2 * a.mean()
    # weights untouched and no gradient buffers left behind
    w0 = nlp.get_pipe("ner").model.get_ref("upper").get_param("W").copy()
    bf.ner_oracle_loss(nlp, exs)
    np.testing.assert_array_equal(w0, nlp.get_pipe("ner").model.get_ref("upper").get_param("W"))


def test_oracle_loss_matches_update_loss():
    """Per state the loss is get_batch_loss's (d_scores ** 2).sum(): the quantity nlp.update accumulates in
    losses["ner"]. A freshly initialised model has a zero ``upper`` layer, so the step model's hard-coded
    0.1 state-vector dropout cannot change its scores and the two agree exactly (titles < 50 moves, so the
    oracle cut of update() does not apply)."""
    nlp = spacy.blank("en")
    nlp.add_pipe("ner")
    for lab in PipelineConfig().taxonomy.all_labels:
        nlp.get_pipe("ner").add_label(lab)
    exs = bf.make_examples(nlp, _titles(60, seed=4))
    nlp.initialize(lambda: exs)
    mine = bf.ner_oracle_losses(nlp, exs).sum()
    losses = {}
    nlp.update(exs, sgd=None, drop=0.0, losses=losses)
    assert mine > 0
    assert losses["ner"] == pytest.approx(mine, rel=1e-4)


# ---------------------------------------------------------------------------
# k-means++
# ---------------------------------------------------------------------------


def test_kmeanspp_first_pick_and_determinism():
    X = np.random.default_rng(0).normal(size=(200, 8)).astype(np.float32)
    a = bf.kmeanspp_torch(X, 20, seed=3, device="cpu")
    b = bf.kmeanspp_torch(X, 20, seed=3, device="cpu")
    c = bf.kmeanspp_torch(X, 20, seed=4, device="cpu")
    assert a == b and a != c
    assert len(set(a)) == 20
    assert a[0] == kmeanspp_seeding(X.astype(np.float64), 5, np.random.default_rng(0))[0] == int(np.argmax((X ** 2).sum(1)))
    assert len(bf.kmeanspp_torch(X, 10_000, seed=0, device="cpu")) == 200       # k > n -> n
    assert bf.kmeanspp_torch(X, 0, seed=0, device="cpu") == []
    # tensor input and float16 storage work
    assert len(bf.kmeanspp_torch(torch.from_numpy(X).half(), 15, seed=1, device="cpu")) == 15


def test_kmeanspp_distribution_matches_numpy():
    X = np.array([[5.0, 0], [0, 0], [1, 0], [0, 2], [3, 3], [-2, 1]], dtype=np.float32)
    first = int(np.argmax((X ** 2).sum(1)))
    d2 = ((X - X[first]) ** 2).sum(1)
    expected = d2 / d2.sum()
    trials = 3000
    t_counts = np.zeros(len(X))
    n_counts = np.zeros(len(X))
    for s in range(trials):
        t_counts[bf.kmeanspp_torch(X, 2, seed=s, device="cpu")[1]] += 1
        n_counts[kmeanspp_seeding(X.astype(np.float64), 2, np.random.default_rng(s))[1]] += 1
    np.testing.assert_allclose(t_counts / trials, expected, atol=0.03)
    np.testing.assert_allclose(n_counts / trials, expected, atol=0.03)
    assert t_counts[first] == 0


def test_kmeanspp_chunk_size_and_fp16_do_not_change_picks():
    # the chunk only bounds the float32 temporaries on the GPU (the transformer pool is ~7 GB of fp16 on an 11 GB
    # card: ada job 27370 ran out of memory at chunk 16384); picks must not depend on it
    X = np.random.default_rng(3).normal(size=(1000, 24)).astype(np.float16)
    ref = bf.kmeanspp_torch(X, 40, seed=5, device="cpu", chunk=16384)
    for chunk in (1, 7, 128, 999, 1000):
        assert bf.kmeanspp_torch(X, 40, seed=5, device="cpu", chunk=chunk) == ref
    assert len(set(ref)) == 40
    X32 = X.astype(np.float32)
    before = X32.copy()
    assert bf.kmeanspp_torch(X32, 40, seed=5, device="cpu", chunk=128) == ref     # fp32 input: same picks
    assert np.array_equal(X32, before)                                            # and the input is never modified


def test_kmeanspp_degenerate_and_zero_gradients():
    X = np.ones((30, 4), dtype=np.float32)            # all points coincide
    picks = bf.kmeanspp_torch(X, 10, seed=2, device="cpu")
    assert len(picks) == 10 and len(set(picks)) == 10
    Z = np.zeros((25, 6), dtype=np.float32)           # a model with no gradient signal at all
    picks = bf.pick_badge(Z, 8, seed=0, device="cpu")
    assert len(set(picks)) == 8
    mixed = np.zeros((25, 6), dtype=np.float32)
    mixed[:3] = np.random.default_rng(0).normal(size=(3, 6))
    picks = bf.pick_badge(mixed, 10, seed=0, device="cpu")
    assert len(set(picks)) == 10 and set(picks) >= {0, 1, 2}   # the informative rows come first


def test_pick_random():
    a = bf.pick_random(100, 10, seed=1)
    assert a == bf.pick_random(100, 10, seed=1) and a != bf.pick_random(100, 10, seed=2)
    assert len(set(a)) == 10 and len(bf.pick_random(5, 10, 0)) == 5
