"""Batched BADGE gradient embeddings for spaCy NER and GPU k-means++ seeding.

``al_strategies.BadgeSampler.gradient_embedding`` backprops one title at a time
in Python; over a ~440k pool, every round, for every BADGE run, that is the
dominant cost. The gradient does not need backprop: the NER transition system
is a sequence of *states*, each scored by a linear "final scoring layer", and

    d loss / d W  =  sum over the title's decoding steps t of  d_t  (x)  h_t

with ``d_t`` the loss gradient w.r.t. that step's action scores (what
``Parser.get_batch_loss`` returns; it is per state, unnormalised) and ``h_t`` the
input of the scoring layer at that step. So a whole batch of titles is walked
step by step together, ``d_t`` and ``h_t`` are captured, and each title's
embedding is accumulated from its own states only. Equivalence with
``BadgeSampler.gradient_embedding`` is tested (``tests/test_badge_fast.py``).

BADGE layer per backbone (design spec 5.2 item 11, plan decision D3):

``use_upper = true`` (the spaCy CNN)
    the ``upper`` Linear, ``W`` of shape (nO, hidden_width); h_t is the hidden
    state vector (post-maxout). Embedding dim = nO * hidden_width.
``use_upper = false`` (``configs/transformer_ner.cfg``)
    there is no ``upper``, so ``ner.model.layers[-1]`` is a ``noop``. The final
    scoring layer is the ``lower`` PrecomputableAffine,
    ``scores = act(sum_f W[f] . x_{token_f} + b)`` with nF = 3 state-token slots,
    ``x`` = the transformer's vectors after the head's Linear(768 -> hidden_width),
    ``act`` = maxout over nP pieces (relu if nP == 1). Embedding = d loss / d W of
    shape (nF, nO, nP, hidden_width), flattened (21 actions x 2 x 3 x 64 = 8,064
    dims for 5 labels), exact. A slot with no token (id -1) contributes nothing to
    W (spaCy's own backward would add X[-1] there, a thinc quirk that makes the
    gradient depend on the batch, so it is deliberately not reproduced).

The pseudo-label is the model's own greedy prediction, as in ``BadgeSampler``.
Dropout is off everywhere (the step model is run in eval mode through
``ner.model(docs, is_train=False)`` + ``predict``), no weights change and no
gradient buffers are touched.

``kmeanspp_torch`` is Ash et al.'s k-means++ seeding on the GPU, with the same
logic as ``al_strategies.kmeanspp_seeding`` (first point = largest squared norm,
then D^2 sampling) and a seeded generator.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from spacy.training import Example
from spacy.util import filter_spans

logger = logging.getLogger(__name__)

Spans = List[Tuple[int, int, str]]


def _np(a) -> np.ndarray:
    """numpy view of a numpy / cupy array."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


class _Recorder:
    """Stand-in for the step model's ``vec2scores``: remembers its input."""

    def __init__(self, inner):
        self.inner = inner
        self.last: Optional[np.ndarray] = None

    def __call__(self, X, is_train):
        self.last = np.array(_np(X), dtype=np.float32, copy=True)
        return self.inner(X, is_train)


def chunks(seq: Sequence[Any], size: int):
    for i in range(0, len(seq), size):
        yield seq[i: i + size]


def walk_oracle(
    nlp,
    examples: Sequence[Example],
    on_step: Callable[..., None],
    batch_size: int = 256,
    record_upper: bool = False,
) -> None:
    """Walk the gold transition sequences of ``examples`` in batches, in eval mode.

    For every step calls ``on_step(title_idx, d_scores, stepwise, states, h)`` where
    ``title_idx`` (np.ndarray) maps each active state to its position in
    ``examples``, ``d_scores`` is get_batch_loss's raw (n, nO) gradient, ``h`` is the
    recorded input of the ``upper`` layer (None unless ``record_upper``) and
    ``stepwise`` is the spaCy step model (``get_token_ids``, ``tokvecs`` ...).
    Examples the NER moves cannot use (no gold annotation) are skipped.
    """
    ner = nlp.get_pipe("ner")
    for start in range(0, len(examples), batch_size):
        chunk = list(examples[start: start + batch_size])
        # same filter init_gold_batch applies, so state i belongs to chunk[keeps[i]]
        keeps = [i for i, eg in enumerate(chunk) if ner.moves.has_gold(eg)]
        states, golds, _ = ner.moves.init_gold_batch(chunk)
        if not states:
            continue
        assert len(states) == len(keeps)
        stepwise, _ = ner.model([eg.predicted for eg in chunk], is_train=False)
        stepwise.attrs["dropout_rate"] = 0.0
        recorder = None
        if record_upper and stepwise.vec2scores is not None:
            recorder = _Recorder(stepwise.vec2scores)
            stepwise.vec2scores = recorder
        class_mask = np.asarray(stepwise._class_mask, dtype=np.float32)
        active = list(zip(keeps, states, golds))
        try:
            while active:
                idx, sts, gds = zip(*active)
                scores = stepwise.predict(sts)
                scores = np.ascontiguousarray(_np(scores), dtype=np.float32)
                d_scores = ner.get_batch_loss(sts, gds, scores, None)
                on_step(start + np.asarray(idx), d_scores, stepwise, sts, recorder.last if recorder else None)
                ner.transition_states(sts, scores)
                active = [a for a in active if not a[1].is_final()]
        finally:
            stepwise.clear_memory()
    return None


def make_examples(nlp, items: Sequence[Dict[str, Any]]) -> List[Example]:
    """Training examples from Studio-schema items (token-snapped like the trainer)."""
    from ecommerce_ner.trainer import format_example
    out = []
    for it in items:
        ex = format_example(nlp, it["text"], [tuple(e) for e in it.get("entities", [])])
        if ex is not None:
            out.append(ex)
    return out


def ner_oracle_losses(nlp, examples: Sequence[Example], batch_size: int = 256) -> np.ndarray:
    """Per-example NER oracle loss, in eval mode (no dropout, no weight/gradient change).

    The summed per-state ``(d_scores ** 2).sum()`` of ``Parser.get_batch_loss``:
    exactly what ``nlp.update`` accumulates in ``losses["ner"]``, but with all
    dropout off and per title. Examples without gold get NaN.
    """
    out = np.full(len(examples), np.nan, dtype=np.float64)

    def on_step(idx, d_scores, stepwise, states, h):
        np.add.at(out, idx, (d_scores.astype(np.float64) ** 2).sum(axis=1))

    # titles that have gold start at 0 (nan + x would stay nan), so mark them first
    ner = nlp.get_pipe("ner")
    for i, eg in enumerate(examples):
        if ner.moves.has_gold(eg):
            out[i] = 0.0
    walk_oracle(nlp, examples, on_step, batch_size)
    return out


def ner_oracle_loss(nlp, examples: Sequence[Example], batch_size: int = 256) -> float:
    """Mean per-title oracle loss (examples with gold only)."""
    losses = ner_oracle_losses(nlp, examples, batch_size)
    losses = losses[~np.isnan(losses)]
    return float(losses.mean()) if len(losses) else float("nan")


# ---------------------------------------------------------------------------
# Gradient embeddings
# ---------------------------------------------------------------------------


def _pseudo_examples(nlp, texts: Sequence[str], batch_size: int) -> Tuple[List[Optional[Example]], List[Spans]]:
    """(Example per text with the model's greedy prediction as gold, predicted spans); None for empty titles."""
    examples: List[Optional[Example]] = []
    spans_out: List[Spans] = []
    with nlp.select_pipes(enable=["ner"]):
        preds = list(nlp.pipe([str(t) for t in texts], batch_size=batch_size))
    for text, pred in zip(texts, preds):
        if len(pred) == 0:
            examples.append(None)
            spans_out.append([])
            continue
        gold = nlp.make_doc(str(text))
        spans = []
        for ent in pred.ents:
            span = gold.char_span(ent.start_char, ent.end_char, label=ent.label_, alignment_mode="contract")
            if span is not None:
                spans.append(span)
        gold.ents = filter_spans(spans)
        examples.append(Example(nlp.make_doc(str(text)), gold))
        spans_out.append([(e.start_char, e.end_char, e.label_) for e in pred.ents])
    return examples, spans_out


def scoring_layer(nlp) -> Dict[str, Any]:
    """Describe the BADGE layer of the ner pipe (see the module docstring)."""
    ner = nlp.get_pipe("ner")
    model = ner.model
    lower = model.get_ref("lower")
    if model.attrs["has_upper"]:
        upper = model.get_ref("upper")
        return {"kind": "upper", "nO": upper.get_dim("nO"), "nH": upper.get_dim("nI"),
                "dim": upper.get_dim("nO") * upper.get_dim("nI")}
    nF, nO, nP, nI = (lower.get_dim(k) for k in ("nF", "nO", "nP", "nI"))
    return {"kind": "lower", "nF": nF, "nO": nO, "nP": nP, "nI": nI, "dim": nF * nO * nP * nI}


def lower_preactivation(stepwise, lower, ids: np.ndarray, x: np.ndarray, Wflat: np.ndarray) -> np.ndarray:
    """Pre-activation (n, nO, nP) of the ``lower`` layer for the states with token ``ids`` (n, nF):
    ``sum_f W[f] . x[ids_f] + b`` with the learned padding vector for ids < 0 (the maths of
    ``PrecomputableAffine`` + ``precompute_hiddens``)."""
    nF, nO, nP, nI = (lower.get_dim(k) for k in ("nF", "nO", "nP", "nI"))
    b = _np(lower.get_param("b")).reshape(1, nO, nP)
    pad = _np(lower.get_param("pad")).reshape(nF, nO, nP)
    pre = np.zeros((len(ids), nO, nP), dtype=np.float32)
    # contribution of token j through slot f is (x[j] @ W[f].T): only compute the needed rows
    for f in range(nF):
        col = ids[:, f]
        ok = col >= 0
        if ok.any():
            Wf = Wflat[f].reshape(nO * nP, nI)
            pre[ok] += (x[col[ok]] @ Wf.T).reshape(-1, nO, nP)
        if (~ok).any():
            pre[~ok] += pad[f]
    return pre + b


def batched_gradient_embeddings(
    nlp,
    texts: Sequence[str],
    batch_size: int = 256,
    dtype=np.float32,
) -> Tuple[np.ndarray, np.ndarray, List[Spans]]:
    """BADGE gradient embeddings for ``texts`` in batches.

    Returns ``(G [n, dim], pseudo_loss [n], predicted spans per title)``. Titles that
    tokenise to nothing get a zero row, loss 0 and no spans. ``pseudo_loss`` is the
    title's sum of squared d_scores, as ``BadgeSampler.gradient_embedding`` returns.
    """
    layer = scoring_layer(nlp)
    n = len(texts)
    G = np.zeros((n, layer["dim"]), dtype=dtype)
    loss = np.zeros(n, dtype=np.float64)
    spans: List[Spans] = [[] for _ in range(n)]
    ner = nlp.get_pipe("ner")
    lower = ner.model.get_ref("lower")
    Wflat = _np(lower.get_param("W")) if layer["kind"] == "lower" else None
    block = max(batch_size, 4096)   # examples (Docs) are built per block, not for the whole pool at once

    for b0 in range(0, n, block):
        examples, spans_b = _pseudo_examples(nlp, texts[b0: b0 + block], batch_size)
        spans[b0: b0 + len(spans_b)] = spans_b
        keep = [i for i, e in enumerate(examples) if e is not None]
        if not keep:
            continue
        kept = [examples[i] for i in keep]
        pos = b0 + np.asarray(keep)
        for start in range(0, len(kept), batch_size):
            chunk = kept[start: start + batch_size]
            local = np.zeros((len(chunk), layer["dim"]), dtype=np.float32)
            local_loss = np.zeros(len(chunk), dtype=np.float64)

            def on_step(idx, d_scores, stepwise, states, h):
                # idx is relative to ``chunk`` (the only batch walk_oracle sees)
                local_loss[idx] += (d_scores.astype(np.float64) ** 2).sum(axis=1)
                d = d_scores * np.asarray(stepwise._class_mask, dtype=np.float32)   # unseen classes: no gradient
                if layer["kind"] == "upper":
                    # one active state per title per step -> idx are unique, a plain fancy-index add is safe
                    local[idx] += (d[:, :, None] * h[:, None, :]).reshape(len(idx), -1)
                    return
                ids = np.asarray(stepwise.get_token_ids(states))
                x = _np(stepwise.tokvecs).astype(np.float32, copy=False)
                pre = lower_preactivation(stepwise, lower, ids, x, Wflat)
                if layer["nP"] >= 2:
                    mask = np.zeros_like(pre)
                    np.put_along_axis(mask, pre.argmax(axis=2)[:, :, None], 1.0, axis=2)   # maxout: first argmax wins
                else:
                    mask = (pre > 0).astype(np.float32)
                dm = d[:, :, None] * mask                       # (n, nO, nP)
                for f in range(layer["nF"]):
                    col = ids[:, f]
                    ok = col >= 0
                    if not ok.any():
                        continue
                    contrib = dm[ok][:, :, :, None] * x[col[ok]][:, None, None, :]   # (m, nO, nP, nI)
                    view = local[idx[ok]].reshape(-1, layer["nF"], layer["nO"], layer["nP"], layer["nI"])
                    view[:, f] += contrib
                    local[idx[ok]] = view.reshape(len(view), -1)

            walk_oracle(nlp, chunk, on_step, batch_size=len(chunk), record_upper=layer["kind"] == "upper")
            sel = pos[start: start + len(chunk)]
            G[sel] = local.astype(dtype, copy=False)
            loss[sel] = local_loss
    return G, loss, spans


# ---------------------------------------------------------------------------
# k-means++ seeding on the GPU
# ---------------------------------------------------------------------------


def _torch():
    import torch
    return torch


def default_device() -> str:
    torch = _torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def kmeanspp_torch(
    X,
    k: int,
    seed: int,
    device: Optional[str] = None,
    chunk: int = 4096,
) -> List[int]:
    """k-means++ seeding (Ash et al. 2020) on ``device`` (CUDA when available).

    Same logic as ``al_strategies.kmeanspp_seeding``: the first index is the
    row with the largest squared norm, each next one is drawn with probability
    proportional to its squared distance to the nearest chosen row. ``X`` is a
    numpy array or torch tensor (any float dtype, kept as given on the device;
    distances are computed in float32 in row chunks so fp16 storage works).
    The draw uses a ``torch.Generator`` seeded with ``seed`` (deterministic on
    one device, not the numpy stream). Returns ``min(k, n)`` unique indices;
    if all remaining points coincide with a centre the rest is filled with a
    seeded permutation of the unchosen indices.

    ``chunk`` bounds the float32 temporaries (one ``chunk x d`` block per pass, squared in place): the
    transformer pool is ~7 GB of fp16 on an 11 GB 2080 Ti, and chunk 16384 with out-of-place ops (three
    528 MB blocks) ran out of memory (ada job 27370). Picks do not depend on it.
    """
    torch = _torch()
    device = device or default_device()
    Xt = X if isinstance(X, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(X))
    Xt = Xt.to(device)
    n = Xt.shape[0]
    k = min(int(k), n)
    if k <= 0:
        return []
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    def sqdist_to(row: "torch.Tensor") -> "torch.Tensor":
        out = torch.empty(n, dtype=torch.float32, device=device)
        r = row.float()
        for lo in range(0, n, chunk):
            diff = Xt[lo: lo + chunk].to(torch.float32, copy=True).sub_(r)   # copy: never write into Xt
            out[lo: lo + chunk] = diff.mul_(diff).sum(dim=1)
        return out

    norms = torch.empty(n, dtype=torch.float32, device=device)
    for lo in range(0, n, chunk):
        blk = Xt[lo: lo + chunk].to(torch.float32, copy=True)
        norms[lo: lo + chunk] = blk.mul_(blk).sum(dim=1)
    first = int(torch.argmax(norms))
    chosen = [first]
    d2 = sqdist_to(Xt[first])
    d2[first] = 0.0
    taken = torch.zeros(n, dtype=torch.bool, device=device)
    taken[first] = True
    while len(chosen) < k:
        w = d2.double()
        total = float(w.sum())
        if total <= 1e-12:
            rest = torch.nonzero(~taken).flatten().cpu().numpy()
            order = torch.randperm(len(rest), generator=torch.Generator().manual_seed(int(seed))).numpy()
            chosen.extend(int(i) for i in rest[order][: k - len(chosen)])
            break
        cdf = torch.cumsum(w, dim=0)
        u = torch.rand(1, generator=gen, device=device, dtype=torch.float64) * total
        nxt = int(torch.searchsorted(cdf, u).clamp_(max=n - 1))
        if taken[nxt]:      # u landed on a zero-weight cell by rounding: take the heaviest unchosen
            nxt = int(torch.argmax(torch.where(taken, torch.zeros_like(d2), d2)))
        chosen.append(nxt)
        taken[nxt] = True
        d2 = torch.minimum(d2, sqdist_to(Xt[nxt]))
        d2[nxt] = 0.0
    return chosen


def pick_badge(G, k: int, seed: int, device: Optional[str] = None) -> List[int]:
    """BADGE selection: k-means++ seeding on the full gradient embeddings ``G``."""
    return kmeanspp_torch(G, k, seed, device=device)


def pick_random(n: int, k: int, seed: int) -> List[int]:
    """Uniform random pick of ``min(k, n)`` distinct indices of ``range(n)``."""
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.permutation(n)[: min(k, n)]]
