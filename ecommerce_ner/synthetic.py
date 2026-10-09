"""LLM synthetic edge-case generator aimed at rare labels.

Generates product titles *with* entity annotations (mention strings aligned to
char offsets), conditioned on a few real in-domain examples, then:

1. **validates** each item (:func:`validate_synthetic_item`): length sanity, no
   control characters, known labels, every mention aligns exactly (case
   sensitive) in the generated text, no overlaps, target labels present;
2. optionally **judges** it with :class:`~ecommerce_ner.judge.LLMJudge`
   (``judge_mode="reject"`` drops anything the Judge disputes, ``"correct"``
   keeps the Judge-corrected spans);
3. **dedupes** it against the batch so far and a reference corpus of real texts
   (normalised-text exact match + char-3-gram Jaccard near-duplicates, see
   :class:`NearDuplicateIndex`). Pass dev/test texts in the reference corpus so
   no synthetic item is a near-copy of an evaluation title;
4. tags **provenance** on every item: ``source="synthetic"`` and a
   ``provenance`` dict (generator model, prompt hash, target labels, created_at,
   round, seed-example ASINs, judge_verified).

Output items follow the annotation schema (``parent_asin, text, brand_hint,
category, entities, action``). Synthetic data is for training only; use
:func:`ecommerce_ner.curation.assert_no_synthetic` on evaluation sets.
"""

import hashlib
import json
import logging
import random
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ecommerce_ner.llm_client import LLMClient, LLMError
from ecommerce_ner.llm_guidelines import (
    CODE_TO_LABEL, CODES, LABELS, Span, align_mentions, clean_meta, label_definitions, messages_hash,
    normalize_label, to_span_tuples,
)

logger = logging.getLogger(__name__)

GENERATOR_VERSION = "synthetic-v1"

SYNTH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "brand": {"type": "string"},
                    "category": {"type": "string"},
                    "e": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "t": {"type": "string", "minLength": 1},
                                "l": {"type": "string", "enum": list(CODE_TO_LABEL)},
                            },
                            "required": ["t", "l"],
                        },
                    },
                },
                "required": ["title", "e"],
            },
        }
    },
    "required": ["items"],
}

SYNTH_INSTRUCTIONS = """You write realistic, diverse Amazon product titles (mostly phone accessories and electronics) together with their gold named-entity annotations, to train an NER model on cases it rarely sees.

Requirements for every title:
- It must read like a real Amazon listing title (typical length 60-200 characters, keyword-heavy style, realistic brands, device models, materials, colors).
- It MUST contain at least one mention of each TARGET label, preferably several and in varied, tricky forms (abbreviations, slash/comma lists, unusual word order, less common values).
- Do not copy the example titles; vary brands, devices, product kinds and structure. Every title in your answer must be different.
- Annotate EVERY entity in the title (not only the target labels) exactly per the guidelines below. Copy each mention exactly as it appears in your title, in reading order; repeated strings are listed once per occurrence.

LABELLING GUIDELINES:
"""

SYNTH_FORMAT = """
Answer with JSON only, label codes BRAND, TYPE (=PRODUCT_TYPE), DEVICE (=COMPATIBLE_DEVICE), MATERIAL, ATTR (=COLOR_ATTR):
{"items": [{"title": "<title>", "brand": "<seller brand>", "category": "<Amazon main category>", "e": [{"t": "<exact mention>", "l": "<code>"}, ...]}, ...]}"""


# --------------------------------------------------------------------------- dedupe


def normalize_text(text: str) -> str:
    """Casefold, strip accents, collapse every non-alphanumeric run to one space."""
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).casefold()
    return re.sub(r"[^0-9a-z]+", " ", t).strip()


def char_ngrams(text: str, n: int = 3) -> set:
    t = f" {normalize_text(text)} "
    return {t[i:i + n] for i in range(max(len(t) - n + 1, 1))}


def jaccard(a: str, b: str, n: int = 3) -> float:
    sa, sb = char_ngrams(a, n), char_ngrams(b, n)
    return len(sa & sb) / len(sa | sb) if sa or sb else 1.0


class NearDuplicateIndex:
    """Exact (normalised) + char-n-gram Jaccard near-duplicate index.

    Uses a hashed sparse binary n-gram matrix so a query against ~100k reference
    titles is one sparse mat-vec. ``max_similarity`` returns the best Jaccard
    and the matching text.
    """

    def __init__(self, texts: Iterable[str] = (), n: int = 3, n_features: int = 2 ** 20):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.n = n
        self._vec = HashingVectorizer(analyzer="char", ngram_range=(n, n), binary=True, norm=None,
                                      alternate_sign=False, n_features=n_features, lowercase=False)
        self.texts: List[str] = []
        self._exact: Dict[str, int] = {}
        self._blocks: list = []
        self._pending: List[str] = []
        self._matrix = None
        self._by_feature = None
        self._sizes = np.zeros(0)
        self.add(texts)

    def __len__(self) -> int:
        return len(self.texts)

    def _prep(self, text: str) -> str:
        return f" {normalize_text(text)} "

    def add(self, texts: Iterable[str]) -> None:
        for t in texts:
            if not t:
                continue
            key = normalize_text(t)
            self._exact.setdefault(key, len(self.texts))
            self.texts.append(t)
            self._pending.append(self._prep(t))

    def _flush(self) -> None:
        if not self._pending:
            return
        import scipy.sparse as sp

        block = self._vec.transform(self._pending).tocsr()
        block.data[:] = 1.0
        self._blocks.append(block)
        self._pending = []
        self._matrix = sp.vstack(self._blocks).tocsr() if len(self._blocks) > 1 else self._blocks[0]
        self._blocks = [self._matrix]
        self._sizes = np.asarray(self._matrix.sum(axis=1)).ravel()
        self._by_feature = self._matrix.T.tocsr()  # posting lists: feature -> documents

    def contains_exact(self, text: str) -> bool:
        return normalize_text(text) in self._exact

    def max_similarity(self, text: str) -> Tuple[float, Optional[str]]:
        key = normalize_text(text)
        if key in self._exact:
            return 1.0, self.texts[self._exact[key]]
        self._flush()
        if self._matrix is None or self._matrix.shape[0] == 0:
            return 0.0, None
        q = self._vec.transform([self._prep(text)]).tocsr()
        q.data[:] = 1.0
        inter = np.asarray(self._by_feature[q.indices].sum(axis=0)).ravel()
        union = self._sizes + q.sum() - inter
        sims = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)
        j = int(np.argmax(sims))
        return float(sims[j]), self.texts[j]


# --------------------------------------------------------------------------- validation


_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def validate_synthetic_item(text: str, mentions: Sequence[Mapping[str, Any]], *,
                            target_labels: Sequence[str] = (), min_len: int = 15, max_len: int = 300,
                            min_entities: int = 1, nlp: Any = None) -> Tuple[Optional[List[Span]], Optional[str]]:
    """Validate one generated item. Returns ``(spans, None)`` or ``(None, reason)``.

    Reasons: ``empty_text``, ``untrimmed_whitespace``, ``too_short``, ``too_long``, ``control_chars``,
    ``bad_label``, ``unaligned_mention``, ``too_few_entities``,
    ``missing_target_label``, ``token_misaligned`` (only if ``nlp`` is given:
    a span does not fall on spaCy token boundaries).
    """
    if not isinstance(text, str) or not text.strip():
        return None, "empty_text"
    if text != text.strip() or "  " in text:
        return None, "untrimmed_whitespace"
    if len(text) < min_len:
        return None, "too_short"
    if len(text) > max_len:
        return None, "too_long"
    if _CONTROL_RE.search(text):
        return None, "control_chars"
    norm: List[Dict[str, Any]] = []
    for m in mentions:
        lab = normalize_label(m.get("l", m.get("label")))
        t = m.get("t", m.get("text"))
        if lab is None or lab not in LABELS or not isinstance(t, str):
            return None, "bad_label"
        norm.append({"text": t, "label": lab})
    # Strict: exact, case-sensitive, no edge stripping -- the generator wrote the title itself.
    spans, unaligned = align_mentions(text, norm, case_insensitive=False, strip_edges=False)
    if unaligned:
        return None, "unaligned_mention"
    if any(text[s:e] != text[s:e].strip() for s, e, _ in spans):
        return None, "unaligned_mention"
    if len(spans) < min_entities:
        return None, "too_few_entities"
    present = {lab for _, _, lab in spans}
    if any(t not in present for t in target_labels):
        return None, "missing_target_label"
    if nlp is not None:
        doc = nlp.make_doc(text)
        if any(doc.char_span(s, e) is None for s, e, _ in spans):
            return None, "token_misaligned"
    return spans, None


# --------------------------------------------------------------------------- generator


def rare_labels(items: Iterable[Mapping[str, Any]], k: int = 2, labels: Sequence[str] = LABELS) -> List[str]:
    """The ``k`` least frequent labels in an annotated corpus (ties by label order)."""
    counts = Counter({lab: 0 for lab in labels})
    for it in items:
        for _, _, lab in to_span_tuples(it.get("entities")):
            if lab in counts:
                counts[lab] += 1
    return [lab for lab, _ in sorted(counts.items(), key=lambda kv: (kv[1], list(labels).index(kv[0])))[:k]]


@dataclass
class SyntheticBatch:
    items: List[Dict[str, Any]] = field(default_factory=list)
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    usage: Dict[str, Any] = field(default_factory=dict)


class SyntheticGenerator:
    """Generate validated, deduplicated, provenance-tagged synthetic titles.

    Args:
        client: LLM client.
        reference_texts: real titles to dedupe against (train + dev + test titles:
            this also keeps synthetic data from near-copying evaluation items).
        judge: optional :class:`~ecommerce_ner.judge.LLMJudge` validator.
        judge_mode: ``"reject"`` (drop items the Judge disputes) or ``"correct"``
            (keep the Judge-corrected spans, re-checking target labels).
        near_dup_threshold: char-3-gram Jaccard at or above which an item is a duplicate.
        n_examples: real examples shown per request.
        items_per_request: titles requested per LLM call.
        temperature: sampling temperature (diversity).
        nlp: optional spaCy pipeline for token-boundary validation.
        seed: RNG seed for example selection.
    """

    def __init__(self, client: LLMClient, *, reference_texts: Iterable[str] = (), judge: Any = None,
                 judge_mode: str = "reject", near_dup_threshold: float = 0.8, n_examples: int = 4,
                 items_per_request: int = 8, temperature: float = 0.9, max_tokens: int = 2048,
                 min_len: int = 15, max_len: int = 300, min_entities: int = 2, nlp: Any = None,
                 seed: int = 42):
        if judge_mode not in ("reject", "correct"):
            raise ValueError("judge_mode must be 'reject' or 'correct'")
        self.client = client
        self.reference = NearDuplicateIndex(reference_texts)
        self.judge = judge
        self.judge_mode = judge_mode
        self.near_dup_threshold = near_dup_threshold
        self.n_examples = n_examples
        self.items_per_request = items_per_request
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.min_len = min_len
        self.max_len = max_len
        self.min_entities = min_entities
        self.nlp = nlp
        self.rng = random.Random(seed)

    @property
    def system_prompt(self) -> str:
        return SYNTH_INSTRUCTIONS + label_definitions() + "\n" + SYNTH_FORMAT

    def select_examples(self, examples: Sequence[Mapping[str, Any]], target_labels: Sequence[str]
                        ) -> List[Mapping[str, Any]]:
        """Pick ``n_examples`` real items, preferring those containing target labels."""
        with_target = [e for e in examples
                       if {lab for *_, lab in to_span_tuples(e.get("entities"))} & set(target_labels)]
        pool = with_target if len(with_target) >= self.n_examples else list(examples)
        return self.rng.sample(list(pool), min(self.n_examples, len(pool)))

    def build_messages(self, target_labels: Sequence[str], examples: Sequence[Mapping[str, Any]],
                       n_items: int, category: Optional[str] = None) -> List[Dict[str, str]]:
        lines = ["Real in-domain examples (title and gold annotation):"]
        for ex in examples:
            text = ex["text"]
            ents = [{"t": text[s:e], "l": CODES.get(lab, lab)} for s, e, lab in to_span_tuples(ex.get("entities"))]
            lines.append(json.dumps({"title": text, "brand": clean_meta(ex.get("brand_hint")),
                                     "category": clean_meta(ex.get("category")), "e": ents},
                                    ensure_ascii=False, separators=(",", ":")))
        codes = ", ".join(f"{CODES[t]} (={t})" for t in target_labels)
        lines.append("")
        lines.append(f"Write {n_items} NEW titles. TARGET labels: {codes}.")
        if category:
            lines.append(f"Category: {category}.")
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": "\n".join(lines)}]

    def _provenance(self, target_labels: Sequence[str], prompt_hash: str, round_no: int,
                    examples: Sequence[Mapping[str, Any]], model: Optional[str]) -> Dict[str, Any]:
        return {
            "generator": GENERATOR_VERSION,
            "generator_model": model or getattr(self.client, "model", None),
            "prompt_hash": prompt_hash,
            "target_labels": list(target_labels),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "round": round_no,
            "seed_example_asins": [e.get("parent_asin") for e in examples],
            "temperature": self.temperature,
            "judge_verified": None,
        }

    def generate(self, target_labels: Sequence[str], n_items: int, examples: Sequence[Mapping[str, Any]], *,
                 category: Optional[str] = None, max_requests: Optional[int] = None) -> SyntheticBatch:
        """Request batches until ``n_items`` accepted items or ``max_requests`` calls
        (default ``3 * ceil(n_items / items_per_request)``)."""
        targets = [normalize_label(t) or t for t in target_labels]
        bad = [t for t in targets if t not in LABELS]
        if bad:
            raise ValueError(f"unknown target labels: {bad}")
        if not examples:
            raise ValueError("need at least one real in-domain example")
        per_req = max(1, self.items_per_request)
        max_requests = max_requests or 3 * -(-n_items // per_req)
        start_usage = self.client.usage.snapshot()
        batch_index = NearDuplicateIndex()
        out = SyntheticBatch()
        reasons: Counter = Counter()
        n_raw = n_requests = n_failed = 0

        while len(out.items) < n_items and n_requests < max_requests:
            n_requests += 1
            shots = self.select_examples(examples, targets)
            want = min(per_req, n_items - len(out.items))
            messages = self.build_messages(targets, shots, want, category)
            phash = messages_hash(messages, {"t": self.temperature, "v": GENERATOR_VERSION})
            try:
                resp = self.client.complete_json(messages, SYNTH_SCHEMA, max_tokens=self.max_tokens,
                                                 temperature=self.temperature, schema_name="synthetic")
            except LLMError as e:
                n_failed += 1
                logger.warning("synthetic generation call failed: %s", e)
                continue
            for raw in resp.data.get("items") or []:
                if len(out.items) >= n_items:
                    break
                n_raw += 1
                item, reason = self._process(raw, targets, shots, phash, n_requests, resp.model, batch_index)
                if item is None:
                    reasons[reason] += 1
                    out.rejected.append({"raw": raw, "reason": reason})
                else:
                    out.items.append(item)
                    batch_index.add([item["text"]])

        out.usage = self.client.usage.since(start_usage).to_dict()
        out.stats = {
            "requested": n_items, "accepted": len(out.items), "raw_generated": n_raw,
            "requests": n_requests, "failed_requests": n_failed, "rejected": dict(reasons),
            "acceptance_rate": round(len(out.items) / n_raw, 4) if n_raw else 0.0,
            "target_labels": targets,
            "label_counts": dict(Counter(lab for it in out.items for *_, lab in it["entities"])),
        }
        return out

    def _process(self, raw: Mapping[str, Any], targets: Sequence[str], shots: Sequence[Mapping[str, Any]],
                 phash: str, round_no: int, model: Optional[str], batch_index: NearDuplicateIndex
                 ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not isinstance(raw, Mapping):
            return None, "malformed"
        text = raw.get("title")
        spans, reason = validate_synthetic_item(
            text, raw.get("e") or [], target_labels=targets, min_len=self.min_len, max_len=self.max_len,
            min_entities=self.min_entities, nlp=self.nlp)
        if spans is None:
            return None, reason
        sim_batch, _ = batch_index.max_similarity(text)
        if sim_batch >= self.near_dup_threshold:
            return None, "duplicate_in_batch"
        sim_ref, _ = self.reference.max_similarity(text)
        if sim_ref >= self.near_dup_threshold:
            return None, "duplicate_of_reference"

        prov = self._provenance(targets, phash, round_no, shots, model)
        prov["max_similarity_to_reference"] = round(sim_ref, 4)
        entities = [[s, e, lab] for s, e, lab in spans]
        brand, category = clean_meta(raw.get("brand")), clean_meta(raw.get("category"))
        if self.judge is not None:
            res = self.judge.judge(text, entities, brand_hint=brand, category=category)
            if not res.ok:
                return None, "judge_error"
            prov["judge_verified"] = res.agrees
            prov["judge_model"] = res.model
            if not res.agrees:
                if self.judge_mode == "reject":
                    return None, "judge_rejected"
                entities = res.corrected_entities()
                prov["judge_corrected"] = True
                if any(t not in {e[2] for e in entities} for t in targets) or len(entities) < self.min_entities:
                    return None, "judge_rejected"
        asin = "SYN-" + hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()[:12].upper()
        return {
            "parent_asin": asin,
            "text": text,
            "brand_hint": brand,
            "category": category,
            "entities": entities,
            "action": "synthetic",
            "source": "synthetic",
            "provenance": prov,
            "timestamp": time.time(),
        }, None


__all__ = [
    "GENERATOR_VERSION", "SYNTH_SCHEMA", "SyntheticGenerator", "SyntheticBatch", "NearDuplicateIndex",
    "validate_synthetic_item", "normalize_text", "char_ngrams", "jaccard", "rare_labels",
]
