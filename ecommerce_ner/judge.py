"""LLM Judge: structured per-span verification of NER extractions.

The Judge sees the product title, the NER model's candidate entities and
catalog context (seller-brand metadata, category, optional features/description
snippet) and returns, for every candidate, one verdict from :data:`VERDICTS`:

``correct``         span and label are right per the guidelines
``wrong_label``     right span, wrong label (``suggested_label`` given)
``wrong_boundary``  entity is real but the span is too long/short
                    (``suggested_text`` aligned back to char offsets; may also change the label)
``not_entity``      nothing there should be labelled (hallucination / generic word)

plus the entities the NER model missed (mention strings aligned to char offsets
without overlapping the kept spans). Parsing failures yield ``unjudged``.

Leakage rule: the Judge only ever receives NER *predictions*; dict inputs to
:meth:`LLMJudge.judge_batch` must use the key ``predictions`` (a bare
``entities`` key, i.e. a gold/annotation record, is rejected).

The label definitions are the ones the gold data was annotated with
(``scripts/llm_gold/annotate.py`` GUIDELINES, via :mod:`ecommerce_ner.llm_guidelines`).
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ecommerce_ner.llm_client import LLMClient, LLMError
from ecommerce_ner.llm_guidelines import (
    CODE_TO_LABEL, CODES, EDGE_STRIP, LABELS, Span, align_mentions, catalog_context, clean_meta, find_nearest,
    label_definitions, normalize_label, spans_overlap, to_span_tuples,
)

logger = logging.getLogger(__name__)

CORRECT = "correct"
WRONG_LABEL = "wrong_label"
WRONG_BOUNDARY = "wrong_boundary"
NOT_ENTITY = "not_entity"
UNJUDGED = "unjudged"
VERDICTS = (CORRECT, WRONG_LABEL, WRONG_BOUNDARY, NOT_ENTITY)

_VERDICT_SYNONYMS = {
    "ok": CORRECT, "valid": CORRECT, "right": CORRECT, "true": CORRECT,
    "label": WRONG_LABEL, "wrong_type": WRONG_LABEL, "mislabeled": WRONG_LABEL, "mislabelled": WRONG_LABEL,
    "boundary": WRONG_BOUNDARY, "wrong_span": WRONG_BOUNDARY, "span": WRONG_BOUNDARY,
    "not_an_entity": NOT_ENTITY, "hallucination": NOT_ENTITY, "spurious": NOT_ENTITY, "false": NOT_ENTITY,
    "none": NOT_ENTITY, "no_entity": NOT_ENTITY,
}

JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "v": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "v": {"type": "string", "enum": list(VERDICTS)},
                    "l": {"type": "string", "enum": list(CODE_TO_LABEL)},
                    "t": {"type": "string"},
                    "r": {"type": "string"},
                },
                "required": ["i", "v"],
            },
        },
        "m": {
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
    "required": ["v", "m"],
}

JUDGE_INSTRUCTIONS = """You are a meticulous quality reviewer for a named-entity recognizer that labels Amazon product titles (mostly phone accessories and electronics). The recognizer's candidate entities for one title are listed below. Check EVERY candidate against the title text, the labelling guidelines and the catalog context, and list any entity the recognizer missed.

Verdict per candidate:
- correct: the exact span and its label are right under the guidelines.
- wrong_label: the span is right but the label is wrong -> give the right label in "l".
- wrong_boundary: there is an entity here but the span is too long or too short -> give the corrected exact text in "t" (and "l" if the label also changes). Splitting is not allowed: pick the single span the guidelines would label and report the rest as missing.
- not_entity: nothing in this span should be labelled at all (hallucination, generic or marketing word, quantity, spec, model number, product-line name).

Catalog context helps disambiguate (e.g. whether a word is the seller brand) but only the TITLE is annotated; never report a missing entity that is not literally in the title. Missing entities ("m") must be copied exactly from the title, must not overlap the candidates you keep, and must follow the guidelines. Keep each rationale ("r") under 15 words.

LABELLING GUIDELINES (the gold standard):
"""

OUTPUT_FORMAT = """
Answer with JSON only, using the short label codes BRAND, TYPE (=PRODUCT_TYPE), DEVICE (=COMPATIBLE_DEVICE), MATERIAL, ATTR (=COLOR_ATTR):
{"v": [{"i": <candidate number>, "v": "correct|wrong_label|wrong_boundary|not_entity", "l": "<code, if changed>", "t": "<corrected exact text, if wrong_boundary>", "r": "<short rationale>"}, ...], "m": [{"t": "<exact text of a missed entity>", "l": "<code>"}, ...]}
Give exactly one verdict for every candidate number, in order."""

# Hand-written demonstrations on titles from the gold few-shot set:
# (title, brand, category, candidates [(text, label)], verdicts [(verdict, label, text, rationale)], missing).
JUDGE_FEW_SHOT: List[Tuple[str, str, str, List[Tuple[str, str]], List[Tuple[str, Optional[str], Optional[str], str]],
                           List[Tuple[str, str]]]] = [
    (
        "JETech Slim Fit Case for Google Pixel 8, Thin Phone Cover with Magnetic Ring Kickstand, "
        "Soft Protective Design (Dark Green)",
        "JETech", "Cell Phones & Accessories",
        [("JETech", "BRAND"), ("Slim Fit Case", "PRODUCT_TYPE"), ("Google Pixel 8", "COMPATIBLE_DEVICE"),
         ("Phone Cover", "PRODUCT_TYPE"), ("Magnetic Ring Kickstand", "PRODUCT_TYPE"),
         ("Protective", "COLOR_ATTR"), ("Dark Green", "MATERIAL")],
        [(CORRECT, None, None, "seller brand"),
         (WRONG_BOUNDARY, None, "Case", "Slim is ATTR, Fit is not part of the type"),
         (CORRECT, None, None, "device with maker attached"),
         (CORRECT, None, None, "generic Phone stays in the type"),
         (WRONG_BOUNDARY, None, "Ring Kickstand", "drop the non-type modifier Magnetic"),
         (NOT_ENTITY, None, None, "generic marketing word"),
         (WRONG_LABEL, "COLOR_ATTR", None, "a color, not a material")],
        [("Slim", "COLOR_ATTR"), ("Thin", "COLOR_ATTR")],
    ),
    (
        "Supershieldz (3 Pack) Designed for Samsung Galaxy S23 Ultra Tempered Glass Screen Protector, "
        "Anti Scratch, Bubble Free",
        "Supershieldz", "Cell Phones & Accessories",
        [("Supershieldz", "BRAND"), ("Samsung Galaxy S23", "COMPATIBLE_DEVICE"),
         ("Tempered Glass Screen Protector", "PRODUCT_TYPE"), ("Bubble Free", "COLOR_ATTR")],
        [(CORRECT, None, None, "seller brand"),
         (WRONG_BOUNDARY, None, "Samsung Galaxy S23 Ultra", "Ultra is part of the model name"),
         (WRONG_BOUNDARY, None, "Screen Protector", "Tempered Glass is the MATERIAL"),
         (NOT_ENTITY, None, None, "marketing phrase, not labelled")],
        [("Tempered Glass", "MATERIAL"), ("Anti Scratch", "COLOR_ATTR")],
    ),
    (
        "Anker 737 Power Bank 24000mAh Portable Charger",
        "Anker", "All Electronics",
        [("Anker", "BRAND"), ("Power Bank", "PRODUCT_TYPE"), ("Portable Charger", "PRODUCT_TYPE")],
        [(CORRECT, None, None, "seller brand"), (CORRECT, None, None, "product kind"),
         (CORRECT, None, None, "product kind")],
        [],
    ),
    (
        "Pelican Ambassador Case for iPhone 13 (Clear/White with Rose Gold Button) - Spigen NeoFlex "
        "Screen Protector Included",
        "Pelican", "Cell Phones & Accessories",
        [("Pelican", "BRAND"), ("Ambassador", "BRAND"), ("Case", "PRODUCT_TYPE"), ("iPhone 13", "COMPATIBLE_DEVICE"),
         ("Clear", "COLOR_ATTR"), ("White", "COLOR_ATTR"), ("Rose Gold", "COLOR_ATTR"),
         ("Spigen", "COMPATIBLE_DEVICE"), ("Screen Protector", "PRODUCT_TYPE")],
        [(CORRECT, None, None, "seller brand"), (NOT_ENTITY, None, None, "product-line name, never labelled"),
         (CORRECT, None, None, "product kind"), (CORRECT, None, None, "device model"),
         (CORRECT, None, None, "transparency"), (CORRECT, None, None, "color"), (CORRECT, None, None, "color"),
         (WRONG_LABEL, "BRAND", None, "third-party brand, not a device"), (CORRECT, None, None, "bundled part")],
        [],
    ),
]


# --------------------------------------------------------------------------- data classes


@dataclass
class SpanVerdict:
    """The Judge's verdict on one NER candidate (offsets are the NER span's)."""

    index: int
    start: int
    end: int
    label: str
    text: str
    verdict: str = UNJUDGED
    suggested_label: Optional[str] = None
    suggested_text: Optional[str] = None
    suggested_start: Optional[int] = None
    suggested_end: Optional[int] = None
    rationale: str = ""
    score: Optional[float] = None  # the NER confidence passed in, if any

    @property
    def flagged(self) -> bool:
        """True when the Judge disputes the span (any verdict other than correct / unjudged)."""
        return self.verdict in (WRONG_LABEL, WRONG_BOUNDARY, NOT_ENTITY)

    @property
    def span(self) -> Span:
        return (self.start, self.end, self.label)

    def corrected_span(self) -> Optional[Span]:
        """The span the Judge would keep: original for correct/unjudged, fixed for
        wrong_label/wrong_boundary (None if the fix could not be aligned), None for not_entity."""
        if self.verdict in (CORRECT, UNJUDGED):
            return self.span
        if self.verdict == WRONG_LABEL:
            return (self.start, self.end, self.suggested_label) if self.suggested_label else None
        if self.verdict == WRONG_BOUNDARY:
            if self.suggested_start is None or self.suggested_end is None:
                return None
            return (self.suggested_start, self.suggested_end, self.suggested_label or self.label)
        return None


@dataclass
class MissingEntity:
    start: int
    end: int
    label: str
    text: str

    @property
    def span(self) -> Span:
        return (self.start, self.end, self.label)


@dataclass
class JudgeResult:
    text: str
    verdicts: List[SpanVerdict] = field(default_factory=list)
    missing: List[MissingEntity] = field(default_factory=list)
    unaligned_missing: List[Dict[str, Any]] = field(default_factory=list)
    parent_asin: Optional[str] = None
    model: Optional[str] = None
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    raw: Optional[Dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def agrees(self) -> bool:
        """Judge fully agrees with the NER output: call succeeded, every span
        ``correct`` and no (aligned) missing entity. Unjudged spans => False."""
        return self.ok and not self.missing and all(v.verdict == CORRECT for v in self.verdicts)

    @property
    def flagged(self) -> List[SpanVerdict]:
        return [v for v in self.verdicts if v.flagged]

    @property
    def n_unjudged(self) -> int:
        return sum(v.verdict == UNJUDGED for v in self.verdicts)

    def verdict_for(self, start: int, end: int, label: Optional[str] = None) -> Optional[SpanVerdict]:
        for v in self.verdicts:
            if v.start == start and v.end == end and (label is None or v.label == label):
                return v
        return None

    def corrected_entities(self, include_missing: bool = True) -> List[List[Any]]:
        """NER spans with the Judge's fixes applied, as ``[[start, end, label], ...]``.

        Priority on overlap: spans kept as-is (correct/unjudged) > label/boundary
        fixes > missing entities; not_entity spans are dropped.
        """
        kept: List[Span] = [v.span for v in self.verdicts if v.verdict in (CORRECT, UNJUDGED)]
        fixes = [v.corrected_span() for v in self.verdicts if v.verdict in (WRONG_LABEL, WRONG_BOUNDARY)]
        extra = [m.span for m in self.missing] if include_missing else []
        out: List[Span] = []
        for sp in kept + [f for f in fixes if f] + extra:
            if sp in out or any(spans_overlap(sp[:2], o[:2]) for o in out):
                continue
            out.append(sp)
        return [[s, e, lab] for s, e, lab in sorted(out)]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["agrees"] = self.agrees
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "JudgeResult":
        d = dict(d)
        d.pop("agrees", None)
        d["verdicts"] = [SpanVerdict(**v) for v in d.get("verdicts", [])]
        d["missing"] = [MissingEntity(**m) for m in d.get("missing", [])]
        return cls(**d)


@dataclass
class JudgeInput:
    """One Judge request. ``predictions`` are NER outputs, never gold labels."""

    text: str
    predictions: List[Any]
    brand_hint: Optional[str] = None
    category: Optional[str] = None
    context: Optional[str] = None
    parent_asin: Optional[str] = None

    @classmethod
    def from_record(cls, record: Mapping[str, Any], predictions: Sequence[Any],
                    context_fields: Sequence[str] = ("features_text", "description_text")) -> "JudgeInput":
        """Build from a catalog/annotation record (its own ``entities`` are ignored)."""
        ctx = " | ".join(c for c in (clean_meta(record.get(f)) for f in context_fields) if c)
        return cls(text=record["text"] if "text" in record else record["title"], predictions=list(predictions),
                   brand_hint=record.get("brand_hint", record.get("brand")),
                   category=record.get("category", record.get("main_category")),
                   context=ctx or record.get("context"), parent_asin=record.get("parent_asin"))


# --------------------------------------------------------------------------- the judge


def _candidates(text: str, predictions: Iterable[Any]) -> List[Tuple[int, int, str, Optional[float]]]:
    out = []
    for p in predictions or []:
        score = p.get("score") if isinstance(p, dict) else None
        (s, e, lab), = to_span_tuples([p])
        out.append((s, e, lab, None if score is None else float(score)))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def _normalize_verdict(value: Any) -> str:
    if not isinstance(value, str):
        return UNJUDGED
    v = value.strip().lower().replace("-", "_").replace(" ", "_")
    if v in VERDICTS:
        return v
    return _VERDICT_SYNONYMS.get(v, UNJUDGED)


class LLMJudge:
    """Per-span LLM verification of NER output.

    Args:
        client: any :class:`~ecommerce_ner.llm_client.LLMClient`.
        max_tokens: completion budget per title.
        few_shot: prepend the :data:`JUDGE_FEW_SHOT` demonstrations (cacheable prefix).
        include_rationale: ask for a short rationale per verdict (costs tokens).
        max_context_chars: truncation of the features/description snippet.
        window: chars of title context shown around each candidate.
        temperature: sampling temperature (None = client default).
    """

    def __init__(self, client: LLMClient, *, max_tokens: int = 1024, few_shot: bool = True,
                 include_rationale: bool = True, max_context_chars: int = 400, window: int = 24,
                 temperature: Optional[float] = 0.0):
        self.client = client
        self.max_tokens = max_tokens
        self.few_shot = few_shot
        self.include_rationale = include_rationale
        self.max_context_chars = max_context_chars
        self.window = window
        self.temperature = temperature

    # -- prompt

    @property
    def system_prompt(self) -> str:
        fmt = OUTPUT_FORMAT if self.include_rationale else OUTPUT_FORMAT.replace(
            ', "r": "<short rationale>"', "")
        instr = JUDGE_INSTRUCTIONS if self.include_rationale else JUDGE_INSTRUCTIONS.replace(
            ' Keep each rationale ("r") under 15 words.', "")
        return instr + label_definitions() + "\n" + fmt

    def render_request(self, text: str, candidates: Sequence[Tuple[int, int, str, Optional[float]]],
                       brand_hint: Any = None, category: Any = None, context: Any = None) -> str:
        lines = [f"Title: {text}", catalog_context(brand_hint, category, context, self.max_context_chars),
                 "Candidates:"]
        if not candidates:
            lines.append("(none)")
        for i, (s, e, lab, _score) in enumerate(candidates):
            left = text[max(0, s - self.window):s]
            right = text[e:e + self.window]
            lines.append(f'{i}. "{text[s:e]}" -> {CODES.get(lab, lab)}   (...{left}[{text[s:e]}]{right}...)')
        return "\n".join(lines)

    def _demo_messages(self) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        for title, brand, cat, cands, verdicts, missing in JUDGE_FEW_SHOT:
            spans, unaligned = align_mentions(title, [{"text": t, "label": l} for t, l in cands])
            assert not unaligned, unaligned
            # align_mentions sorts; candidates in the demo are already in reading order.
            cand = [(s, e, lab, None) for s, e, lab in spans]
            msgs.append({"role": "user", "content": self.render_request(title, cand, brand, cat)})
            v_out = []
            for i, (verdict, lab, txt, why) in enumerate(verdicts):
                item: Dict[str, Any] = {"i": i, "v": verdict}
                if lab:
                    item["l"] = CODES[lab]
                if txt:
                    item["t"] = txt
                if self.include_rationale:
                    item["r"] = why
                v_out.append(item)
            answer = {"v": v_out, "m": [{"t": t, "l": CODES[l]} for t, l in missing]}
            msgs.append({"role": "assistant",
                         "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))})
        return msgs

    def build_messages(self, text: str, predictions: Sequence[Any], brand_hint: Any = None,
                       category: Any = None, context: Any = None) -> List[Dict[str, str]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        if self.few_shot:
            messages.extend(self._demo_messages())
        messages.append({"role": "user", "content": self.render_request(
            text, _candidates(text, predictions), brand_hint, category, context)})
        return messages

    # -- parsing

    def parse_response(self, text: str, predictions: Sequence[Any], data: Mapping[str, Any],
                       parent_asin: Optional[str] = None) -> JudgeResult:
        cands = _candidates(text, predictions)
        result = JudgeResult(text=text, parent_asin=parent_asin, raw=dict(data))
        by_index: Dict[int, Mapping[str, Any]] = {}
        for item in data.get("v") or []:
            if not isinstance(item, Mapping):
                continue
            try:
                idx = int(item.get("i"))
            except (TypeError, ValueError):
                result.warnings.append(f"verdict without index: {item}")
                continue
            if 0 <= idx < len(cands) and idx not in by_index:
                by_index[idx] = item
            else:
                result.warnings.append(f"ignored verdict for index {idx}")

        for i, (s, e, lab, score) in enumerate(cands):
            sv = SpanVerdict(index=i, start=s, end=e, label=lab, text=text[s:e], score=score)
            item = by_index.get(i)
            if item is None:
                result.warnings.append(f"no verdict for candidate {i}")
                result.verdicts.append(sv)
                continue
            sv.verdict = _normalize_verdict(item.get("v"))
            sv.rationale = str(item.get("r") or "")
            sug_label = normalize_label(item.get("l"))
            sug_text = item.get("t") if isinstance(item.get("t"), str) and item.get("t").strip() else None
            if sv.verdict == UNJUDGED:
                result.warnings.append(f"unknown verdict {item.get('v')!r} for candidate {i}")
            elif sv.verdict in (WRONG_LABEL, WRONG_BOUNDARY):
                text_changed = sug_text is not None and sug_text.strip(EDGE_STRIP) != text[s:e]
                new_span: Optional[Tuple[int, int]] = (s, e)
                if text_changed:
                    new_span = find_nearest(text, sug_text, (s, e))
                    if new_span is None:
                        result.warnings.append(f"suggested text {sug_text!r} not in title (candidate {i})")
                elif sv.verdict == WRONG_BOUNDARY and sug_text is None:
                    new_span = None
                    result.warnings.append(f"wrong_boundary without new text (candidate {i})")
                if sv.verdict == WRONG_LABEL and not text_changed and sug_label is None:
                    # Label disputed but no replacement given: stays flagged, no correction.
                    result.warnings.append(f"wrong_label without a valid label (candidate {i})")
                elif new_span is None:
                    sv.suggested_label = sug_label if sv.verdict == WRONG_LABEL else (sug_label or lab)
                else:
                    new_label = sug_label or lab
                    if new_span == (s, e):  # re-derive the verdict from what actually changed
                        sv.verdict = WRONG_LABEL if new_label != lab else CORRECT
                    else:
                        sv.verdict = WRONG_BOUNDARY
                    if sv.verdict == CORRECT:
                        result.warnings.append(f"no-op correction treated as correct (candidate {i})")
                    else:
                        sv.suggested_label = new_label
                        sv.suggested_start, sv.suggested_end = new_span
                        sv.suggested_text = text[new_span[0]:new_span[1]]
            result.verdicts.append(sv)

        kept = [sp for sp in (v.corrected_span() for v in result.verdicts) if sp]
        mentions, bad = [], []
        for m in data.get("m") or []:
            lab = normalize_label(m.get("l")) if isinstance(m, Mapping) else None
            if lab is None or not isinstance(m.get("t"), str):
                bad.append(dict(m) if isinstance(m, Mapping) else {"value": m})
            else:
                mentions.append({"text": m["t"], "label": lab})
        spans, unaligned = align_mentions(text, mentions, occupied=[sp[:2] for sp in kept])
        result.missing = [MissingEntity(s, e, lab, text[s:e]) for s, e, lab in spans]
        result.unaligned_missing = bad + unaligned
        return result

    # -- calls

    def judge(self, text: str, predictions: Sequence[Any], brand_hint: Any = None, category: Any = None,
              context: Any = None, parent_asin: Optional[str] = None) -> JudgeResult:
        """Judge one title. LLM failures are returned as ``JudgeResult(error=...)``
        with all spans ``unjudged`` (so ``agrees`` is False), never raised."""
        messages = self.build_messages(text, predictions, brand_hint, category, context)
        t0 = time.time()
        try:
            resp = self.client.complete_json(messages, JUDGE_SCHEMA, max_tokens=self.max_tokens,
                                             temperature=self.temperature, schema_name="judge")
        except LLMError as e:
            cands = _candidates(text, predictions)
            logger.warning("Judge call failed for %s: %s", parent_asin or text[:40], e)
            return JudgeResult(
                text=text, parent_asin=parent_asin, model=getattr(self.client, "model", None), error=str(e),
                verdicts=[SpanVerdict(i, s, e_, lab, text[s:e_], score=sc)
                          for i, (s, e_, lab, sc) in enumerate(cands)],
                latency_s=time.time() - t0)
        result = self.parse_response(text, predictions, resp.data, parent_asin)
        result.model = resp.model
        result.prompt_tokens = resp.prompt_tokens
        result.completion_tokens = resp.completion_tokens
        result.latency_s = resp.latency_s or (time.time() - t0)
        if resp.finish_reason == "length":
            result.warnings.append("completion truncated (finish_reason=length)")
        return result

    def judge_input(self, item: Union[JudgeInput, Mapping[str, Any]]) -> JudgeResult:
        if not isinstance(item, JudgeInput):
            if "predictions" not in item:
                raise ValueError("Judge inputs must carry NER output under 'predictions'; "
                                 "the Judge must never see gold 'entities'.")
            item = JudgeInput(text=item["text"], predictions=list(item["predictions"]),
                              brand_hint=item.get("brand_hint"), category=item.get("category"),
                              context=item.get("context"), parent_asin=item.get("parent_asin"))
        return self.judge(item.text, item.predictions, item.brand_hint, item.category, item.context,
                          item.parent_asin)

    def judge_batch(self, items: Sequence[Union[JudgeInput, Mapping[str, Any]]], max_workers: int = 8,
                    progress: Optional[Callable[[int, int], None]] = None) -> List[JudgeResult]:
        """Judge many titles concurrently; results are returned in input order."""
        for it in items:  # validate up-front so a leakage error is raised before any LLM call
            if not isinstance(it, JudgeInput) and "predictions" not in it:
                raise ValueError("Judge inputs must carry NER output under 'predictions'; "
                                 "the Judge must never see gold 'entities'.")
        results: List[Optional[JudgeResult]] = [None] * len(items)
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futures = {pool.submit(self.judge_input, it): i for i, it in enumerate(items)}
            for fut in futures:  # iterate in submission order; progress is approximate
                i = futures[fut]
                results[i] = fut.result()
                done += 1
                if progress:
                    progress(done, len(items))
        return [r for r in results if r is not None]


# --------------------------------------------------------------------------- metrics


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def _error_type(span: Span, gold: set) -> str:
    s, e, lab = span
    if any(g[0] == s and g[1] == e for g in gold):
        return "label"
    if any(spans_overlap((s, e), g[:2]) for g in gold):
        return "boundary"
    return "spurious"


def judge_error_detection_metrics(predictions: Sequence[Iterable[Any]],
                                  judge_results: Sequence[Optional[JudgeResult]],
                                  gold: Sequence[Iterable[Any]], *,
                                  unjudged_as_flagged: bool = False) -> Dict[str, Any]:
    """How well does the Judge catch NER errors, scored against gold.

    All three sequences are aligned per record. A record whose judge result is
    None (e.g. auto-routed by the confidence gate) is excluded from the Judge
    metrics but still counted in the end-to-end ``ner`` / ``after_judge`` F1
    (with NER predictions unchanged).

    Span level (over judged records): an NER span is an *error* if its exact
    ``(start, end, label)`` is not in gold; the Judge *flags* it if its verdict is
    not ``correct`` (``unjudged`` spans are skipped unless ``unjudged_as_flagged``).
    ``detection`` = P/R/F1 of flags as a detector of errors; ``approved_error_rate``
    = share of Judge-approved spans that are wrong (what leaks into the KG via the
    judge route); ``fix_accuracy`` = share of caught errors whose correction is
    right (label/boundary fix equals a gold span; ``not_entity`` is right iff no
    gold span overlaps).

    Missing: gold spans the NER missed vs spans the Judge reported as missing
    (exact match). Record level: record is wrong iff pred set != gold set; flagged
    iff ``not result.agrees``.
    """
    if not (len(predictions) == len(judge_results) == len(gold)):
        raise ValueError("predictions, judge_results and gold must be aligned per record")

    tp = fp = fn = tn = skipped = 0
    by_verdict: Dict[str, Dict[str, int]] = {}
    by_label: Dict[str, Dict[str, int]] = {}
    by_error_type: Dict[str, Dict[str, int]] = {}
    fix_right = fix_total = 0
    miss_tp = miss_suggested = miss_gold = 0
    rec = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    ner_c = {"tp": 0, "fp": 0, "fn": 0}
    post_c = {"tp": 0, "fp": 0, "fn": 0}
    n_judged = n_failed = 0

    for preds, res, gld in zip(predictions, judge_results, gold):
        pset = set(to_span_tuples(preds))
        gset = set(to_span_tuples(gld))
        ner_c["tp"] += len(pset & gset)
        ner_c["fp"] += len(pset - gset)
        ner_c["fn"] += len(gset - pset)
        corrected = pset if res is None else set(to_span_tuples(res.corrected_entities()))
        post_c["tp"] += len(corrected & gset)
        post_c["fp"] += len(corrected - gset)
        post_c["fn"] += len(gset - corrected)
        if res is None:
            continue
        n_judged += 1
        n_failed += not res.ok

        for v in res.verdicts:
            if v.verdict == UNJUDGED and not unjudged_as_flagged:
                skipped += 1
                continue
            is_err = v.span not in gset
            flagged = v.flagged or v.verdict == UNJUDGED
            bv = by_verdict.setdefault(v.verdict, {"n": 0, "ner_error": 0})
            bv["n"] += 1
            bv["ner_error"] += is_err
            bl = by_label.setdefault(v.label, {"errors": 0, "caught": 0, "correct_spans": 0, "false_flags": 0})
            if is_err:
                et = by_error_type.setdefault(_error_type(v.span, gset), {"errors": 0, "caught": 0})
                et["errors"] += 1
                et["caught"] += flagged
                bl["errors"] += 1
                bl["caught"] += flagged
                if flagged:
                    tp += 1
                    if v.verdict in VERDICTS:
                        fix_total += 1
                        if v.verdict == NOT_ENTITY:
                            fix_right += not any(spans_overlap(v.span[:2], g[:2]) for g in gset)
                        else:
                            fix_right += v.corrected_span() in gset
                else:
                    fn += 1
            else:
                bl["correct_spans"] += 1
                bl["false_flags"] += flagged
                if flagged:
                    fp += 1
                else:
                    tn += 1

        ner_missed = gset - pset
        suggested = {m.span for m in res.missing}
        miss_gold += len(ner_missed)
        miss_suggested += len(suggested)
        miss_tp += len(suggested & ner_missed)

        wrong = pset != gset
        flagged_rec = not res.agrees
        key = ("tp" if flagged_rec else "fn") if wrong else ("fp" if flagged_rec else "tn")
        rec[key] += 1

    detection = _prf(tp, fp, fn)
    detection["tn"] = tn
    n_approved = fn + tn
    rec_prf = _prf(rec["tp"], rec["fp"], rec["fn"])
    rec_prf["tn"] = rec["tn"]
    miss_p = miss_tp / miss_suggested if miss_suggested else 0.0
    miss_r = miss_tp / miss_gold if miss_gold else 0.0
    return {
        "n_records": len(predictions),
        "n_judged_records": n_judged,
        "n_failed_calls": n_failed,
        "n_spans_judged": tp + fp + fn + tn,
        "n_spans_unjudged_skipped": skipped,
        "ner_error_rate_on_judged": round((tp + fn) / max(tp + fp + fn + tn, 1), 4),
        "detection": detection,
        "approved_error_rate": round(fn / n_approved, 4) if n_approved else 0.0,
        "flag_rate": round((tp + fp) / max(tp + fp + fn + tn, 1), 4),
        "fix_accuracy": round(fix_right / fix_total, 4) if fix_total else 0.0,
        "by_verdict": by_verdict,
        "by_ner_label": by_label,
        "by_error_type": {k: dict(v, recall=round(v["caught"] / v["errors"], 4) if v["errors"] else 0.0)
                          for k, v in by_error_type.items()},
        "missing": {"ner_missed_gold_spans": miss_gold, "judge_suggested": miss_suggested, "tp": miss_tp,
                    "precision": round(miss_p, 4), "recall": round(miss_r, 4)},
        "record_level": rec_prf,
        "ner": _prf(ner_c["tp"], ner_c["fp"], ner_c["fn"]),
        "after_judge": _prf(post_c["tp"], post_c["fp"], post_c["fn"]),
    }


__all__ = [
    "CORRECT", "WRONG_LABEL", "WRONG_BOUNDARY", "NOT_ENTITY", "UNJUDGED", "VERDICTS", "JUDGE_SCHEMA",
    "JUDGE_FEW_SHOT", "SpanVerdict", "MissingEntity", "JudgeResult", "JudgeInput", "LLMJudge",
    "judge_error_detection_metrics", "LABELS",
]
