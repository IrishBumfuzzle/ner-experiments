"""Shared labelling guidelines, label codes and span helpers for the LLM stages.

The single source of truth for the label definitions is the gold-annotation
client ``scripts/llm_gold/annotate.py`` (its ``GUIDELINES`` / ``FEW_SHOT`` /
``CODES``). It is stdlib-only, so it is loaded here by file path (the scripts
dir is not a package) and the Judge and synthetic generator reuse exactly the
same label definitions the gold data was produced with.

:func:`align_mentions` is a port of ``scripts/llm_gold/gold_data.align_mentions``
(identical behaviour by default) with two extensions: pre-occupied spans and a
strict (case-sensitive, exact) mode used to validate synthetic data.
"""

import hashlib
import importlib.util
import json
import string
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ANNOTATE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "llm_gold" / "annotate.py"
EDGE_STRIP = string.whitespace + ",;:|()[]{}\"'"
NULL_VALUES = {"", "\\N", "none", "null", "nan"}

Span = Tuple[int, int, str]


@lru_cache(maxsize=1)
def _annotate_module() -> ModuleType:
    if not ANNOTATE_PATH.exists():
        raise ImportError(f"labelling guidelines not found: {ANNOTATE_PATH} "
                          "(the LLM stages reuse scripts/llm_gold/annotate.py)")
    spec = importlib.util.spec_from_file_location("_ecommerce_ner_llm_gold_annotate", ANNOTATE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


_ann = _annotate_module()
LABELS: List[str] = list(_ann.LABELS)
GUIDELINES: str = _ann.GUIDELINES
FEW_SHOT: List[Tuple[str, str, str, List[Tuple[str, str]]]] = list(_ann.FEW_SHOT)
CODES: Dict[str, str] = dict(_ann.CODES)            # full label -> short code
CODE_TO_LABEL: Dict[str, str] = dict(_ann.CODE_TO_LABEL)


def label_definitions() -> str:
    """The label definitions + "do not label" list + rules of GUIDELINES, without
    the annotator persona line and the annotation output-format paragraph."""
    body = GUIDELINES
    head, sep, rest = body.partition("\n\n")
    if sep and "BRAND" not in head:
        body = rest
    cut = body.find("\n\nAnswer with JSON only")
    return (body[:cut] if cut >= 0 else body).strip()


def normalize_label(value: Any) -> Optional[str]:
    """Map a short code (``TYPE``) or full label (``PRODUCT_TYPE``), any case, to the full label."""
    if not isinstance(value, str):
        return None
    v = value.strip().upper().replace("-", "_").replace(" ", "_")
    if v in CODES:
        return v
    return CODE_TO_LABEL.get(v)


def clean_meta(value: Any, default: str = "") -> str:
    """Treat ``\\N`` / None / NaN metadata as missing."""
    if value is None:
        return default
    s = str(value).strip()
    return default if s.lower() in NULL_VALUES else s


def to_span_tuples(entities: Optional[Iterable[Any]]) -> List[Span]:
    """Normalise entity lists to sorted ``(start, end, label)`` tuples.

    Accepts ``[s, e, label]`` lists/tuples, ``{"start","end","label"}`` dicts and
    model predictions ``{"start_char","end_char","label"}``.
    """
    out: List[Span] = []
    for ent in entities or []:
        if isinstance(ent, dict):
            s = ent.get("start_char", ent.get("start"))
            e = ent.get("end_char", ent.get("end"))
            lab = ent.get("label")
        else:
            s, e, lab = ent[0], ent[1], ent[2]
        out.append((int(s), int(e), str(lab)))
    out.sort()
    return out


def spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def align_mentions(text: str, mentions: Sequence[Dict[str, Any]], *,
                   occupied: Sequence[Tuple[int, int]] = (),
                   case_insensitive: bool = True,
                   strip_edges: bool = True) -> Tuple[List[Span], List[Dict[str, Any]]]:
    """Map mention strings (``{"text", "label"}``, reading order) to non-overlapping char offsets.

    Prefers the next occurrence after the previous mention (so repeated strings
    land on distinct spans), then any free occurrence, then (if
    ``case_insensitive``) a case-insensitive match. ``occupied`` spans are
    treated as already taken. A match must sit on word boundaries.
    Unplaceable mentions are returned, not guessed.
    """
    spans: List[Span] = []
    taken: List[Tuple[int, int]] = [tuple(o) for o in occupied]  # type: ignore[misc]
    unaligned: List[Dict[str, Any]] = []
    lowered = text.lower()
    cursor = 0

    def free(s: int, e: int) -> bool:
        return all(e <= a or s >= b for a, b in taken)

    def on_word_boundary(hay: str, needle: str, i: int) -> bool:
        # A match must not start or end inside a word ("Cover" in "Coverage",
        # "Galaxy Watch 4" in "Galaxy Watch 42mm"); same rule as the gold builder.
        j = i + len(needle)
        if needle[0].isalnum() and i > 0 and hay[i - 1].isalnum():
            return False
        return not (needle[-1].isalnum() and j < len(hay) and hay[j].isalnum())

    def find_free(hay: str, needle: str, start: int) -> int:
        i = hay.find(needle, start)
        while i >= 0 and not (free(i, i + len(needle)) and on_word_boundary(hay, needle, i)):
            i = hay.find(needle, i + 1)
        return i

    for m in mentions:
        raw = str(m.get("text", ""))
        needle = raw.strip(EDGE_STRIP) if strip_edges else raw
        if not needle:
            unaligned.append(m)
            continue
        i = find_free(text, needle, cursor)
        if i < 0:
            i = find_free(text, needle, 0)
        if i < 0 and case_insensitive:
            i = find_free(lowered, needle.lower(), cursor)
            if i < 0:
                i = find_free(lowered, needle.lower(), 0)
        if i < 0:
            unaligned.append(m)
            continue
        spans.append((i, i + len(needle), m["label"]))
        taken.append((i, i + len(needle)))
        cursor = i + len(needle)

    spans.sort()
    return spans, unaligned


def find_nearest(text: str, needle: str, near: Tuple[int, int],
                 occupied: Sequence[Tuple[int, int]] = ()) -> Optional[Tuple[int, int]]:
    """Occurrence of ``needle`` (exact, then case-insensitive) that overlaps ``near``,
    else the closest one to it; skips occurrences overlapping ``occupied``."""
    needle = needle.strip(EDGE_STRIP)
    if not needle:
        return None
    best: Optional[Tuple[int, Tuple[int, int]]] = None
    for hay, ndl in ((text, needle), (text.lower(), needle.lower())):
        i = hay.find(ndl)
        while i >= 0:
            cand = (i, i + len(ndl))
            if not any(spans_overlap(cand, o) for o in occupied):
                dist = 0 if spans_overlap(cand, near) else min(abs(cand[0] - near[1]), abs(near[0] - cand[1]))
                if best is None or dist < best[0]:
                    best = (dist, cand)
            i = hay.find(ndl, i + 1)
        if best is not None:
            return best[1]
    return None


def catalog_context(brand_hint: Any = None, category: Any = None, context: Any = None,
                    max_context_chars: int = 400) -> str:
    """Render catalog metadata lines (same wording as the gold annotator's user message)."""
    lines = [f"Seller brand (metadata): {clean_meta(brand_hint, '(none)')}",
             f"Category: {clean_meta(category, '(unknown)')}"]
    ctx = clean_meta(context)
    if ctx:
        ctx = " ".join(ctx.split())
        if len(ctx) > max_context_chars:
            ctx = ctx[:max_context_chars].rsplit(" ", 1)[0] + " ..."
        lines.append(f"Catalog features/description (context only, not the title): {ctx}")
    return "\n".join(lines)


def messages_hash(messages: Sequence[Dict[str, Any]], extra: Any = None) -> str:
    """Stable short hash of a prompt (for provenance tags)."""
    payload = json.dumps({"m": list(messages), "x": extra}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
