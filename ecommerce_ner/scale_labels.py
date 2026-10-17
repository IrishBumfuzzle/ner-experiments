"""Raw 9B labels -> Studio-schema annotations, failure gate, annotator check.

``scripts/llm_gold/label_at_scale.py`` appends one raw row per title (mention
strings, no offsets). This module

* reads them back (``load_labels``: last success per id, failure rows counted),
* aligns the mentions to character offsets with the gold finalizer's
  ``align_mentions`` (``finalize_labels``) and writes the Studio annotation
  schema plus ``annotator`` and ``prompt_version``,
* reports the failure gate (``gate_ok`` needs every input titled and no failure rows),
* compares the 9B against the 35B gold test set (``annotator_check``).
"""

import importlib.util
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

logger = logging.getLogger(__name__)

ANNOTATOR = "qwen3.5-9b"
_ROOT = Path(__file__).resolve().parents[1]
_GOLD_DATA = _ROOT / "scripts" / "llm_gold" / "gold_data.py"
_align = None


def align_mentions(text: str, mentions: List[Dict[str, Any]]):
    """``scripts/llm_gold/gold_data.align_mentions`` (loaded by path, scripts/ is not a package)."""
    global _align
    if _align is None:
        spec = importlib.util.spec_from_file_location("gold_data", _GOLD_DATA)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _align = mod.align_mentions
    return _align(text, mentions)


def load_labels(path: Union[str, Path]) -> Tuple[Dict[str, Dict[str, Any]], int]:
    """(last successful raw row per id, number of ids whose only rows are failures)."""
    ok: Dict[str, Dict[str, Any]] = {}
    failed: set = set()
    path = Path(path)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # torn last line of a killed run
                if row.get("error") is None and row.get("entities") is not None:
                    ok[row["id"]] = row
                    failed.discard(row["id"])
                elif row["id"] not in ok:
                    failed.add(row["id"])
    return ok, len(failed)


def failed_label_ids(path: Union[str, Path]) -> Set[str]:
    """Ids whose rows in a ``label_at_scale`` output are all failures (no success row)."""
    ok: Set[str] = set()
    failed: Set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue  # torn last line of a killed run
            if row.get("error") is None and row.get("entities") is not None:
                ok.add(row["id"])
            else:
                failed.add(row["id"])
    return failed - ok


def finalize_labels(
    inputs: Sequence[Dict[str, Any]],
    labels: Dict[str, Dict[str, Any]],
    n_failed: int,
    nlp=None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Studio-schema rows for every input that has a label, plus the report.

    A title without a success row is *missing* (never turned into an empty
    annotation). ``gate_ok`` requires no missing titles and no failure rows.
    """
    now = time.time()
    rows: List[Dict[str, Any]] = []
    c: Counter = Counter()
    label_counts: Counter = Counter()
    prompt_versions: Counter = Counter()
    for rec in inputs:
        raw = labels.get(rec["id"])
        if raw is None:
            c["missing"] += 1
            continue
        spans, unaligned = align_mentions(rec["text"], raw["entities"])
        c["records"] += 1
        c["mentions"] += len(raw["entities"])
        c["spans"] += len(spans)
        c["unaligned_mentions"] += len(unaligned)
        c["zero_entity_titles"] += not spans
        c["finish_length"] += raw.get("finish_reason") == "length"
        label_counts.update(l for _, _, l in spans)
        prompt_versions[raw.get("prompt_version")] += 1
        rows.append({
            "parent_asin": rec["id"], "text": rec["text"], "brand_hint": rec.get("brand_hint", ""),
            "category": rec.get("category", ""), "subcategory": rec.get("stratum"),
            "subcategory_l2": rec.get("subcat_l2"), "split": rec.get("split"),
            "entities": [[s, e, l] for s, e, l in spans], "action": "llm_gold",
            "annotator": raw.get("model") or ANNOTATOR, "prompt_version": raw.get("prompt_version"),
            "unaligned_mentions": unaligned, "timestamp": now,
        })
    n = max(c["records"], 1)
    report = {
        "n_inputs": len(inputs), "n_labelled": c["records"], "n_missing": c["missing"], "n_failed_titles": n_failed,
        "n_spans": c["spans"], "n_unaligned_mentions": c["unaligned_mentions"],
        "unaligned_mention_rate": round(c["unaligned_mentions"] / max(c["mentions"], 1), 5),
        "zero_entity_titles": c["zero_entity_titles"], "zero_entity_rate": round(c["zero_entity_titles"] / n, 5),
        "label_counts": dict(label_counts), "prompt_versions": dict(prompt_versions),
        "gate_ok": c["missing"] == 0 and n_failed == 0 and c["records"] > 0,
    }
    return rows, report


def write_labelled(rows: Iterable[Dict[str, Any]], out_dir: Union[str, Path]) -> Dict[str, int]:
    """``labelled_<split>.jsonl`` per split (atomic); returns the counts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["split"] or "all", []).append(r)
    for split, part in by.items():
        tmp = out_dir / f"labelled_{split}.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out_dir / f"labelled_{split}.jsonl")
    return {k: len(v) for k, v in by.items()}


def load_labelled(out_dir: Union[str, Path], split: str) -> List[Dict[str, Any]]:
    with open(Path(out_dir) / f"labelled_{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def annotator_check(labelled: Sequence[Dict[str, Any]], gold: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """9B labels vs the 35B gold on the same titles (matched by ``parent_asin``).

    ``span_f1`` is exact (start, end, label); ``mention_f1`` compares the
    multiset of (lower-cased text, label) per title, which is insensitive to
    which occurrence of a repeated string was marked. Both micro over titles.
    """
    mine = {r["parent_asin"]: r for r in labelled}
    sp = [0, 0, 0]
    mn = [0, 0, 0]
    per_label: Dict[str, List[int]] = {}
    n = 0
    for g in gold:
        r = mine.get(g["parent_asin"])
        if r is None:
            continue
        n += 1
        a = {tuple(e) for e in r["entities"]}
        b = {tuple(e) for e in g["entities"]}
        sp[0] += len(a & b); sp[1] += len(a - b); sp[2] += len(b - a)
        ma = Counter((r["text"][s:e].lower(), l) for s, e, l in a)
        mb = Counter((g["text"][s:e].lower(), l) for s, e, l in b)
        inter = ma & mb
        mn[0] += sum(inter.values()); mn[1] += sum((ma - mb).values()); mn[2] += sum((mb - ma).values())
        for lab in {l for _, l in ma} | {l for _, l in mb}:
            ta = sum(v for (t, l), v in ma.items() if l == lab)
            tb = sum(v for (t, l), v in mb.items() if l == lab)
            ti = sum(v for (t, l), v in inter.items() if l == lab)
            acc = per_label.setdefault(lab, [0, 0, 0])
            acc[0] += ti; acc[1] += ta - ti; acc[2] += tb - ti
    return {
        "n_titles": n, "n_gold_titles": len(gold),
        "span": _prf(*sp), "mention": _prf(*mn),
        "span_f1": _prf(*sp)["f1"], "mention_f1": _prf(*mn)["f1"],
        "per_label_mention": {k: _prf(*v) for k, v in sorted(per_label.items())},
    }
