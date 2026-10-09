#!/usr/bin/env python3
"""Subset / re-split helpers for the Phase 4 gold extensions (TECH_SPEC, full text).

Both extensions re-annotate the SAME products as ``data_processed/gold``: every
dev and test id, plus a seeded subset of the train ids. The id -> split map is
read from the existing ``gold_{train,dev,test}.json`` (never re-derived), so
the new sets can be compared with the title gold item by item and no product
can change split.

    # TECH_SPEC (titles): texts from the title gold inputs
    python scripts/llm_gold/subset_tools.py make-inputs \\
        --source data_processed/gold/gold_inputs.jsonl --out data_processed/gold_ext/gold_inputs.jsonl

    # description text: texts from `gold_data.py prepare --text-field full --out-dir <tmp>`
    python scripts/llm_gold/subset_tools.py make-inputs \\
        --source data_processed/gold_full/prepared/gold_inputs.jsonl --out data_processed/gold_full/gold_inputs.jsonl

    # annotate.py passes a and b -> raw_pass_{a,b}.jsonl, then
    python scripts/llm_gold/gold_data.py finalize --out-dir data_processed/gold_ext
    python scripts/llm_gold/subset_tools.py rename-split --dir data_processed/gold_ext   # train -> train_subset
    python scripts/llm_gold/subset_tools.py check --dir data_processed/gold_ext          # ids/splits/leakage

Before annotating full text, check it actually goes beyond the title:

    python scripts/llm_gold/subset_tools.py coverage --require \\
        --inputs data_processed/gold_full/gold_inputs.jsonl --titles data_processed/gold_ext/gold_inputs.jsonl

products.csv carries no features/description text (both columns are empty in
all 88,046 rows), so full-text inputs can also be built from an Amazon Reviews
2023 style metadata JSONL ({parent_asin, features: [...], description: [...]}):

    <metadata jsonl on stdin> | python scripts/llm_gold/subset_tools.py filter-meta \
        --ids data_processed/gold_ext/gold_inputs.jsonl --out data_processed/gold_full/meta_subset.jsonl
    python scripts/llm_gold/subset_tools.py add-descriptions --inputs data_processed/gold_ext/gold_inputs.jsonl \
        --meta data_processed/gold_full/meta_subset.jsonl --out data_processed/gold_full/gold_inputs.jsonl

The subset rows keep split "train" in the inputs because ``finalize`` only
writes train/dev/test; ``rename-split`` then moves ``gold_train.*`` to
``gold_train_subset.*`` so it cannot be mistaken for the full 6,195-title train.
Inputs are ordered test, dev, train so the evaluation sets finish first.
"""

import argparse
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger("subset_tools")

GOLD_SPLITS = ("train", "dev", "test")
INPUT_ORDER = ("test", "dev", "train")
SUBSET_SPLIT = "train_subset"


# --------------------------------------------------------------------------- io

def read_jsonl(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def gold_split_ids(gold_dir: Path, splits: Sequence[str] = GOLD_SPLITS) -> Dict[str, List[str]]:
    """parent_asin list per split, in file order, from ``gold_<split>.json``."""
    out: Dict[str, List[str]] = {}
    for split in splits:
        path = Path(gold_dir) / f"gold_{split}.json"
        if path.exists():
            out[split] = [item["parent_asin"] for item in json.loads(path.read_text(encoding="utf-8"))]
    return out


# --------------------------------------------------------------------------- selection

def select_ids(split_ids: Dict[str, List[str]], n_train: int = 1500, seed: int = 42,
               eval_splits: Sequence[str] = ("dev", "test")) -> Dict[str, str]:
    """id -> split: all ids of ``eval_splits`` plus ``n_train`` seeded train ids.

    The train sample is drawn from the *sorted* train ids, so it depends only on
    the id set and the seed, not on file order. Raises if an id sits in two splits.
    """
    owner: Dict[str, str] = {}
    for split, ids in split_ids.items():
        for i in ids:
            if i in owner and owner[i] != split:
                raise ValueError(f"id {i} is in both {owner[i]} and {split}")
            owner[i] = split
    out = {i: s for s in eval_splits for i in split_ids.get(s, [])}
    train = sorted(set(split_ids.get("train", [])))
    if n_train > len(train):
        raise ValueError(f"asked for {n_train} train ids, only {len(train)} exist")
    for i in random.Random(seed).sample(train, n_train):
        out[i] = "train"
    return out


def build_inputs(source_rows: Sequence[Dict], id_split: Dict[str, str],
                 order: Sequence[str] = INPUT_ORDER) -> List[Dict]:
    """Annotate-input rows for the selected ids, split taken from ``id_split``.

    Text, brand hint, category and source come from ``source_rows`` (an
    ``annotate.py`` input JSONL); the split always comes from the gold map. A
    row whose source split disagrees is logged (it would mean the source was
    prepared differently) but still gets the gold split. Raises if a selected id
    is missing from the source.
    """
    by_id: Dict[str, Dict] = {}
    for row in source_rows:
        by_id.setdefault(row["id"], row)
    missing = [i for i in id_split if i not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} selected ids missing from the source, e.g. {missing[:5]}")
    mismatched = [i for i in id_split if by_id[i].get("split") not in (None, id_split[i])]
    if mismatched:
        logger.warning("%d ids have a different split in the source; using the gold split (e.g. %s)",
                       len(mismatched), mismatched[:5])
    rank = {s: k for k, s in enumerate(order)}
    position = {row["id"]: k for k, row in enumerate(source_rows)}
    ids = sorted(id_split, key=lambda i: (rank.get(id_split[i], len(rank)), position[i]))
    return [dict(by_id[i], split=id_split[i]) for i in ids]


# --------------------------------------------------------------------------- description text

def _join(value) -> str:
    if isinstance(value, list):
        value = " ".join(str(v).strip() for v in value if str(v).strip())
    value = (value or "").strip()
    return "" if value in ("\\N", "[]") else value


def full_text(title: str, features, description, max_chars: int = 1000) -> str:
    """``title | features | description`` cut at a word boundary, exactly like
    ``ProductRecord.full_text`` + ``gold_data.py prepare --text-field full``."""
    parts = [p.strip() for p in (title, _join(features), _join(description)) if p and p.strip()]
    text = " | ".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0]
    return text


def filter_meta(lines: Iterable[str], ids: set) -> Iterable[Dict]:
    """Metadata rows (JSONL lines) whose parent_asin is in ``ids``, reduced to
    the fields full text needs. Lines that are not JSON objects are skipped."""
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("parent_asin") in ids:
            yield {"parent_asin": row["parent_asin"], "title": row.get("title"),
                   "features": row.get("features"), "description": row.get("description")}


def add_descriptions(input_rows: Sequence[Dict], meta: Dict[str, Dict], max_chars: int = 1000) -> List[Dict]:
    """Copies of title input rows with text = full text from ``meta`` (same ids,
    splits and order). Rows without metadata keep the title alone."""
    out = []
    for row in input_rows:
        m = meta.get(row["id"], {})
        out.append(dict(row, text=full_text(row["text"], m.get("features"), m.get("description"), max_chars)))
    return out


def text_coverage(full_rows: Sequence[Dict], title_rows: Sequence[Dict]) -> Dict[str, int]:
    """How many full-text input rows actually carry text beyond their title.

    ``beyond_title`` counts rows whose text starts with the (stripped) title
    and is longer; ``same_as_title`` rows would just re-annotate the title.
    """
    titles = {r["id"]: r["text"].strip() for r in title_rows}
    out = Counter()
    for row in full_rows:
        t, text = titles.get(row["id"]), row["text"].strip()
        if t is None:
            out["no_title_row"] += 1
        elif text == t:
            out["same_as_title"] += 1
        elif text.startswith(t):
            out["beyond_title"] += 1
        else:
            out["title_mismatch"] += 1
    out["rows"] = len(full_rows)
    return dict(out)


# --------------------------------------------------------------------------- post-finalize

def rename_split(directory: Path, src: str = "train", dst: str = SUBSET_SPLIT) -> List[str]:
    """Move ``gold_<src>.{json,spacy}`` to ``gold_<dst>.*`` and fix ``gold_report.json``.

    Idempotent: does nothing when the source files are already gone.
    """
    directory = Path(directory)
    moved = []
    for suffix in (".json", ".spacy"):
        a, b = directory / f"gold_{src}{suffix}", directory / f"gold_{dst}{suffix}"
        if a.exists():
            a.replace(b)
            moved.append(b.name)
    report = directory / "gold_report.json"
    if moved and report.exists():
        data = json.loads(report.read_text(encoding="utf-8"))
        splits = data.get("splits", {})
        if src in splits:
            splits[dst] = splits.pop(src)
        # silver_vs_gold compares the regex silver labels to whatever finalize
        # wrote; for a subset with different labels/texts it is not meaningful.
        data.pop("silver_vs_gold", None)
        report.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return moved


def check_subset_dir(directory: Path, reference_dir: Path,
                     splits: Sequence[str] = (SUBSET_SPLIT, "dev", "test")) -> Dict:
    """Verify a finalized subset gold dir against the reference gold.

    ``ok`` is False on leakage (an id in two splits, or a train_subset id that
    is a reference dev/test id), on an id the reference does not have in the
    corresponding split, or on duplicate ids within a split. Ids the subset
    lacks (records whose pass a failed) are reported, not failed.
    """
    sub = gold_split_ids(directory, splits)
    ref = gold_split_ids(reference_dir)
    ref_name = {SUBSET_SPLIT: "train"}
    problems: List[str] = []
    seen: Dict[str, str] = {}
    out: Dict = {"splits": {}, "problems": problems}
    for split, ids in sub.items():
        dup = [i for i, n in Counter(ids).items() if n > 1]
        if dup:
            problems.append(f"{split}: {len(dup)} duplicate ids")
        for i in ids:
            if i in seen and seen[i] != split:
                problems.append(f"leakage: {i} in {seen[i]} and {split}")
            seen[i] = split
        expected = set(ref.get(ref_name.get(split, split), []))
        foreign = set(ids) - expected
        if foreign:
            problems.append(f"{split}: {len(foreign)} ids not in reference {ref_name.get(split, split)}")
        info = {"records": len(ids), "foreign": len(foreign)}
        if split != SUBSET_SPLIT:
            info["missing_vs_reference"] = len(expected - set(ids))
        out["splits"][split] = info
    ref_eval = set(ref.get("dev", [])) | set(ref.get("test", []))
    leaked = set(sub.get(SUBSET_SPLIT, [])) & ref_eval
    if leaked:
        problems.append(f"leakage: {len(leaked)} {SUBSET_SPLIT} ids are reference dev/test ids")
    out["ok"] = not problems
    return out


# --------------------------------------------------------------------------- cli

def cmd_make_inputs(args: argparse.Namespace) -> None:
    id_split = select_ids(gold_split_ids(Path(args.reference)), n_train=args.n_train, seed=args.seed)
    rows = build_inputs(read_jsonl(Path(args.source)), id_split)
    n = write_jsonl(Path(args.out), rows)
    print(f"wrote {n} rows to {args.out}: {dict(Counter(r['split'] for r in rows))}")


def cmd_filter_meta(args: argparse.Namespace) -> None:
    ids = {r["id"] for r in read_jsonl(Path(args.ids))}
    n = write_jsonl(Path(args.out), filter_meta(sys.stdin, ids))
    print(f"kept {n} of {len(ids)} ids -> {args.out}")


def cmd_add_descriptions(args: argparse.Namespace) -> None:
    rows = read_jsonl(Path(args.inputs))
    meta = {m["parent_asin"]: m for m in read_jsonl(Path(args.meta))}
    out = add_descriptions(rows, meta, args.max_chars)
    longer = sum(len(o["text"]) > len(r["text"].strip()) for o, r in zip(out, rows))
    write_jsonl(Path(args.out), out)
    print(f"wrote {len(out)} rows to {args.out}; {longer} have text beyond the title, "
          f"{sum(r['id'] not in meta for r in rows)} had no metadata")


def cmd_coverage(args: argparse.Namespace) -> None:
    report = text_coverage(read_jsonl(Path(args.inputs)), read_jsonl(Path(args.titles)))
    print(json.dumps(report))
    if args.require and not report.get("beyond_title"):
        sys.exit(f"no row of {args.inputs} has text beyond its title -- annotating it would only re-label titles")


def cmd_rename_split(args: argparse.Namespace) -> None:
    moved = rename_split(Path(args.dir), args.src, args.dst)
    print(f"moved: {moved or 'nothing (already renamed?)'}")


def cmd_check(args: argparse.Namespace) -> None:
    report = check_subset_dir(Path(args.dir), Path(args.reference))
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    default_ref = str(ROOT / "data_processed" / "gold")

    m = sub.add_parser("make-inputs", help="annotate inputs: gold dev + test + seeded train subset")
    m.add_argument("--source", required=True, help="annotate-input JSONL providing the texts")
    m.add_argument("--out", required=True)
    m.add_argument("--reference", default=default_ref, help="gold dir whose ids/splits are kept")
    m.add_argument("--n-train", type=int, default=1500)
    m.add_argument("--seed", type=int, default=42)
    m.set_defaults(func=cmd_make_inputs)

    fm = sub.add_parser("filter-meta", help="stdin metadata JSONL -> rows for the ids of an inputs file")
    fm.add_argument("--ids", required=True, help="inputs JSONL whose ids are kept")
    fm.add_argument("--out", required=True)
    fm.set_defaults(func=cmd_filter_meta)

    ad = sub.add_parser("add-descriptions", help="title inputs + metadata -> title | features | description inputs")
    ad.add_argument("--inputs", required=True)
    ad.add_argument("--meta", required=True)
    ad.add_argument("--out", required=True)
    ad.add_argument("--max-chars", type=int, default=1000)
    ad.set_defaults(func=cmd_add_descriptions)

    cv = sub.add_parser("coverage", help="count full-text inputs that carry text beyond the title")
    cv.add_argument("--inputs", required=True, help="full-text inputs JSONL")
    cv.add_argument("--titles", required=True, help="title inputs JSONL with the same ids")
    cv.add_argument("--require", action="store_true", help="exit non-zero when no row goes beyond its title")
    cv.set_defaults(func=cmd_coverage)

    r = sub.add_parser("rename-split", help="gold_<src>.* -> gold_<dst>.* after finalize")
    r.add_argument("--dir", required=True)
    r.add_argument("--src", default="train")
    r.add_argument("--dst", default=SUBSET_SPLIT)
    r.set_defaults(func=cmd_rename_split)

    c = sub.add_parser("check", help="ids/splits preserved, no leakage between splits")
    c.add_argument("--dir", required=True)
    c.add_argument("--reference", default=default_ref)
    c.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
