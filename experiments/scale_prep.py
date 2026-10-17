#!/usr/bin/env python
"""Data preparation for the BADGE-vs-random-at-scale study (design spec section 6, steps 1-5).

    ecommerce-ner experiment scale-prep fetch                 # raw HF metadata -> slim JSONL (streamed, resumable)
    ecommerce-ner experiment scale-prep split                 # dedupe, strata, test/dev/pool -> splits/ + manifest
    ecommerce-ner experiment scale-prep inputs                # labelling inputs for test + dev + pool
    ecommerce-ner experiment scale-prep check-inputs          # the 500 gold_test titles as labelling inputs
    ecommerce-ner experiment scale-prep check-annotator --labels L.jsonl   # 9B vs 35B gold_test mention F1
    ecommerce-ner experiment scale-prep finalize --labels labels.jsonl     # raw 9B labels -> labelled_*.jsonl + report

Layout under ``--dir`` (default data_processed/scale):

    meta_slim.jsonl[.state.json]   slim rows of the raw Cell Phones metadata
    splits/{test,dev,pool}.jsonl + manifest.json
    label_inputs.jsonl             input of scripts/llm_gold/label_at_scale.py
    labels.jsonl                   its append-only output (raw 9B mentions)
    labelled/labelled_{test,dev,pool}.jsonl + report.json    Studio-schema rows

The labelling itself runs on the cluster (scripts/cluster/label_scale.sbatch).
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecommerce_ner import scale_data  # noqa: E402

logger = logging.getLogger("scale_prep")
DEFAULT_DIR = ROOT / "data_processed" / "scale"


def cmd_fetch(args: argparse.Namespace) -> None:
    out = Path(args.dir) / "meta_slim.jsonl"
    stats = scale_data.stream_metadata(args.source, out, min_title_len=args.min_title_len)
    (Path(args.dir) / "fetch_stats.json").write_text(json.dumps(dict(stats, source=str(args.source)), indent=2))
    print(json.dumps(stats, indent=2))


def cmd_split(args: argparse.Namespace) -> None:
    from rich.console import Console
    from rich.table import Table

    work = Path(args.dir)
    rows = scale_data.read_slim(work / "meta_slim.jsonl")
    existing = scale_data.load_existing_asins(args.csv) if Path(args.csv).exists() else set()
    if not existing:
        logger.warning("%s not found or empty: no existing-88k titles will be preferred / kept in the pool", args.csv)
    n_raw = len(rows)
    rows, n_dropped = scale_data.dedupe_exact(rows, prefer=existing)
    counts = scale_data.assign_strata(rows, min_stratum=args.min_stratum or 2 * args.test_per_stratum,
                                      level=args.strata_level)
    splits = scale_data.make_splits(rows, existing, seed=args.seed, test_per_stratum=args.test_per_stratum,
                                    dev_size=args.dev_size, pool_new=args.pool_new)
    splits.manifest.update(n_slim_rows=n_raw, n_dedupe_dropped=n_dropped, n_existing_asins=len(existing),
                           n_existing_in_raw=sum(r["is_existing"] for r in splits.test + splits.dev + splits.pool),
                           strata_level=args.strata_level, strata_counts_after_dedupe=counts)
    scale_data.write_splits(splits, work / "splits")

    table = Table(title=f"strata (seed {args.seed})")
    for col in ("stratum", "deduped", "test", "dev", "pool"):
        table.add_column(col, justify="right" if col != "stratum" else "left")
    for s, n in counts.items():
        table.add_row(s, str(n), str(splits.manifest["test_by_stratum"].get(s, 0)),
                      str(splits.manifest["dev_by_stratum"].get(s, 0)), str(splits.manifest["pool_by_stratum"].get(s, 0)))
    Console().print(table)
    print(f"raw {n_raw} -> deduped {len(rows)} (dropped {n_dropped}); test {len(splits.test)} dev {len(splits.dev)} "
          f"pool {len(splits.pool)} ({splits.manifest['n_pool_existing']} existing + {splits.manifest['n_pool_new']} new)")


def _write_inputs(rows: List[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["parent_asin"], "text": r["title"], "brand_hint": r.get("store") or "",
                                "category": r.get("main_category") or "", "split": r["split"],
                                "stratum": r.get("stratum"), "subcat_l2": r.get("subcat_l2"),
                                "subcat_l3": r.get("subcat_l3")}, ensure_ascii=False) + "\n")


def cmd_inputs(args: argparse.Namespace) -> None:
    work = Path(args.dir)
    rows: List[dict] = []
    for name in ("test", "dev", "pool"):   # test first: it is the gate for the annotator check
        rows.extend(scale_data.load_split(work / "splits", name))
    _write_inputs(rows, work / "label_inputs.jsonl")
    print(f"{len(rows)} labelling inputs -> {work / 'label_inputs.jsonl'}")


def cmd_check_inputs(args: argparse.Namespace) -> None:
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    out = Path(args.dir) / "annotator_check" / "inputs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for g in gold:
            f.write(json.dumps({"id": g["parent_asin"], "text": g["text"], "brand_hint": g.get("brand_hint", ""),
                                "category": g.get("category", ""), "split": "check"}, ensure_ascii=False) + "\n")
    print(f"{len(gold)} gold_test titles -> {out}")


def _nlp():
    import spacy
    return spacy.blank("en")


def cmd_check_annotator(args: argparse.Namespace) -> None:
    from ecommerce_ner import scale_labels as sl
    inputs = [json.loads(l) for l in open(Path(args.dir) / "annotator_check" / "inputs.jsonl", encoding="utf-8")]
    labels, n_fail = sl.load_labels(args.labels)
    rows, report = sl.finalize_labels(inputs, labels, n_fail, _nlp())
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    res = sl.annotator_check(rows, gold)
    res["labelling"] = report
    out = Path(args.dir) / "annotator_check" / "result.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "labelling"}, indent=2))
    print(f"wrote {out}; the design expects micro mention F1 ~0.80 vs the 35B gold")


def cmd_finalize(args: argparse.Namespace) -> None:
    from ecommerce_ner import scale_labels as sl
    work = Path(args.dir)
    inputs = [json.loads(l) for l in open(work / "label_inputs.jsonl", encoding="utf-8")]
    labels, n_fail = sl.load_labels(args.labels)
    dropped: List[dict] = []
    if args.drop_failed:
        # Titles the 9B could not label (e.g. deterministic repetition loops at temperature 0 that hit
        # --max-tokens on every retry) leave the study; they are listed, never turned into empty labels.
        bad = sl.failed_label_ids(args.labels)
        dropped = [r for r in inputs if r["id"] in bad]
        inputs = [r for r in inputs if r["id"] not in bad]
        n_fail = 0
    rows, report = sl.finalize_labels(inputs, labels, n_fail, _nlp())
    if args.drop_failed:
        by_split: dict = {}
        for r in dropped:
            by_split[r.get("split")] = by_split.get(r.get("split"), 0) + 1
        report.update(dropped_failed_ids=[r["id"] for r in dropped], dropped_by_split=by_split,
                      dropped_by_stratum={s: sum(1 for r in dropped if r.get("stratum") == s)
                                          for s in sorted({r.get("stratum") for r in dropped})})
    sl.write_labelled(rows, work / "labelled")
    (work / "labelled" / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["gate_ok"]:
        print("GATE NOT MET: failures / missing titles must be ~0 before the study starts", file=sys.stderr)
        sys.exit(1)


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="working directory (default data_processed/scale)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch", help="stream the raw metadata into slim JSONL")
    p.add_argument("--source", default=scale_data.HF_CELL_PHONES_URL, help="URL or local path of the raw JSONL")
    p.add_argument("--min-title-len", type=int, default=5)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("split", help="dedupe, strata, test/dev/pool")
    p.add_argument("--csv", default=str(ROOT / "products.csv"), help="products.csv (only parent_asin is read)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-per-stratum", type=int, default=500)
    p.add_argument("--min-stratum", type=int, default=0,
                   help="rarer level-3 values fall back to level 2, rarer level-2 values merge into 'other' "
                        "(default 2 x test-per-stratum)")
    p.add_argument("--strata-level", type=int, choices=(2, 3), default=3,
                   help="category level the test set is stratified on (both levels are recorded and reported)")
    p.add_argument("--dev-size", type=int, default=5000)
    p.add_argument("--pool-new", type=int, default=400_000)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("inputs", help="labelling inputs for test + dev + pool")
    p.set_defaults(func=cmd_inputs)

    p = sub.add_parser("check-inputs", help="gold_test titles as labelling inputs (annotator check)")
    p.add_argument("--gold", default=str(ROOT / "data_processed" / "gold" / "gold_test.json"))
    p.set_defaults(func=cmd_check_inputs)

    p = sub.add_parser("check-annotator", help="9B vs 35B gold_test mention F1")
    p.add_argument("--labels", required=True, help="label_at_scale.py output for the check inputs")
    p.add_argument("--gold", default=str(ROOT / "data_processed" / "gold" / "gold_test.json"))
    p.set_defaults(func=cmd_check_annotator)

    p = sub.add_parser("finalize", help="raw labels -> Studio-schema labelled_*.jsonl + report")
    p.add_argument("--labels", default=None, help="default <dir>/labels.jsonl")
    p.add_argument("--drop-failed", action="store_true",
                   help="drop titles whose every labelling attempt failed (listed in report.json) instead of "
                        "failing the gate; titles with no row at all still fail it")
    p.set_defaults(func=cmd_finalize)

    args = ap.parse_args(argv)
    if getattr(args, "labels", "x") is None:
        args.labels = str(Path(args.dir) / "labels.jsonl")
    args.func(args)


if __name__ == "__main__":
    main()
