#!/usr/bin/env python3
"""Build the LLM gold-annotation inputs and turn raw LLM output into gold splits.

    # 1. choose records + splits  -> data_processed/gold/gold_inputs.jsonl
    python scripts/llm_gold/gold_data.py prepare --n-random 6000

    # 2. annotate on the cluster (annotate.py, pass a and b) -> raw_pass_{a,b}.jsonl

    # 3. align, merge passes, write gold_{train,dev,test}.{json,spacy} + report
    python scripts/llm_gold/gold_data.py finalize

Category-stratified test set (objective 3: F1 variance across categories; the
corpus is ~80% "Cell Phones & Accessories", so gold_test only scores ~3 categories):

    python scripts/llm_gold/gold_data.py prepare-strat          # -> gold_strat_work/strat_inputs.jsonl
    # annotate.py pass a and b -> gold_strat_work/raw_pass_{a,b}.jsonl
    python scripts/llm_gold/gold_data.py finalize --work-dir data_processed/gold_strat_work \
        --inputs strat_inputs.jsonl --only-split test_strat     # -> gold/gold_test_strat.{json,spacy}
    python scripts/llm_gold/gold_data.py strat-report           # -> gold_strat_work/report.json

Split design: every silver ASIN keeps its silver split (so gold_test is a
re-annotation of silver_annotations_test.json and silver-vs-gold is directly
measurable), plus a seeded random sample of unseen products; the first
--random-test / --random-dev of those go to test / dev, the rest to train.
"""

import argparse
import json
import random
import re
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ecommerce_ner.config import PipelineConfig  # noqa: E402

SPLITS = ("train", "dev", "test")
STRAT_SPLIT = "test_strat"
NEAR_DUP_CHARS = 50


def near_dup_key(title: str, n_chars: int = NEAR_DUP_CHARS) -> str:
    """Letters-only, lower-cased title prefix. Listing variants that differ only
    in a colour / model / size suffix share it (``prepare-strat`` near-duplicates)."""
    return re.sub("[^a-z]+", " ", title.lower()).strip()[:n_chars]


def gold_near_dup_keys(gold: Path) -> set:
    keys = set()
    for split in SPLITS:
        path = gold / f"gold_{split}.json"
        if path.exists():
            keys.update(near_dup_key(it["text"]) for it in json.loads(path.read_text(encoding="utf-8")))
    return keys
EDGE_STRIP = string.whitespace + ",;:|()[]{}\"'"

Span = Tuple[int, int, str]


# --------------------------------------------------------------------------- prepare

def cmd_prepare(args: argparse.Namespace) -> None:
    from ecommerce_ner.data_loader import AmazonProductsLoader

    config = PipelineConfig()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    silver_split: Dict[str, str] = {}
    for split in SPLITS:
        path = config.output_dir / f"silver_annotations_{split}.json"
        if path.exists():
            for item in json.loads(path.read_text(encoding="utf-8")):
                silver_split[item["metadata"]["parent_asin"]] = split

    silver_rows, pool, seen_titles = [], [], set()
    for rec in AmazonProductsLoader(args.csv).stream_records(load_embeddings=False):
        text = rec.title
        if args.text_field == "full":
            # title | features | description, cut at a word boundary: LLM cost
            # grows with length and the tail of long descriptions is boilerplate.
            text = rec.full_text
            if len(text) > args.max_chars:
                text = text[: args.max_chars].rsplit(" ", 1)[0]
        row = {"id": rec.parent_asin, "text": text, "brand_hint": rec.brand,
               "category": rec.main_category}
        if rec.parent_asin in silver_split:
            silver_rows.append(dict(row, split=silver_split[rec.parent_asin], source="silver"))
        elif rec.title.lower() not in seen_titles:
            pool.append(row)
        seen_titles.add(rec.title.lower())

    rng = random.Random(args.seed)
    sampled = rng.sample(pool, min(args.n_random, len(pool)))
    for i, row in enumerate(sampled):
        split = "test" if i < args.random_test else "dev" if i < args.random_test + args.random_dev else "train"
        row.update(split=split, source="random")

    rows = silver_rows + sampled
    with open(out_dir / "gold_inputs.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = Counter((r["split"], r["source"]) for r in rows)
    print(f"wrote {len(rows)} records to {out_dir / 'gold_inputs.jsonl'}")
    for (split, source), n in sorted(counts.items()):
        print(f"  {split:5s} {source:6s} {n}")


def cmd_prepare_strat(args: argparse.Namespace) -> None:
    """Category-stratified test sample, disjoint from every gold split.

    Each ``main_category`` with >= ``--min-corpus`` corpus rows contributes
    ``--per-category`` records (all remaining ones if fewer survive the
    exclusion). Excluded: every parent_asin and every title (case-insensitive,
    whitespace-stripped) already in gold_{train,dev,test}, rows without a
    category, and repeated titles inside the sample. Near-duplicates of gold
    titles (same ``near_dup_key``: letters-only 50-char prefix) are counted in
    prepare.json, and excluded too with ``--exclude-near-dup`` (off by default
    so the annotated seed-42 set stays reproducible). Writes the annotate.py
    input (same schema as gold_inputs.jsonl, split = test_strat) plus a
    metadata side file with rating_number, which finalize copies onto the gold
    items so demand-weighted F1 works without the record cache.
    """
    from ecommerce_ner.data_loader import AmazonProductsLoader

    gold = Path(args.gold_dir)
    work = Path(args.out_dir)
    work.mkdir(parents=True, exist_ok=True)
    excl_asins, excl_titles = set(), set()
    near_keys = gold_near_dup_keys(gold)
    for split in SPLITS:
        path = gold / f"gold_{split}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing -- the strat set must exclude every gold split")
        for item in json.loads(path.read_text(encoding="utf-8")):
            excl_asins.add(item["parent_asin"])
            excl_titles.add(item["text"].strip().lower())

    corpus = Counter()
    by_cat: Dict[str, List[Dict]] = defaultdict(list)
    seen_asins, seen_titles = set(), set()
    n_excluded = n_near_excluded = 0
    for rec in AmazonProductsLoader(args.csv).stream_records(load_embeddings=False):
        cat = (rec.main_category or "").strip()
        if not cat:
            continue
        corpus[cat] += 1
        key = rec.title.strip().lower()
        if rec.parent_asin in excl_asins or key in excl_titles:
            n_excluded += 1
            continue
        if rec.parent_asin in seen_asins or key in seen_titles:
            continue
        if args.exclude_near_dup and near_dup_key(rec.title) in near_keys:
            n_near_excluded += 1
            continue
        seen_asins.add(rec.parent_asin)
        seen_titles.add(key)
        by_cat[cat].append({"id": rec.parent_asin, "text": rec.title, "brand_hint": rec.brand,
                            "category": cat, "rating_number": rec.rating_number})

    rng = random.Random(args.seed)
    rows, meta, per_cat = [], [], {}
    for cat in sorted(c for c, n in corpus.items() if n >= args.min_corpus):
        avail = by_cat.get(cat, [])
        picked = rng.sample(avail, min(args.per_category, len(avail)))
        per_cat[cat] = {"corpus": corpus[cat], "available": len(avail), "sampled": len(picked)}
        for r in picked:
            rows.append({"id": r["id"], "text": r["text"], "brand_hint": r["brand_hint"],
                         "category": r["category"], "split": STRAT_SPLIT, "source": "strat"})
            meta.append({"id": r["id"], "rating_number": r["rating_number"]})

    with open(work / "strat_inputs.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(work / "strat_meta.jsonl", "w", encoding="utf-8") as f:
        for row in meta:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    near = [r["id"] for r in rows if near_dup_key(r["text"]) in near_keys]
    info = {"seed": args.seed, "min_corpus": args.min_corpus, "per_category": args.per_category,
            "n_records": len(rows), "n_categories": len(per_cat), "excluded_rows": n_excluded,
            "excluded_gold_asins": len(excl_asins),
            "exclude_near_dup": bool(args.exclude_near_dup), "near_dup_excluded_rows": n_near_excluded,
            "near_dup_of_gold": {"key": f"letters-only lower-cased {NEAR_DUP_CHARS}-char title prefix",
                                 "n": len(near), "ids": near},
            "categories": per_cat}
    (work / "prepare.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} records in {len(per_cat)} categories to {work / 'strat_inputs.jsonl'}")
    for cat, v in per_cat.items():
        print(f"  {v['sampled']:4d} / {v['available']:6d} available  ({v['corpus']:6d} in corpus)  {cat}")


# --------------------------------------------------------------------------- finalize

def align_mentions(text: str, mentions: List[Dict]) -> Tuple[List[Span], List[Dict]]:
    """Map LLM mention strings (in reading order) to non-overlapping char offsets.

    Prefers the next occurrence after the previous mention (so repeated strings
    like "Black/Black" land on distinct spans), then any free occurrence, then a
    case-insensitive match. A match must not start or end inside a word (a
    hallucinated "Galaxy Watch 4" must not land on "Galaxy Watch 42mm", nor
    "Cover" inside "Coverage"). Mentions that cannot be placed are returned as
    unaligned instead of guessed.
    """
    spans: List[Span] = []
    unaligned: List[Dict] = []
    lowered = text.lower()
    cursor = 0

    def free(s: int, e: int) -> bool:
        return all(e <= a or s >= b for a, b, _ in spans)

    def on_word_boundary(hay: str, needle: str, i: int) -> bool:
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
        needle = m["text"].strip(EDGE_STRIP)
        if not needle:
            unaligned.append(m)
            continue
        i = find_free(text, needle, cursor)
        if i < 0:
            i = find_free(text, needle, 0)
        if i < 0:
            i = find_free(lowered, needle.lower(), cursor)
        if i < 0:
            i = find_free(lowered, needle.lower(), 0)
        if i < 0:
            unaligned.append(m)
            continue
        spans.append((i, i + len(needle), m["label"]))
        cursor = i + len(needle)

    spans.sort()
    return spans, unaligned


def span_f1(a: List[Span], b: List[Span]) -> float:
    if not a and not b:
        return 1.0
    sa, sb = set(a), set(b)
    tp = len(sa & sb)
    return 2 * tp / (len(sa) + len(sb))


def load_raw(path: Path) -> Dict[str, Dict]:
    """Last successful result per record id."""
    out: Dict[str, Dict] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("error") is None and row.get("entities") is not None:
                    out[row["id"]] = row
    return out


def token_misaligned(nlp, text: str, spans: List[Span]) -> int:
    doc = nlp.make_doc(text)
    return sum(doc.char_span(s, e) is None for s, e, _ in spans)


def cmd_finalize(args: argparse.Namespace) -> None:
    import spacy
    from ecommerce_ner.active_learning import annotations_to_docbin

    config = PipelineConfig()
    gold_dir = Path(args.out_dir)
    # Inputs and raw passes live in --work-dir (default: the gold dir itself).
    # --only-split writes just that split (e.g. test_strat from gold_strat_work/)
    # and its report into the work dir, so gold_{train,dev,test}.* and
    # gold_report.json are never touched.
    work_dir = Path(args.work_dir or gold_dir)
    only = args.only_split
    if only in SPLITS and work_dir != gold_dir:
        raise SystemExit(f"--only-split {only} from another work dir would overwrite gold_{only}.*")
    inputs = [json.loads(l) for l in open(work_dir / args.inputs, encoding="utf-8") if l.strip()]
    if only:
        inputs = [r for r in inputs if r["split"] == only]
    raw_a = load_raw(work_dir / "raw_pass_a.jsonl")
    raw_b = load_raw(work_dir / "raw_pass_b.jsonl")
    meta: Dict[str, Dict] = {}
    if args.meta and (work_dir / args.meta).exists():
        meta = {r["id"]: r for r in map(json.loads, open(work_dir / args.meta, encoding="utf-8")) if r}
    try:
        nlp = spacy.load(config.base_spacy_model)
    except OSError:
        nlp = spacy.blank("en")

    by_split: Dict[str, List[Dict]] = defaultdict(list)
    stats = Counter()
    labels = Counter()
    agreements: List[float] = []
    now = time.time()

    for rec in inputs:
        a = raw_a.get(rec["id"])
        if a is None:
            stats["missing_pass_a"] += 1
            continue
        spans, unaligned = align_mentions(rec["text"], a["entities"])
        agreement: Optional[float] = None
        unaligned_b: List[Dict] = []
        if rec["id"] in raw_b:
            spans_b, unaligned_b = align_mentions(rec["text"], raw_b[rec["id"]]["entities"])
            agreement = span_f1(spans, spans_b)
            agreements.append(agreement)
        # Token misalignment is a tokenizer limitation, not an annotation error:
        # en_core_web_sm keeps "14/13/12" as one token, so the char offsets here
        # are right but the DocBin can only hold the expanded span. Counted, not flagged.
        n_mis = token_misaligned(nlp, rec["text"], spans)
        # Pass B's unplaceable mentions also flag the record: its aligned spans can
        # match pass A exactly while it proposed entities that are not in the text.
        needs_review = bool(unaligned) or bool(unaligned_b) or (agreement is not None and agreement < 1.0) \
            or a.get("finish_reason") == "length"

        stats["records"] += 1
        stats["spans"] += len(spans)
        stats["unaligned_mentions"] += len(unaligned)
        stats["unaligned_mentions_pass_b"] += len(unaligned_b)
        stats["token_misaligned_spans"] += n_mis
        stats["needs_review"] += needs_review
        labels.update(l for _, _, l in spans)

        by_split[rec["split"]].append({
            "parent_asin": rec["id"],
            "text": rec["text"],
            "brand_hint": rec.get("brand_hint", ""),
            "category": rec.get("category", ""),
            "entities": [[s, e, l] for s, e, l in spans],
            "action": "llm_gold",
            "annotator": a.get("model") or "llm",
            "source": rec.get("source"),
            "llm_agreement": agreement,
            "needs_review": needs_review,
            "unaligned_mentions": unaligned,
            "timestamp": now,
            **({"rating_number": meta[rec["id"]].get("rating_number")} if rec["id"] in meta else {}),
        })

    report = {"stats": dict(stats), "label_counts": dict(labels), "splits": {}}
    if agreements:
        report["pass_agreement"] = {
            "mean_span_f1": round(sum(agreements) / len(agreements), 4),
            "exact_match_rate": round(sum(x == 1.0 for x in agreements) / len(agreements), 4),
            "n": len(agreements),
        }

    for split in ((only,) if only else SPLITS):
        items = by_split.get(split, [])
        if not items:
            continue
        (gold_dir / f"gold_{split}.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        annotations_to_docbin(items, gold_dir / f"gold_{split}.spacy", nlp=nlp, actions=None)
        report["splits"][split] = {"records": len(items), "needs_review": sum(i["needs_review"] for i in items)}

    if only:
        report_path = work_dir / "finalize_report.json"
    else:
        report["silver_vs_gold"] = silver_vs_gold(config, by_split)
        report_path = gold_dir / "gold_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def silver_vs_gold(config: PipelineConfig, by_split: Dict[str, List[Dict]]) -> Dict:
    """Per-label P/R/F1 of the regex silver labels, scored against LLM gold."""
    out = {}
    for split in SPLITS:
        path = config.output_dir / f"silver_annotations_{split}.json"
        if not path.exists():
            continue
        gold = {g["parent_asin"]: g for g in by_split.get(split, []) if g["source"] == "silver"}
        tp, fp, fn = Counter(), Counter(), Counter()
        for item in json.loads(path.read_text(encoding="utf-8")):
            g = gold.get(item["metadata"]["parent_asin"])
            if g is None:
                continue
            sp = {tuple(e) for e in item["entities"]}
            gp = {tuple(e) for e in g["entities"]}
            for s in sp & gp:
                tp[s[2]] += 1
            for s in sp - gp:
                fp[s[2]] += 1
            for s in gp - sp:
                fn[s[2]] += 1
        per_label = {}
        for lab in sorted(set(tp) | set(fp) | set(fn)):
            p = tp[lab] / max(tp[lab] + fp[lab], 1)
            r = tp[lab] / max(tp[lab] + fn[lab], 1)
            per_label[lab] = {"p": round(p, 3), "r": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3)}
        T, F, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
        p, r = T / max(T + F, 1), T / max(T + N, 1)
        out[split] = {"micro_f1": round(2 * p * r / max(p + r, 1e-9), 3), "p": round(p, 3), "r": round(r, 3),
                      "per_label": per_label}
    return out


# --------------------------------------------------------------------------- strat report

def gold_test_demand(test: List[Dict], gold: Path) -> Optional[Dict[str, float]]:
    """Demand weights for gold_test from the record cache (gold items carry no
    rating_number). None when the cache is missing -> no demand-weighted F1."""
    from ecommerce_ner.record_cache import load_record_cache, record_cache_exists
    from ecommerce_ner.strata import demand_score

    cache = gold / "gold_records"
    if not record_cache_exists(cache):
        print(f"record cache {cache} missing: gold_test demand_weighted_f omitted")
        return None
    recs = load_record_cache(cache)
    return {it["parent_asin"]: demand_score(recs[it["parent_asin"]].rating_number, recs[it["parent_asin"]].main_category)
            for it in test if it["parent_asin"] in recs}


def agreement_vs_f1(cat_agree: Dict[str, Optional[float]], per_category: Dict[str, Dict],
                    min_docs: int) -> Dict:
    """Pearson / Spearman correlation, across categories, between LLM pass
    agreement and model F1. A strong positive value means part of the category
    F1 spread tracks label noise rather than model weakness."""
    import numpy as np
    from scipy.stats import pearsonr, spearmanr

    cats = [c for c, v in per_category.items()
            if v["n_docs"] >= min_docs and cat_agree.get(c) is not None]
    if len(cats) < 3:
        return {"n_categories": len(cats), "pearson_r": None, "pearson_p": None,
                "spearman_rho": None, "spearman_p": None}
    a = np.array([cat_agree[c] for c in cats])
    f = np.array([per_category[c]["f"] for c in cats])
    pr, sr = pearsonr(a, f), spearmanr(a, f)
    return {"n_categories": len(cats),
            "pearson_r": round(float(pr[0]), 3), "pearson_p": round(float(pr[1]), 4),
            "spearman_rho": round(float(sr[0]), 3), "spearman_p": round(float(sr[1]), 4)}


def cmd_strat_report(args: argparse.Namespace) -> None:
    """Stats of gold_test_strat + per-category F1 of the given models -> report.json.

    Every model is also scored on gold_test for contrast (category F1 std there
    is over the few categories with >= --min-category-docs documents).
    """
    from ecommerce_ner.evaluation import bootstrap_category_f, evaluate_detailed, load_gold_split
    from ecommerce_ner.model import EcommerceNERModel
    from ecommerce_ner.strata import demand_score, stratum_of

    gold = Path(args.gold_dir)
    work = Path(args.work_dir)
    items = load_gold_split(STRAT_SPLIT, gold)
    by_cat: Dict[str, List[Dict]] = defaultdict(list)
    for it in items:
        by_cat[stratum_of(it["category"])].append(it)   # same keys as evaluate_detailed's per_category

    def agreement(rows: List[Dict]) -> Dict:
        ag = [r["llm_agreement"] for r in rows if r.get("llm_agreement") is not None]
        if not ag:
            return {"n": 0}
        return {"mean_span_f1": round(sum(ag) / len(ag), 4),
                "exact_match_rate": round(sum(x == 1.0 for x in ag) / len(ag), 4), "n": len(ag)}

    categories = {}
    for cat, rows in sorted(by_cat.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        labs = Counter(e[2] for r in rows for e in r["entities"])
        categories[cat] = {"records": len(rows), "spans": sum(labs.values()), "spans_per_label": dict(labs),
                           "needs_review": sum(r["needs_review"] for r in rows),
                           "pass_agreement": agreement(rows)}
    labels = Counter(e[2] for it in items for e in it["entities"])
    report: Dict = {
        "split": STRAT_SPLIT, "records": len(items), "n_categories": len(by_cat),
        "n_categories_ge_min_docs": sum(len(v) >= args.min_category_docs for v in by_cat.values()),
        "min_category_docs": args.min_category_docs,
        "spans": sum(labels.values()), "spans_per_label": dict(labels),
        "needs_review": sum(it["needs_review"] for it in items),
        "unaligned_mentions": sum(len(it.get("unaligned_mentions") or []) for it in items),
        "pass_agreement": agreement(items),
        "categories": categories,
    }
    for name in ("prepare.json", "finalize_report.json"):
        if (work / name).exists():
            report[name.split(".")[0]] = json.loads((work / name).read_text(encoding="utf-8"))

    test = load_gold_split("test", gold)
    demand = {it["parent_asin"]: demand_score(it.get("rating_number"), it.get("category")) for it in items}
    test_demand = gold_test_demand(test, gold)
    near_keys = gold_near_dup_keys(gold)
    near_ids = {it["parent_asin"] for it in items if near_dup_key(it["text"]) in near_keys}
    clean = [it for it in items if it["parent_asin"] not in near_ids]
    report["near_dup_of_gold"] = {
        "key": f"letters-only lower-cased {NEAR_DUP_CHARS}-char title prefix shared with a gold train/dev/test title",
        "n": len(near_ids), "ids": sorted(near_ids)}
    report["caveats"] = [
        "Labels are unreviewed LLM labels (two passes, pass A kept): "
        f"{report['needs_review']}/{len(items)} records are needs_review and mean pass agreement is "
        f"{report['pass_agreement'].get('mean_span_f1')} (main gold set: 0.921). Per-category F1 and "
        "category F1 std therefore include label noise; see agreement_vs_f1 and the bootstrap CIs.",
        f"{len(near_ids)} titles are near-duplicates of gold titles (near_dup_of_gold); "
        "ents_f_excl_near_dup scores the set without them.",
    ]
    cat_agree = {c: v["pass_agreement"].get("mean_span_f1") for c, v in categories.items()}
    report["models"] = {}
    for model_dir in args.models:
        if not Path(model_dir).exists():
            print(f"skip {model_dir}: not found")
            continue
        model = EcommerceNERModel.load(model_dir)
        m = evaluate_detailed(model, items, min_category_docs=args.min_category_docs, demand=demand, per_doc=True)
        boot = bootstrap_category_f(m.pop("per_doc"), n_boot=args.n_boot, seed=args.boot_seed,
                                    min_category_docs=args.min_category_docs)
        t = evaluate_detailed(model, test, min_category_docs=args.min_category_docs, demand=test_demand)
        keys = ("ents_p", "ents_r", "ents_f", "macro_f", "category_f_std", "category_f_min",
                "n_categories_scored", "n_docs") + (("demand_weighted_f",) if test_demand else ())
        m["bootstrap_ci95"] = boot
        m["agreement_vs_f1"] = agreement_vs_f1(cat_agree, m["per_category"], args.min_category_docs)
        m["ents_f_excl_near_dup"] = evaluate_detailed(model, clean)["ents_f"] if near_ids else m["ents_f"]
        report["models"][Path(model_dir).name] = {
            "test_strat": m,
            "gold_test": {k: t[k] for k in keys},
        }
        sd = boot["category_f_std"]
        print(f"{Path(model_dir).name}: strat F1 {m['ents_f']:.4f} macro {m['macro_f']:.4f} "
              f"cat-std {m['category_f_std']:.4f} [{sd['lo']:.3f}, {sd['hi']:.3f}] over "
              f"{m['n_categories_scored']} categories | agreement~F1 r={m['agreement_vs_f1']['pearson_r']} | "
              f"gold_test F1 {t['ents_f']:.4f} cat-std {t['category_f_std']:.4f} over {t['n_categories_scored']}")
    out = work / "report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if report["models"]:
        names = list(report["models"])
        print("\n| Category | Docs | Pass agreement | " + " | ".join(names) + " |")
        print("|---|---|---|" + "---|" * len(names))
        for cat, v in categories.items():
            cells = []
            for n in names:
                ms = report["models"][n]["test_strat"]
                f = ms["per_category"].get(cat, {}).get("f", float("nan"))
                ci = ms["bootstrap_ci95"]["per_category"].get(cat)
                cells.append(f"{f:.3f}" + (f" [{ci['lo']:.2f}, {ci['hi']:.2f}]" if ci else ""))
            ag = v["pass_agreement"].get("mean_span_f1")
            print(f"| {cat} | {v['records']} | {ag} | " + " | ".join(cells) + " |")
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    default_out = str(PipelineConfig().output_dir / "gold")

    p = sub.add_parser("prepare", help="select records and splits")
    p.add_argument("--csv", default="products.csv")
    p.add_argument("--out-dir", default=default_out)
    p.add_argument("--n-random", type=int, default=6000)
    p.add_argument("--random-test", type=int, default=380)
    p.add_argument("--random-dev", type=int, default=380)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--text-field", default="title", choices=["title", "full"],
                   help="full = title | features | description (Phase 4 extraction scope)")
    p.add_argument("--max-chars", type=int, default=1000, help="truncate full text to this length")
    p.set_defaults(func=cmd_prepare)

    default_work = str(PipelineConfig().output_dir / "gold_strat_work")
    ps = sub.add_parser("prepare-strat", help="category-stratified test sample, disjoint from gold")
    ps.add_argument("--csv", default="products.csv")
    ps.add_argument("--gold-dir", default=default_out, help="gold splits to exclude (asins + titles)")
    ps.add_argument("--out-dir", default=default_work)
    ps.add_argument("--min-corpus", type=int, default=60, help="include categories with >= this many corpus rows")
    ps.add_argument("--per-category", type=int, default=40)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--exclude-near-dup", action="store_true",
                    help="also exclude titles whose near_dup_key matches a gold title (default: count only)")
    ps.set_defaults(func=cmd_prepare_strat)

    f = sub.add_parser("finalize", help="align + merge raw LLM output into gold splits")
    f.add_argument("--out-dir", default=default_out, help="where gold_<split>.{json,spacy} are written")
    f.add_argument("--work-dir", default=None, help="inputs + raw_pass_{a,b}.jsonl (default: --out-dir)")
    f.add_argument("--inputs", default="gold_inputs.jsonl", help="input JSONL name inside --work-dir")
    f.add_argument("--only-split", default=None,
                   help=f"write only this split (e.g. {STRAT_SPLIT}); report goes to <work-dir>/finalize_report.json")
    f.add_argument("--meta", default="strat_meta.jsonl",
                   help="optional per-id metadata JSONL in --work-dir (rating_number copied onto items)")
    f.set_defaults(func=cmd_finalize)

    r = sub.add_parser("strat-report", help="stats + model per-category F1 on gold_test_strat")
    r.add_argument("--gold-dir", default=default_out)
    r.add_argument("--work-dir", default=default_work)
    r.add_argument("--models", nargs="*", default=["models/ner_gold", "models/ner_latest"])
    r.add_argument("--min-category-docs", type=int, default=10)
    r.add_argument("--n-boot", type=int, default=1000, help="document-level bootstrap resamples")
    r.add_argument("--boot-seed", type=int, default=0)
    r.set_defaults(func=cmd_strat_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
