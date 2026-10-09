#!/usr/bin/env python
"""Phase 4 exit gate: gold F1 for the TECH_SPEC label and for description text.

Data (built with scripts/llm_gold/subset_tools.py + annotate.py + gold_data.py finalize):
    data_processed/gold_ext/gold_{train_subset,dev,test}.json   6 labels (TECH_SPEC), titles
    data_processed/gold_full/gold_{train_subset,dev,test}.json  5 labels, title | features | description
Both re-annotate the gold dev (499) + test (500) ids and a seeded 1,500-id subset of gold train.

    python experiments/phase4_eval.py train [--models ext ctrl_ext ctrl_gold full] [--seeds 42 43 44] [--workers 2]
    python experiments/phase4_eval.py eval      # -> data_processed/experiments/phase4/phase4.{json,md}

Description-text experiment (annotator-controlled):
    data_processed/gold_full/       title | features | description, annotated by Qwen3.5-9B (passes a + b)
    data_processed/gold_title_9b/   the TITLES of the gold dev + test ids annotated by the same 9B (passes a + b),
                                    the same-annotator control: the title gold (data_processed/gold) is Qwen3.6-35B-A3B
`eval` scores ner_gold, the 1,500-title control and ner_full_gold on gold_full test, on the 35B title
test and on the 9B title test, so the annotator effect and the text effect can be told apart.

Seed 42 writes the paths below; other seeds go to <data dir>/seed_models/<name>_s<seed>.
Dropout noise alone moves F1 by about 0.01 (docs/STUDY.md), so the TECH_SPEC-vs-control
comparison is also reported paired by seed. Training skips models that already exist.

Models (all: en_core_web_sm base, 15 epochs, patience 4, seed 42, early stopping on the matching dev):
    ext        models/ner_ext_gold         EntityTaxonomy(extended=True) on gold_ext train_subset
    ctrl_ext   <gold_ext>/control_models/ner_base5_ext1500
               5-label control: the same 1,500 gold_ext items with TECH_SPEC spans dropped
               (isolates the effect of adding the label; same texts, same annotation run)
    ctrl_gold  <gold_ext>/control_models/ner_base5_gold1500
               5-label control: the original title gold for the same 1,500 ids
               (isolates training-set size against models/ner_gold, 6,195 titles)
    full       models/ner_full_gold        5 labels on gold_full train_subset

Base-label comparisons score only the 5 base labels: gold spans and predictions
of other labels (TECH_SPEC) are dropped before matching, so a model that also
predicts TECH_SPEC is neither rewarded nor penalised for it. Gold spans are
snapped to the model's tokens exactly as in ``evaluation.evaluate_detailed``.

Full text is ``title | features | description``; spans ending inside the title
are scored as the title part and the rest as the description part.
"""

import argparse
import datetime
import importlib.util
import json
import logging
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logger = logging.getLogger("phase4")

DATA = ROOT / "data_processed"
GOLD = DATA / "gold"
GOLD_EXT = DATA / "gold_ext"
GOLD_FULL = DATA / "gold_full"
GOLD_TITLE_9B = DATA / "gold_title_9b"
OUT = DATA / "experiments" / "phase4"
SUBSET = "train_subset"
SPEC = "TECH_SPEC"
PRIMARY_SEED = 42

Span = Tuple[int, int, str]


def _base_labels() -> List[str]:
    from ecommerce_ner.config import EntityTaxonomy
    return EntityTaxonomy().base_labels


def _ext_labels() -> List[str]:
    from ecommerce_ner.config import EntityTaxonomy
    return EntityTaxonomy(extended=True).all_labels


# --------------------------------------------------------------------------- data

def load_split(directory: Path, split: str) -> Optional[List[Dict[str, Any]]]:
    path = Path(directory) / f"gold_{split}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def drop_labels(items: Iterable[Dict[str, Any]], labels: Set[str]) -> List[Dict[str, Any]]:
    """Copies of ``items`` without entities whose label is in ``labels``."""
    return [dict(it, entities=[e for e in it.get("entities", []) if _label(e) not in labels]) for it in items]


def restrict_ids(items: Iterable[Dict[str, Any]], ids: Set[str]) -> List[Dict[str, Any]]:
    return [it for it in items if it["parent_asin"] in ids]


def _label(ent) -> str:
    return ent["label"] if isinstance(ent, dict) else ent[2]


def title_boundaries(full_items: Sequence[Dict[str, Any]], title_items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """parent_asin -> end offset of the title inside the full text.

    Only ids whose full text starts with the (stripped) title are mapped; the
    ``" | "`` separator after it is never part of an entity.
    """
    titles = {it["parent_asin"]: it["text"].strip() for it in title_items}
    out = {}
    for it in full_items:
        t = titles.get(it["parent_asin"])
        if t and it["text"].startswith(t):
            out[it["parent_asin"]] = len(t)
    return out


def part_of(span: Span, boundary: int) -> str:
    if span[1] <= boundary:
        return "title"
    return "description" if span[0] >= boundary else "straddle"


def title_part_spans(spans: Iterable[Span], boundary: int) -> Set[Span]:
    """The spans of a full-text annotation that lie inside the title (end <= boundary)."""
    return {tuple(s) for s in spans if part_of(tuple(s), boundary) == "title"}


def title_part_agreement(full_items: Sequence[Dict[str, Any]], title_items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Span agreement between the title part of a full-text annotation and an
    annotation of the title alone, on the ids whose full text starts with that exact title.

    With the same annotator on both sides this isolates the effect of extra
    context on the title labels. Also returns how many full-text spans lie in
    the description and how many straddle the boundary.
    """
    titles = {it["parent_asin"]: it for it in title_items}
    pairs, n_desc, n_straddle = [], 0, 0
    for it in full_items:
        t = titles.get(it["parent_asin"])
        if t is None or not it["text"].startswith(t["text"]):
            continue
        boundary = len(t["text"])
        spans = [(e[0], e[1], e[2]) for e in it["entities"]]
        n_desc += sum(part_of(s, boundary) == "description" for s in spans)
        n_straddle += sum(part_of(s, boundary) == "straddle" for s in spans)
        pairs.append((title_part_spans(spans, boundary), {(e[0], e[1], e[2]) for e in t["entities"]}))
    return {**corpus_span_f1(pairs), "n_records": len(pairs), "n_description_spans": n_desc,
            "n_straddling_spans": n_straddle}


# --------------------------------------------------------------------------- scoring

def _prf(tp: float, fp: float, fn: float) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def match_counts(pred_gold: Iterable[Tuple[Set[Span], Set[Span], Optional[int]]],
                 labels: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, List[int]]]:
    """part -> label -> [tp, fp, fn] from (predicted, gold, title_boundary) triples.

    Parts: "all", plus "title"/"description"/"straddle" for documents with a
    boundary. Spans whose label is not in ``labels`` are ignored on both sides.
    """
    keep = set(labels) if labels else None
    counts: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for pred, gold, boundary in pred_gold:
        if keep is not None:
            pred = {s for s in pred if s[2] in keep}
            gold = {s for s in gold if s[2] in keep}
        for kind, spans in ((0, pred & gold), (1, pred - gold), (2, gold - pred)):
            for s in spans:
                counts["all"][s[2]][kind] += 1
                if boundary is not None:
                    counts[part_of(s, boundary)][s[2]][kind] += 1
    return counts


def summarize_counts(by_label: Mapping[str, Sequence[int]], labels: Sequence[str]) -> Dict[str, Any]:
    """Micro P/R/F1, macro F1 over labels with support, per-label P/R/F1."""
    tp = sum(v[0] for v in by_label.values())
    fp = sum(v[1] for v in by_label.values())
    fn = sum(v[2] for v in by_label.values())
    per = {lab: {**_prf(*by_label.get(lab, (0, 0, 0))), "support": int(sum(by_label.get(lab, (0, 0, 0))[::2]))}
           for lab in labels}
    present = [lab for lab in labels if per[lab]["support"] > 0]
    return {**{f"ents_{k}": v for k, v in _prf(tp, fp, fn).items()},
            "macro_f": round(sum(per[lab]["f"] for lab in present) / len(present), 4) if present else 0.0,
            "per_label": per, "n_gold": tp + fn, "n_pred": tp + fp}


DETAILED_KEYS = ("ents_p", "ents_r", "ents_f", "macro_f", "per_label", "raw_ents_p", "raw_ents_r", "raw_ents_f",
                 "n_gold_spans_raw", "gold_snap_altered_frac", "n_docs")


def compact_detailed(detailed: Mapping[str, Any]) -> Dict[str, Any]:
    """The ``evaluate_detailed`` fields phase 4 reports (no per-category tables)."""
    return {k: detailed[k] for k in DETAILED_KEYS if k in detailed}


def score(model, items: Sequence[Dict[str, Any]], labels: Sequence[str],
          boundaries: Optional[Mapping[str, int]] = None) -> Dict[str, Any]:
    """Score ``model`` on ``items`` restricted to ``labels`` (see module docstring)."""
    from ecommerce_ner.calibration import gold_spans_for
    from ecommerce_ner.evaluation import predict_spans

    keep = set(labels)
    preds = predict_spans(model, [it["text"] for it in items])
    triples = []
    for it, pred in zip(items, preds):
        ents = [e for e in it.get("entities", []) if _label(e) in keep]
        gold = gold_spans_for(model.nlp, it["text"], ents)
        triples.append((pred, gold, (boundaries or {}).get(it["parent_asin"])))
    counts = match_counts(triples, labels)
    out = summarize_counts(counts.get("all", {}), labels)
    out["n_docs"] = len(items)
    if boundaries:
        out["parts"] = {part: summarize_counts(counts[part], labels)
                        for part in ("title", "description", "straddle") if part in counts}
        out["n_docs_with_description"] = sum(
            1 for it in items if it["parent_asin"] in boundaries and len(it["text"]) > boundaries[it["parent_asin"]])
    return out


# --------------------------------------------------------------------------- annotation stats

def _gold_data():
    path = ROOT / "scripts" / "llm_gold" / "gold_data.py"
    spec = importlib.util.spec_from_file_location("gold_data_phase4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def corpus_span_f1(pairs: Iterable[Tuple[Set[Span], Set[Span]]]) -> Dict[str, Any]:
    """Per-label and overall corpus-level span F1 (= Dice) between two annotations."""
    inter, na, nb = Counter(), Counter(), Counter()
    for a, b in pairs:
        for s in a & b:
            inter[s[2]] += 1
        na.update(s[2] for s in a)
        nb.update(s[2] for s in b)
    labs = sorted(set(na) | set(nb))
    f = lambda i, x, y: round(2 * i / (x + y), 4) if x + y else None  # noqa: E731
    return {"overall": f(sum(inter.values()), sum(na.values()), sum(nb.values())),
            "per_label": {lab: {"f1": f(inter[lab], na[lab], nb[lab]), "n_a": na[lab], "n_b": nb[lab]}
                          for lab in labs}}


def annotation_stats(directory: Path, splits: Sequence[str] = (SUBSET, "dev", "test"),
                     focus_label: Optional[str] = None) -> Dict[str, Any]:
    """Label counts per split, pass a/b agreement per label, and (optionally) top
    ``focus_label`` strings, from a finalized subset gold dir."""
    report = json.loads((directory / "gold_report.json").read_text()) if (directory / "gold_report.json").exists() else {}
    out: Dict[str, Any] = {"finalize_report": {k: report.get(k) for k in ("stats", "label_counts", "pass_agreement", "splits")}}
    per_split, texts, focus = {}, Counter(), Counter()
    for split in splits:
        items = load_split(directory, split) or []
        labs = Counter(_label(e) for it in items for e in it["entities"])
        per_split[split] = {"records": len(items), "label_counts": dict(labs)}
        if focus_label:
            per_split[split][f"docs_with_{focus_label}"] = sum(
                any(_label(e) == focus_label for e in it["entities"]) for it in items)
            for it in items:
                focus.update(it["text"][e[0]:e[1]] for e in it["entities"] if _label(e) == focus_label)
    out["per_split"] = per_split
    if focus_label:
        out[f"top_{focus_label}_strings"] = focus.most_common(25)

    gd = _gold_data()
    inputs = {json.loads(l)["id"]: json.loads(l) for l in open(directory / "gold_inputs.jsonl", encoding="utf-8") if l.strip()}
    raw_a, raw_b = gd.load_raw(directory / "raw_pass_a.jsonl"), gd.load_raw(directory / "raw_pass_b.jsonl")
    pairs = []
    for i, rec in inputs.items():
        if i in raw_a and i in raw_b:
            sa, _ = gd.align_mentions(rec["text"], raw_a[i]["entities"])
            sb, _ = gd.align_mentions(rec["text"], raw_b[i]["entities"])
            pairs.append((set(sa), set(sb)))
    out["pass_agreement_corpus"] = {**corpus_span_f1(pairs), "n_records": len(pairs),
                                    "n_pass_a": len(raw_a), "n_pass_b": len(raw_b), "n_inputs": len(inputs)}
    return out


def base_label_shift(ext_dir: Path, ref_dir: Path, splits: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    """Agreement of the base-label spans in a re-annotation with the original gold
    on the same ids (how much the new prompt moved the 5 base labels)."""
    base = set(_base_labels())
    out = {}
    for split, ref_split in splits:
        new = {it["parent_asin"]: it for it in load_split(ext_dir, split) or []}
        ref = {it["parent_asin"]: it for it in load_split(ref_dir, ref_split) or []}
        pairs = [({tuple(e) for e in new[i]["entities"] if e[2] in base},
                  {tuple(e) for e in ref[i]["entities"] if e[2] in base})
                 for i in new if i in ref and new[i]["text"] == ref[i]["text"]]
        out[split] = {**corpus_span_f1(pairs), "n_records": len(pairs)}
    return out


# --------------------------------------------------------------------------- training

def _model_specs(ext_dir: Path, full_dir: Path, gold_dir: Path) -> Dict[str, Dict[str, Any]]:
    return {
        "ext": {"dir": ROOT / "models" / "ner_ext_gold", "extended": True, "seed_root": ext_dir / "seed_models",
                "data": lambda: (load_split(ext_dir, SUBSET), load_split(ext_dir, "dev"))},
        "ctrl_ext": {"dir": ext_dir / "control_models" / "ner_base5_ext1500", "extended": False,
                     "seed_root": ext_dir / "seed_models",
                     "data": lambda: (drop_labels(load_split(ext_dir, SUBSET), {SPEC}),
                                      drop_labels(load_split(ext_dir, "dev"), {SPEC}))},
        "ctrl_gold": {"dir": ext_dir / "control_models" / "ner_base5_gold1500", "extended": False,
                      "seed_root": ext_dir / "seed_models",
                      "data": lambda: (restrict_ids(load_split(gold_dir, "train"),
                                                    {it["parent_asin"] for it in load_split(ext_dir, SUBSET)}),
                                       load_split(gold_dir, "dev"))},
        "full": {"dir": ROOT / "models" / "ner_full_gold", "extended": False, "seed_root": full_dir / "seed_models",
                 "data": lambda: (load_split(full_dir, SUBSET), load_split(full_dir, "dev"))},
    }


def model_dir(spec: Dict[str, Any], seed: int, model_root: Optional[Path] = None) -> Path:
    """Where the model for (spec, seed) lives: the canonical dir for PRIMARY_SEED."""
    if seed == PRIMARY_SEED:
        return Path(model_root) / spec["dir"].name if model_root else spec["dir"]
    root = Path(model_root) / "seed_models" if model_root else spec["seed_root"]
    return root / f"{spec['dir'].name}_s{seed}"


def seed_dirs(spec: Dict[str, Any], model_root: Optional[Path] = None) -> Dict[int, Path]:
    """seed -> dir of every trained model of ``spec`` on disk (any seed)."""
    out = {}
    primary = model_dir(spec, PRIMARY_SEED, model_root)
    if (primary / "config.cfg").exists():
        out[PRIMARY_SEED] = primary
    root = Path(model_root) / "seed_models" if model_root else spec["seed_root"]
    prefix = f"{spec['dir'].name}_s"
    if root.exists():
        for d in root.iterdir():
            if d.name.startswith(prefix) and d.name[len(prefix):].isdigit() and (d / "config.cfg").exists():
                out[int(d.name[len(prefix):])] = d
    return dict(sorted(out.items()))


def _train_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    os.chdir(ROOT)
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [{job['name']}] %(name)s %(message)s")
    from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
    from ecommerce_ner.trainer import EcommerceNERTrainer

    config = PipelineConfig()
    config.taxonomy = EntityTaxonomy(extended=job["extended"])
    trainer = EcommerceNERTrainer(config=config)
    _, result = trainer.train(job["train"], val_data=job["dev"], n_epochs=job["epochs"],
                              output_dir=job["out_dir"], seed=job["seed"])
    return {"name": job["name"], "seed": job["seed"], "dir": job["out_dir"], "best_dev_f1": result["best_f1"],
            "epochs_run": len(result["history"]), "n_train": len(job["train"]), "n_dev": len(job["dev"]),
            "labels": config.taxonomy.all_labels}


def cmd_train(args: argparse.Namespace) -> None:
    specs = _model_specs(Path(args.ext_dir), Path(args.full_dir), Path(args.gold_dir))
    jobs = []
    for name in args.models:
        spec = specs[name]
        train, dev = spec["data"]()
        if not train or not dev:
            logger.warning("skip %s: training data missing", name)
            continue
        if args.limit:
            train, dev = train[:args.limit], dev[:args.limit]
        for seed in args.seeds:
            out_dir = model_dir(spec, seed, Path(args.model_root) if args.model_root else None)
            if (out_dir / "phase4_train.json").exists() and not args.force:
                logger.info("skip %s seed %d: %s exists (--force retrains)", name, seed, out_dir)
                continue
            jobs.append({"name": name, "extended": spec["extended"], "train": train, "dev": dev,
                         "epochs": args.epochs, "seed": seed, "out_dir": str(out_dir)})
    # One BLAS/OpenMP thread per worker process: parallelism is across models.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    # Each marker is written as soon as its job is done, so an interrupted run
    # resumes without retraining the finished models.
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs) or 1))) as pool:
        futures = [pool.submit(_train_worker, job) for job in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            Path(r["dir"], "phase4_train.json").write_text(json.dumps(r, indent=2))
            print(json.dumps(r), flush=True)


# --------------------------------------------------------------------------- evaluation

def _load_model(path: Path, extended: bool):
    from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
    from ecommerce_ner.model import EcommerceNERModel

    config = PipelineConfig()
    config.taxonomy = EntityTaxonomy(extended=extended)
    return EcommerceNERModel.load(path, config=config)


def _train_info(path: Path) -> Dict[str, Any]:
    meta = json.loads((path / "ner_metadata.json").read_text()) if (path / "ner_metadata.json").exists() else {}
    md = meta.get("metadata", {})
    return {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
            "labels": meta.get("labels"), "train_samples": md.get("train_samples"),
            "best_epoch": md.get("epoch"), "best_dev_f1": md.get("val_f1")}


def evaluate_all(ext_dir: Path, full_dir: Path, gold_dir: Path, model_root: Optional[Path] = None,
                 title9b_dir: Path = GOLD_TITLE_9B) -> Dict[str, Any]:
    from ecommerce_ner.evaluation import evaluate_detailed

    base, ext_labels = _base_labels(), _ext_labels()
    specs = _model_specs(ext_dir, full_dir, gold_dir)
    paths = {name: (model_root / s["dir"].name if model_root else s["dir"]) for name, s in specs.items()}
    paths["ner_gold"] = ROOT / "models" / "ner_gold"
    extended = {"ext": True}
    available = {n: p for n, p in paths.items() if (p / "config.cfg").exists()}
    models = {n: _load_model(p, extended.get(n, False)) for n, p in available.items()}
    out: Dict[str, Any] = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                           "models": {n: _train_info(p) for n, p in available.items()},
                           "missing_models": sorted(set(paths) - set(available))}

    gold_test = load_split(gold_dir, "test")
    ext_test = load_split(ext_dir, "test")
    if ext_test is not None:
        ext: Dict[str, Any] = {"annotation": annotation_stats(ext_dir, focus_label=SPEC),
                               "base_label_shift_vs_gold": base_label_shift(
                                   ext_dir, gold_dir, [(SUBSET, "train"), ("dev", "dev"), ("test", "test")])}
        if "ext" in models:
            ext["ner_ext_gold_detailed"] = evaluate_detailed(models["ext"], ext_test, labels=ext_labels)
            ext["ner_ext_gold_6label"] = score(models["ext"], ext_test, ext_labels)
        ext["base5"] = {}
        for name in ("ner_gold", "ext", "ctrl_ext", "ctrl_gold"):
            if name in models:
                ext["base5"][name] = {"gold_ext_test": score(models[name], ext_test, base),
                                      "gold_test": score(models[name], gold_test, base)}
        ext["seeds"] = seed_comparison(specs, ("ext", "ctrl_ext", "ctrl_gold"), ext_test, base, model_root,
                                       reference="ctrl_ext")
        out["ext"] = ext
    else:
        out["ext"] = {"status": "missing", "reason": f"{ext_dir}/gold_test.json not found"}

    full_test = load_split(full_dir, "test")
    if full_test is not None:
        out["full"] = evaluate_full(full_dir, title9b_dir, gold_dir, full_test, gold_test, models, specs, base, model_root)
    else:
        # A blocked build leaves full_dir/status.json explaining why (e.g. the
        # CSV has no features/description text, so full text == title).
        status = Path(full_dir) / "status.json"
        out["full"] = {"status": "missing", "reason": f"{full_dir}/gold_test.json not found"}
        if status.exists():
            out["full"].update(json.loads(status.read_text(encoding="utf-8")))
    return out


FULL_MODELS = ("ner_gold", "ctrl_gold", "full")
FULL_TESTS = {"gold_full_test": "full text, 9B gold", "title_35b_test": "titles, 35B gold (data_processed/gold)",
              "title_9b_test": "titles, 9B gold (same annotator as the full text)",
              "title_35b_matched": "titles, 35B gold, only the ids of the 9B title test (same documents as title_9b_test)"}


def evaluate_full(full_dir: Path, title9b_dir: Path, gold_dir: Path, full_test: Sequence[Dict[str, Any]],
                  title35_test: Sequence[Dict[str, Any]], models: Mapping[str, Any],
                  specs: Dict[str, Dict[str, Any]], labels: Sequence[str],
                  model_root: Optional[Path] = None) -> Dict[str, Any]:
    """Description-text experiment: annotation stats of both 9B sets, the 9B-vs-35B title
    agreement, every model on every test set (``evaluate_detailed``), the title/description
    split of the full text, and seed-paired comparisons of ner_full_gold with the title control."""
    from ecommerce_ner.evaluation import evaluate_detailed

    full: Dict[str, Any] = {"annotation": annotation_stats(full_dir)}
    bounds = title_boundaries(full_test, title35_test)
    full["n_docs_with_description"] = sum(len(it["text"]) > bounds.get(it["parent_asin"], 10**9) for it in full_test)
    tests: Dict[str, Sequence[Dict[str, Any]]] = {"gold_full_test": full_test, "title_35b_test": title35_test}
    title9b_test = load_split(title9b_dir, "test")
    if title9b_test is not None:
        tests["title_9b_test"] = title9b_test
        if len(title9b_test) != len(title35_test):
            # 9B annotation incomplete (failed records or a run still in progress): also score the 35B gold
            # on exactly the ids the 9B test has, so the two annotators are compared on the same documents.
            tests["title_35b_matched"] = restrict_ids(title35_test, {it["parent_asin"] for it in title9b_test})
        full["title_9b"] = {
            "annotation": annotation_stats(title9b_dir, splits=("dev", "test")),
            "agreement_vs_35b": base_label_shift(title9b_dir, gold_dir, [("dev", "dev"), ("test", "test")]),
            "full_text_title_part_vs_title_9b": {
                split: title_part_agreement(load_split(full_dir, split) or [], load_split(title9b_dir, split) or [])
                for split in ("dev", "test")},
        }
    else:
        full["title_9b"] = {"status": "missing", "reason": f"{title9b_dir}/gold_test.json not found"}
    full["tests"] = {k: {"description": FULL_TESTS[k], "n_docs": len(v)} for k, v in tests.items()}

    full["eval"] = {}
    for name in FULL_MODELS:
        if name not in models:
            continue
        full["eval"][name] = {}
        for tname, items in tests.items():
            row = compact_detailed(evaluate_detailed(models[name], items, labels=labels))
            if tname == "gold_full_test":
                row["parts"] = score(models[name], items, labels, boundaries=bounds)["parts"]
            full["eval"][name][tname] = row
    full["seeds"] = {tname: seed_comparison(specs, ("ctrl_gold", "full"), items, labels, model_root,
                                            reference="ctrl_gold")
                     for tname, items in tests.items()}
    return full


def seed_comparison(specs: Dict[str, Dict[str, Any]], names: Sequence[str], items: Sequence[Dict[str, Any]],
                    labels: Sequence[str], model_root: Optional[Path] = None,
                    reference: Optional[str] = None) -> Dict[str, Any]:
    """Base-label micro/macro F1 of every seed of each model; mean ± 95% CI and,
    against ``reference``, the seed-paired difference (Wilcoxon)."""
    from ecommerce_ner.study_stats import mean_ci, paired_wilcoxon

    per: Dict[str, Dict[int, Dict[str, float]]] = {}
    for name in names:
        for seed, path in seed_dirs(specs[name], model_root).items():
            model = _load_model(path, specs[name]["extended"])
            s = score(model, items, labels)
            row = {"micro_f": s["ents_f"], "macro_f": s["macro_f"]}
            if specs[name]["extended"]:
                row["tech_spec_f"] = score(model, items, labels=[SPEC])["ents_f"]
            per.setdefault(name, {})[seed] = row
    out: Dict[str, Any] = {"per_seed": per, "summary": {}}
    for name, runs in per.items():
        out["summary"][name] = {}
        for metric in next(iter(runs.values())):
            m, half, sd = mean_ci([r[metric] for r in runs.values()])
            out["summary"][name][metric] = {"mean": round(m, 4), "ci95": None if half != half else round(half, 4),
                                            "std": round(sd, 4), "n_seeds": len(runs)}
    if reference and reference in per:
        out["paired_vs_" + reference] = {}
        for name in per:
            common = sorted(set(per[name]) & set(per[reference]))
            if name == reference or len(common) < 2:
                continue
            out["paired_vs_" + reference][name] = {
                metric: paired_wilcoxon([per[name][s][metric] for s in common],
                                        [per[reference][s][metric] for s in common])
                for metric in ("micro_f", "macro_f")}
    return out


# --------------------------------------------------------------------------- report

def _row(name: str, s: Dict[str, Any], labels: Sequence[str]) -> str:
    cells = [f"{s['ents_p']:.3f}", f"{s['ents_r']:.3f}", f"**{s['ents_f']:.3f}**", f"{s['macro_f']:.3f}"]
    cells += [f"{s['per_label'][lab]['f']:.3f}" if s["per_label"][lab]["support"] else "n/a" for lab in labels]
    return f"| {name} | " + " | ".join(cells) + " |"


def _table(rows: List[Tuple[str, Dict[str, Any]]], labels: Sequence[str]) -> List[str]:
    head = ["| model | P | R | micro F1 | macro F1 | " + " | ".join(labels) + " |",
            "|---|" + "---|" * (4 + len(labels))]
    return head + [_row(n, s, labels) for n, s in rows]


NAMES = {"ner_gold": "ner_gold (6,195 titles)", "ext": "ner_ext_gold (1,500, 6 labels)",
         "ctrl_ext": "control: gold_ext 1,500 minus TECH_SPEC", "ctrl_gold": "control: 35B title gold, same 1,500 ids",
         "full": "ner_full_gold (1,500 full texts)"}


def _seed_lines(seeds: Optional[Dict[str, Any]], test_name: str) -> List[str]:
    if not seeds or not seeds.get("summary"):
        return []
    fmt = lambda c: f"{c['mean']:.3f}" + (f" ± {c['ci95']:.3f}" if c.get("ci95") is not None else "")  # noqa: E731
    md = [f"### Across training seeds (5 base labels, {test_name}; mean ± 95% CI)", "",
          "| model | seeds | micro F1 | macro F1 | TECH_SPEC F1 |", "|---|---|---|---|---|"]
    for name, s in seeds["summary"].items():
        md.append(f"| {NAMES.get(name, name)} | {s['micro_f']['n_seeds']} | {fmt(s['micro_f'])} | {fmt(s['macro_f'])} | "
                  + (fmt(s["tech_spec_f"]) if "tech_spec_f" in s else "") + " |")
    for key, comp in seeds.items():
        if not key.startswith("paired_vs_"):
            continue
        for name, metrics in comp.items():
            m = metrics["micro_f"]
            md.append("")
            md.append(f"Paired by seed, {NAMES.get(name, name)} minus {NAMES.get(key[10:], key[10:])}: "
                      f"micro F1 {m['mean_diff']:+.4f} (95% CI ± {m['ci95']:.4f}, Wilcoxon p = {m['p_value']:.3f}, "
                      f"{m['n_pairs']} seeds); macro F1 {metrics['macro_f']['mean_diff']:+.4f}.")
    return md + [""]


def _fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _title_gold_agreement() -> str:
    """" (35B title gold: mean per-record span F1 X)" read from data_processed/gold, or empty."""
    try:
        f1 = json.loads((GOLD / "gold_report.json").read_text())["pass_agreement"]["mean_span_f1"]
        return f" (35B title gold: mean per-record span F1 {f1})"
    except (OSError, KeyError, ValueError):
        return ""


def caveat_paragraph(full: Dict[str, Any]) -> str:
    """The annotator caveat, with the control numbers filled in when they exist."""
    text = ("**Caveat: annotator difference.** The title gold (`data_processed/gold`, TECH_SPEC gold, `gold_ext`) was "
            "labelled by Qwen3.6-35B-A3B; the full-text gold (`gold_full`) was labelled by the weaker Qwen3.5-9B, so "
            "any title-versus-description comparison across those sets mixes the text effect with an annotator "
            "effect (and the 9B passes agree less with each other than the 35B passes did, see the pass a vs b "
            f"figures{_title_gold_agreement()}, although full texts are also longer and harder to label). "
            "Neither gold is a human gold set; F1 is agreement with an LLM annotator.")
    t9 = full.get("title_9b", {})
    ag = t9.get("agreement_vs_35b")
    if not ag:
        return text + " The same-annotator control (9B re-annotation of the title test ids) is not available yet."
    split_f = ", ".join(f"{k} {_fmt(v['overall'])}" for k, v in ag.items())
    text += (f" Control: the 9B re-annotated the titles of the dev and test ids alone (`data_processed/gold_title_9b`); "
             f"its span F1 against the 35B title gold on the same ids is {split_f} (corpus level, 5 labels), so a "
             "9B-annotated test set is itself a different target than the 35B one.")
    ev = full.get("eval", {})
    n9, n35 = (full.get("tests", {}).get(k, {}).get("n_docs") for k in ("title_9b_test", "title_35b_test"))
    if n9 and n35 and n9 != n35:
        text += (f" **The 9B title control covers only {n9} of the {n35} test titles, so everything involving "
                 "`title_9b_test` is a small-sample estimate (the 35B gold is rescored on the same ids as "
                 "`title_35b_matched`).**")
    ref = "title_35b_matched" if "title_35b_matched" in ev.get("full", {}) else "title_35b_test"
    if "full" in ev and ref in ev["full"] and "title_9b_test" in ev["full"]:
        f35, f9 = ev["full"][ref]["ents_f"], ev["full"]["title_9b_test"]["ents_f"]
        text += (f" ner_full_gold (trained on 9B full-text labels) scores {_fmt(f9)} on the 9B title test but "
                 f"{_fmt(f35)} on the same titles with 35B labels")
        if "ctrl_gold" in ev and ref in ev["ctrl_gold"] and "title_9b_test" in ev["ctrl_gold"]:
            c35, c9 = ev["ctrl_gold"][ref]["ents_f"], ev["ctrl_gold"]["title_9b_test"]["ents_f"]
            text += (f"; the 35B-title-trained control on the same 1,500 ids scores {_fmt(c35)} on the 35B and "
                     f"{_fmt(c9)} on the 9B labels. Compare the models on one gold at a time: full minus control is "
                     f"{f35 - c35:+.3f} against the 35B gold and {f9 - c9:+.3f} against the 9B gold; a gap that is "
                     "negative against the 35B gold but about zero against the 9B gold is an annotator effect, "
                     "not evidence that description text hurts title performance")
        text += "."
    part = ev.get("full", {}).get("gold_full_test", {}).get("parts", {})
    if part.get("title") and part.get("description"):
        text += (f" On the full-text test, ner_full_gold scores {_fmt(part['title']['ents_f'])} on the title part and "
                 f"{_fmt(part['description']['ents_f'])} on the description part (9B gold on both parts).")
    return text


def _render_full(full: Dict[str, Any], base: Sequence[str]) -> List[str]:
    md = [f"{full['n_docs_with_description']} of the test documents have text beyond the title. "
          "Full text is `title | features | description` (Amazon Reviews 2023 metadata, at most 1,000 characters).", ""]
    ann = full["annotation"]
    fin = ann.get("finalize_report") or {}
    stats = fin.get("stats") or {}
    md += ["### Annotation (`gold_full`, Qwen3.5-9B, 5 labels)", "",
           "| split | records | " + " | ".join(base) + " |", "|---|---|" + "---|" * len(base)]
    for split, v in ann["per_split"].items():
        md.append(f"| {split} | {v['records']} | " + " | ".join(str(v["label_counts"].get(lab, 0)) for lab in base) + " |")
    pa = ann["pass_agreement_corpus"]
    pfin = fin.get("pass_agreement") or {}
    md += ["", f"Pass a vs b ({pa['n_records']} records): corpus span F1 {_fmt(pa['overall'])}, mean per-record span F1 "
           f"{pfin.get('mean_span_f1')}, exact-match rate {pfin.get('exact_match_rate')}. needs_review "
           f"{stats.get('needs_review')} of {stats.get('records')}; unaligned mentions {stats.get('unaligned_mentions')} "
           f"(pass b {stats.get('unaligned_mentions_pass_b')}); token-misaligned spans {stats.get('token_misaligned_spans')}; "
           f"records missing pass a {stats.get('missing_pass_a')}.", ""]
    t9 = full.get("title_9b", {})
    if t9.get("annotation"):
        a9 = t9["annotation"]
        md += ["### Same-annotator control (`gold_title_9b`: titles of the dev/test ids, Qwen3.5-9B)", "",
               "| split | records | " + " | ".join(base) + " |", "|---|---|" + "---|" * len(base)]
        for split, v in a9["per_split"].items():
            md.append(f"| {split} | {v['records']} | " + " | ".join(str(v["label_counts"].get(lab, 0)) for lab in base) + " |")
        p9 = a9["pass_agreement_corpus"]
        f9 = a9.get("finalize_report", {}).get("pass_agreement") or {}
        md += ["", f"Pass a vs b ({p9['n_records']} records): corpus span F1 {_fmt(p9['overall'])}, mean per-record "
               f"span F1 {f9.get('mean_span_f1')}.", "",
               "9B vs 35B on the same titles (corpus span F1, 5 labels):", "",
               "| split | records | overall | " + " | ".join(base) + " |", "|---|---|---|" + "---|" * len(base)]
        for split, v in t9["agreement_vs_35b"].items():
            md.append(f"| {split} | {v['n_records']} | {_fmt(v['overall'])} | " + " | ".join(
                _fmt(v["per_label"].get(lab, {}).get("f1")) for lab in base) + " |")
        md.append("")
        ctx = t9.get("full_text_title_part_vs_title_9b", {})
        if ctx:
            md += ["Same annotator, title alone vs the title part of the full text (corpus span F1; "
                   "effect of context on the title labels): " + ", ".join(
                       f"{k} {_fmt(v['overall'])} ({v['n_records']} records, {v['n_description_spans']} description spans)"
                       for k, v in ctx.items()) + ".", ""]
    else:
        md += [f"Same-annotator control not available: {t9.get('reason')}.", ""]

    ev = full.get("eval", {})
    labels_tbl = list(base)
    for tname, desc in FULL_TESTS.items():
        rows = [(NAMES.get(n, n), ev[n][tname]) for n in FULL_MODELS if n in ev and tname in ev[n]]
        if not rows:
            continue
        md += [f"### 5 base labels on {tname} ({desc}; {full['tests'][tname]['n_docs']} docs)", ""]
        md += _table(rows, labels_tbl)
        md += ["", "Raw (unsnapped) gold micro F1 (`raw_ents_f`): " + ", ".join(
            f"{NAMES.get(n, n)} {_fmt(r['raw_ents_f'])}" for n, r in rows) + ". Share of gold spans altered by token "
            "snapping: " + ", ".join(f"{NAMES.get(n, n)} {_fmt(r['gold_snap_altered_frac'])}" for n, r in rows) + ".", ""]
    prow = []
    for n in FULL_MODELS:
        for part, s in ev.get(n, {}).get("gold_full_test", {}).get("parts", {}).items():
            prow.append((f"{NAMES.get(n, n)}: {part} part", s))
    if prow:
        md += ["### Title part vs description part of the full text (gold_full test, 9B gold)", "",
               "A span is in the title part when it ends inside the title, in the description part when it starts "
               "after it; the few spans crossing the boundary are listed as straddle.", ""]
        md += _table(prow, labels_tbl) + [""]
    for tname, seeds in full.get("seeds", {}).items():
        md += _seed_lines(seeds, tname)
    md += [caveat_paragraph(full), ""]
    return md


def render_markdown(res: Dict[str, Any]) -> str:
    base, ext_labels = _base_labels(), _ext_labels()
    md = ["# Phase 4: TECH_SPEC and description text", "",
          f"Generated {res['generated_at']} by `experiments/phase4_eval.py`. All F1 is agreement with "
          "LLM gold, exact span + label match on the model's tokens (gold snapped to tokens). The TECH_SPEC "
          "and title gold is Qwen3.6-35B-A3B; the description-text gold and the 9B title control are "
          "Qwen3.5-9B (see the caveat in the description section).", ""]
    ext = res.get("ext", {})
    md += ["## TECH_SPEC (titles, `data_processed/gold_ext/`)", ""]
    if ext.get("status") == "missing":
        md += [f"Not available: {ext['reason']}.", ""]
    else:
        ann = ext["annotation"]
        md += ["| split | records | TECH_SPEC spans | docs with TECH_SPEC |", "|---|---|---|---|"]
        for split, v in ann["per_split"].items():
            md.append(f"| {split} | {v['records']} | {v['label_counts'].get(SPEC, 0)} | {v.get('docs_with_' + SPEC, 0)} |")
        pa = ann["pass_agreement_corpus"]
        fin = (ann["finalize_report"] or {}).get("pass_agreement") or {}
        md += ["", f"Pass a vs b ({pa['n_records']} records): corpus span F1 {pa['overall']}, "
               f"TECH_SPEC {pa['per_label'].get(SPEC, {}).get('f1')}; mean per-record span F1 "
               f"{fin.get('mean_span_f1')}, exact-match rate {fin.get('exact_match_rate')}.", ""]
        top = ann.get(f"top_{SPEC}_strings", [])[:12]
        if top:
            md += ["Most frequent TECH_SPEC strings: " + ", ".join(f"`{t}` ({n})" for t, n in top) + ".", ""]
        shift = ext.get("base_label_shift_vs_gold", {})
        if shift:
            md += ["Base-label spans in gold_ext vs the original title gold, same ids (corpus span F1): " +
                   ", ".join(f"{k} {v['overall']}" for k, v in shift.items()) + ".", ""]
        if "ner_ext_gold_6label" in ext:
            md += ["### ner_ext_gold on gold_ext test (all 6 labels)", ""]
            md += _table([("ner_ext_gold", ext["ner_ext_gold_6label"])], ext_labels)
            s = ext["ner_ext_gold_6label"]["per_label"][SPEC]
            md += ["", f"TECH_SPEC: P {s['p']:.3f} / R {s['r']:.3f} / F1 {s['f']:.3f} (support {s['support']}).", ""]
        if ext.get("base5"):
            for key, title in (("gold_ext_test", "gold_ext test"), ("gold_test", "original title gold test")):
                md += [f"### 5 base labels on {title}", ""]
                md += _table([(NAMES.get(n, n), v[key]) for n, v in ext["base5"].items()], base)
                md.append("")
        md += _seed_lines(ext.get("seeds"), "gold_ext test")
    full = res.get("full", {})
    md += ["## Description text (`data_processed/gold_full/`)", ""]
    if full.get("status"):  # missing or blocked
        md += [f"Not available ({full['status']}): {full['reason'].rstrip('.')}.", ""]
        if full.get("evidence"):
            md += ["Evidence: " + "; ".join(f"{k} = {v}" for k, v in full["evidence"].items()) + ".", ""]
        if full.get("to_unblock"):
            md += ["To unblock: " + full["to_unblock"], ""]
    else:
        md += _render_full(full, base)
    return "\n".join(md) + "\n"


def cmd_eval(args: argparse.Namespace) -> None:
    res = evaluate_all(Path(args.ext_dir), Path(args.full_dir), Path(args.gold_dir),
                       Path(args.model_root) if args.model_root else None, Path(args.title9b_dir))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase4.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "phase4.md").write_text(render_markdown(res), encoding="utf-8")
    print(f"wrote {out / 'phase4.json'} and {out / 'phase4.md'}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ext-dir", default=str(GOLD_EXT))
    parser.add_argument("--full-dir", default=str(GOLD_FULL))
    parser.add_argument("--gold-dir", default=str(GOLD))
    parser.add_argument("--title9b-dir", default=str(GOLD_TITLE_9B))
    parser.add_argument("--model-root", default=None,
                        help="put/read every Phase 4 model under this dir (smoke runs); default: the paths above")
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train the Phase 4 models")
    t.add_argument("--models", nargs="+", default=["ext", "ctrl_ext", "ctrl_gold", "full"],
                   choices=["ext", "ctrl_ext", "ctrl_gold", "full"])
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--seeds", type=int, nargs="+", default=[PRIMARY_SEED])
    t.add_argument("--force", action="store_true", help="retrain models that already exist")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--limit", type=int, default=0, help="first N train/dev items only (smoke runs)")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="evaluate and write phase4.{json,md}")
    e.add_argument("--out-dir", default=str(OUT))
    e.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    os.chdir(ROOT)
    args.func(args)


if __name__ == "__main__":
    main()
