#!/usr/bin/env python
"""Level 3 of the comparison study: whole systems at equal human budget.

    A0   random sampling + retraining (swap gate on gold dev)
    A1   current pipeline with the best Level-2 sampler (--a1-sampler)
    A2   current pipeline with online LTR as the sampler
    A3   Judge-gated architecture with the Neyman sampler
    A3-LTR, A3-no-judge, A3-no-synthetic, A3-no-stratification,
    A3-no-prioritisation, A3-no-bypass
    upper-bound   every pool item labelled

The Judge and synthetic generator need an LLM. With ``--llm-base-url`` (any
OpenAI-compatible endpoint, e.g. the llama.cpp server of
scripts/llm_gold/serve_llm.sbatch) the A3 family uses the real LLM Judge and
generator. Without it the Judge is ``SimulatedJudge`` (answers from gold with
noise -- it leaks gold, so such runs only exercise the harness or answer
"what if the Judge had recall r"; results are tagged ``judge_kind``) and
synthetic data is off.

    python experiments/level3_systems.py --tag sim --seeds 0 1 2 3 4 5 \\
        --judge-recall 0.7 --judge-false-flag-rate 0.1
    python experiments/level3_systems.py --tag llm --llm-base-url http://127.0.0.1:8090 --llm-model qwen3.6-35b-a3b
    python experiments/level3_systems.py --tag sim --summarize-only

Gate options: ``--calibrator {isotonic,per-label,features}`` picks the
confidence calibrator of the KG gate (default ``features``: the span-feature
GBM is the only one whose tau for 0.9 precision is reachable at ~100 labels;
see the gate study), ``--gate-z`` the precision criterion of tau (Wilson lower
bound at z SEs of the dev precision must reach the target; default 1.0, 0 =
point estimate), ``--max-judge-per-round N`` caps Judge calls per round (least
confident first; the overflow is deferred: not judged, not ingested; with
``--requeue-deferred`` it is appended to the tail of the ingest queue).

Resuming: an existing ``<arm>__seed<s>.json`` is skipped only if its stored
config matches the requested protocol (replay ratio, budget, rounds,
calibrator, gate z, Judge cap, ...); otherwise the runner stops and asks for a
new ``--tag``. A differing earlier protocol.json is kept as
protocol_<timestamp>.json.

The gate study (isotonic vs per-label vs features on gold dev -> gold test,
for ner_gold and low-label start models) is a separate mode:

    python experiments/level3_systems.py --gate-study \
        --gate-models models/ner_gold data_processed/experiments/start_models/start_seed0_n100 \
                      data_processed/experiments/start_models/start_seed1_n100
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SYSTEM_ARMS = ["A3", "A3-LTR", "A3-no-judge", "A3-no-synthetic", "A3-no-stratification",
               "A3-no-prioritisation", "A3-no-bypass"]
DEFAULT_ARMS = ["A0", "A1", "A2", *SYSTEM_ARMS, "upper-bound"]

from ecommerce_ner.calibration import CALIBRATOR_CHOICES, DEFAULT_CALIBRATOR, DEFAULT_GATE_Z  # noqa: E402

#: runner arg -> stored result-config key, compared before resuming a run.
#: SIM_KEYS apply to every arm that stores them; SYSTEM_KEYS to the A3 family
#: only, where a key missing from an old result counts as a mismatch.
SIM_KEYS = {"budget": "budget", "rounds": "n_rounds", "replay_ratio": "replay_ratio", "n_seed": "n_seed",
            "retrain_epochs": "retrain_epochs", "start_epochs": "start_epochs"}
SYSTEM_KEYS = {"ingest_batch": "ingest_batch", "target_precision": "target_precision", "calibrator": "calibrator",
               "gate_z": "gate_z", "max_judge_per_round": "max_judge_per_round",
               "requeue_deferred": "requeue_deferred", "synthetic_per_round": "synthetic_per_round",
               "max_synthetic_share": "max_synthetic_share"}
#: args that do not change results (excluded from the protocol.json comparison).
_PROTOCOL_IGNORE = {"workers", "arms", "seeds", "summarize_only", "reference", "gate_study", "gate_models",
                    "gate_out", "gate_splits"}


def config_mismatches(arm: str, stored: dict, args: dict) -> list:
    """``key: stored != requested`` strings for a finished run vs the requested protocol."""
    out = []
    if arm == "upper-bound":
        return out
    keys = dict(SIM_KEYS)
    if arm in SYSTEM_ARMS:
        keys.update(SYSTEM_KEYS)
    for arg, key in keys.items():
        if key not in stored:
            if arm in SYSTEM_ARMS and arg in SYSTEM_KEYS:
                out.append(f"{key}: <absent> != {args[arg]!r}")
            continue
        a, b = stored[key], args[arg]
        same = (abs(float(a) - float(b)) < 1e-9 if isinstance(a, (int, float)) and isinstance(b, (int, float))
                and not isinstance(a, bool) else a == b)
        if not same:
            out.append(f"{key}: {a!r} != {b!r}")
    return out


def synthetic_reference_texts(data) -> list:
    """Reference corpus of the synthetic generator: the training pool AND every
    evaluation set, so the generator's own near-duplicate check (stricter than
    curation's eval-overlap threshold) also rejects near-copies of dev / test
    titles, not only of training titles."""
    out = []
    for split in (data.pool, data.dev, data.test, data.test_strat or []):
        out.extend(g["text"] for g in split)
    return out


def _llm_client(args):
    from ecommerce_ner.llm_client import OpenAICompatibleClient
    return OpenAICompatibleClient(base_url=args["llm_base_url"], model=args["llm_model"],
                                  llama_cpp=args["llm_llama_cpp"],
                                  price_prompt_per_1k=args["price_prompt_per_1k"],
                                  price_completion_per_1k=args["price_completion_per_1k"])


def _run(arm, seed, args, out_path):
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    for name in ("ecommerce_ner.simulation", "ecommerce_ner.closed_loop"):
        logging.getLogger(name).setLevel(logging.INFO)
    from ecommerce_ner.closed_loop import arm_config, run_closed_loop, run_upper_bound
    from ecommerce_ner.simulation import GoldData, SimulationConfig, run_simulation

    data = GoldData.load(Path(args["gold_dir"]) if args.get("gold_dir") else None)
    cache = Path(args["cache_dir"])
    common = dict(seed=seed, n_seed=args["n_seed"], budget=args["budget"], n_rounds=args["rounds"],
                  replay_ratio=args["replay_ratio"], retrain_epochs=args["retrain_epochs"],
                  start_epochs=args["start_epochs"])
    if arm == "upper-bound":
        res = run_upper_bound(data, seed, Path(out_path), epochs=args["start_epochs"])
    elif arm in ("A0", "A1", "A2"):
        strategy = {"A0": "random", "A1": args["a1_sampler"], "A2": "ltr"}[arm]
        res = run_simulation(SimulationConfig(strategy=strategy, label=arm, swap_gate=True, **common),
                             data, cache, Path(out_path))
    else:
        judge_factory = generator = None
        judge_kind = "simulated"
        if args["llm_base_url"]:
            from ecommerce_ner.judge import LLMJudge
            from ecommerce_ner.synthetic import SyntheticGenerator
            judge_kind = "llm"
            client = _llm_client(args)
            judge_factory = lambda model: LLMJudge(client)
            generator = SyntheticGenerator(_llm_client(args), reference_texts=synthetic_reference_texts(data),
                                           seed=seed)
        cfg = arm_config(arm, ingest_batch=args["ingest_batch"], target_precision=args["target_precision"],
                         synthetic_per_round=args["synthetic_per_round"],
                         max_synthetic_share=args["max_synthetic_share"], judge_kind=judge_kind,
                         calibrator=args["calibrator"], gate_z=args["gate_z"],
                         max_judge_per_round=args["max_judge_per_round"],
                         requeue_deferred=args["requeue_deferred"],
                         judge_params={"recall": args["judge_recall"],
                                       "false_flag_rate": args["judge_false_flag_rate"],
                                       "missing_recall": args["judge_missing_recall"]}, **common)
        res = run_closed_loop(cfg, data, cache, judge_factory=judge_factory, generator=generator,
                              out_path=Path(out_path))
    return arm, seed, res["final_test_f"], res["auc_f"], res["wall_time_s"]


def gate_study(model_dirs, out_dir: Path, target_precision: float = 0.9, n_splits: int = 5,
               beam_width: int = 4, gold_dir=None, z_values=(DEFAULT_GATE_Z, 0.0)) -> dict:
    """Isotonic vs per-label vs features calibration for each model; writes
    gate_study.json + gate_study.md to ``out_dir``. Fit / tau on gold dev
    halves, measured on gold test (``calibration.compare_calibrators``).
    ``results["models"]`` holds the first ``z_values`` entry (the gate's
    default criterion); ``results["by_z"][str(z)]`` every one."""
    from ecommerce_ner.calibration import collect_pairs, compare_calibrators
    from ecommerce_ner.evaluation import load_gold_split
    from ecommerce_ner.model import EcommerceNERModel
    dev, test = load_gold_split("dev", gold_dir), load_gold_split("test", gold_dir)
    results = {"protocol": {"fit": "random 50% of gold dev (by document)", "tau": "other 50% of gold dev",
                            "measured_on": "gold test", "n_splits": n_splits, "beam_width": beam_width,
                            "target_precision": target_precision, "z_values": list(z_values)},
               "models": {}, "by_z": {str(z): {} for z in z_values}}
    for d in model_dirs:
        d = Path(d)
        model = EcommerceNERModel.load(d)
        meta = json.loads((d / "ner_metadata.json").read_text()).get("metadata", {})
        t0 = time.time()
        dev_pairs, test_pairs = collect_pairs(model, dev, beam_width), collect_pairs(model, test, beam_width)
        for z in z_values:
            res = compare_calibrators(dev_pairs, test_pairs, target_precision=target_precision, n_splits=n_splits,
                                      z=z)
            res["train_samples"] = meta.get("train_samples")
            results["by_z"][str(z)][d.name] = res
        results["models"][d.name] = results["by_z"][str(z_values[0])][d.name]
        print(f"  {d.name}: {time.time() - t0:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_study.json").write_text(json.dumps(results, indent=2))
    (out_dir / "gate_study.md").write_text(gate_study_markdown(results))
    print(gate_study_markdown(results))
    return results


def _gate_table(models: dict, tp: float, n_splits: int) -> list:
    fmt = lambda v, p=3: "—" if v is None else f"{v['mean']:.{p}f} ± {v['sd']:.{p}f}"
    lines = ["| Model | Labels | Acc. | Calibrator | ECE | Brier | AUC | Reachable | Test P@tau | Span pass | "
             f"Record auto | Max cov @{tp} |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in models.items():
        raw = r["raw"]
        lines.append(f"| {name} | {r.get('train_samples') or '—'} | {r['test_accuracy']:.3f} | raw beam marginal "
                     f"({r['raw_saturation']:.0%} ≥ 0.99) | {raw['ece']:.3f} | {raw['brier']:.3f} | {raw['auc']:.3f} "
                     f"| — | — | — | — | {raw['oracle_max_coverage'][str(tp)]:.3f} |")
        for cname, c in r["calibrators"].items():
            lines.append(f"| | | | {cname} | {fmt(c['ece'])} | {fmt(c['brier'])} | {fmt(c['auc'])} | "
                         f"{c['reachable_on_dev']}/{n_splits} | {fmt(c['test_precision_at_tau'])} | "
                         f"{fmt(c['test_span_pass_rate'])} | {fmt(c['test_record_auto_rate'])} | "
                         f"{fmt(c['oracle_max_coverage'][str(tp)])} |")
    return lines


def _gate_holds(models: dict, tp: float) -> list:
    """Per calibrator: on how many models the mean test P@tau reaches the target
    (among models where tau was reachable), and the mean span pass rate."""
    names = list(next(iter(models.values()))["calibrators"]) if models else []
    lines = []
    for cname in names:
        ps = [r["calibrators"][cname]["test_precision_at_tau"] for r in models.values()]
        reach = [p for p in ps if p is not None]
        held = sum(p["mean"] >= tp for p in reach)
        cov = [r["calibrators"][cname]["test_span_pass_rate"]["mean"] for r in models.values()]
        lo = f"{min(p['mean'] for p in reach):.3f}" if reach else "—"
        hi = f"{max(p['mean'] for p in reach):.3f}" if reach else "—"
        lines.append(f"- **{cname}**: tau reachable on {len(reach)}/{len(ps)} models; mean test P@tau ≥ {tp} on "
                     f"{held}/{len(reach)} of those (range {lo}–{hi}); mean span pass {sum(cov) / len(cov):.3f}")
    return lines


def gate_study_markdown(results: dict) -> str:
    tp = results["protocol"]["target_precision"]
    n_splits = results["protocol"]["n_splits"]
    by_z = results.get("by_z") or {"0.0": results["models"]}
    lines = [f"# KG gate calibration study (target precision {tp})", "",
             f"Fit on a random half of gold dev, tau tuned on the other half, measured on gold test; "
             f"mean ± SD over {n_splits} dev splits. *z*: tau is the smallest threshold whose Wilson lower "
             f"bound (z standard errors) of dev-half precision reaches {tp}; z = 0 is the point estimate, which "
             f"picks the first tau that clears the bar on ~250 noisy dev documents and so tends to undershoot on "
             f"test. *Reachable*: splits whose dev-tuned tau exists. *Test P@tau* / *span pass* / *record auto*: "
             f"precision, share of spans passing and share of records routed auto (all spans pass, BRAND + "
             f"PRODUCT_TYPE present) at that tau on test. *Max cov @{tp}*: the largest share of test spans a "
             f"threshold on that score could pass at precision ≥ {tp} (oracle threshold on test; independent of z).",
             ""]
    for z, models in by_z.items():
        lines += [f"## z = {z}" + (" (gate default)" if float(z) == DEFAULT_GATE_Z else ""), "",
                  "Does the dev-tuned gate hold its target on test?", "", *_gate_holds(models, tp), "",
                  *_gate_table(models, tp, n_splits), ""]
    return "\n".join(lines)


def summarize(out_dir: Path, reference: str) -> None:
    from ecommerce_ner.study_stats import load_runs, markdown_table, mean_ci, summarize as summ
    runs = load_runs(out_dir)
    if not runs:
        print(f"No results in {out_dir}")
        return
    for r in runs:  # group all arms together regardless of their internal replay/budget fields
        r["config"]["replay_ratio"] = r["config"].get("replay_ratio")
        r["config"]["budget"] = "equal"
    rows = summ(runs, reference_arm=reference)
    table = markdown_table(rows, reference_arm=reference)
    cost = ["| Arm | Human labels | LLM tokens | Judge kind | KG auto precision (last round) | Wall time (s) |",
            "|---|---|---|---|---|---|"]
    by_arm = {}
    for r in runs:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, rs in sorted(by_arm.items()):
        kg_p = [r["curve"][-1].get("kg_auto", {}).get("precision") for r in rs]
        kg_p = [p for p in kg_p if p is not None]
        cost.append(f"| {arm} | {mean_ci([r['labels_spent'] for r in rs])[0]:.0f} | "
                    f"{mean_ci([r.get('llm_tokens', 0) for r in rs])[0]:.0f} | {rs[0].get('judge_kind', 'none')} | "
                    f"{(f'{mean_ci(kg_p)[0]:.3f}' if kg_p else '—')} | {mean_ci([r['wall_time_s'] for r in rs])[0]:.0f} |")
    text = table + "\n\n" + "\n".join(cost) + "\n"
    (out_dir / "summary.md").write_text(text)
    (out_dir / "summary.json").write_text(json.dumps({"rows": rows}, indent=2))
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="sim")
    p.add_argument("--out-dir", default=str(ROOT / "data_processed" / "experiments" / "level3"))
    p.add_argument("--cache-dir", default=str(ROOT / "data_processed" / "experiments" / "start_models"))
    p.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--n-seed", type=int, default=100)
    p.add_argument("--replay-ratio", type=float, default=0.8, help="old share of each retraining mix (0.8 = 20/80)")
    p.add_argument("--retrain-epochs", type=int, default=8)
    p.add_argument("--start-epochs", type=int, default=15)
    p.add_argument("--a1-sampler", default="uncertainty", help="best Level-2 sampler")
    p.add_argument("--ingest-batch", type=int, default=600)
    p.add_argument("--target-precision", type=float, default=0.9, help="KG auto-ingest precision target (tau)")
    p.add_argument("--calibrator", choices=list(CALIBRATOR_CHOICES), default=DEFAULT_CALIBRATOR,
                   help="gate confidence calibrator (features: span-feature GBM; see --gate-study)")
    p.add_argument("--gate-z", type=float, default=DEFAULT_GATE_Z,
                   help="tau criterion: Wilson lower bound (z SEs) of dev precision >= target (0 = point estimate)")
    p.add_argument("--max-judge-per-round", type=int, default=None,
                   help="cap on LLM Judge calls per round; the overflow (most confident first) is deferred")
    p.add_argument("--requeue-deferred", action=argparse.BooleanOptionalAction, default=False,
                   help="append deferred, unreviewed records to the tail of the ingest queue")
    p.add_argument("--gold-dir", default=None, help="gold data directory (default: data_processed/gold)")
    p.add_argument("--synthetic-per-round", type=int, default=20)
    p.add_argument("--max-synthetic-share", type=float, default=0.2)
    p.add_argument("--judge-recall", type=float, default=0.7, help="SimulatedJudge only")
    p.add_argument("--judge-false-flag-rate", type=float, default=0.1, help="SimulatedJudge only")
    p.add_argument("--judge-missing-recall", type=float, default=0.5, help="SimulatedJudge only")
    p.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL"))
    p.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "qwen3.6-35b-a3b"))
    p.add_argument("--llm-llama-cpp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--price-prompt-per-1k", type=float, default=0.0)
    p.add_argument("--price-completion-per-1k", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--reference", default="A0")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--gate-study", action="store_true", help="run the calibrator comparison instead of arms")
    p.add_argument("--gate-models", nargs="+", default=[
        str(ROOT / "models" / "ner_gold"),
        str(ROOT / "data_processed" / "experiments" / "start_models" / "start_seed0_n100"),
        str(ROOT / "data_processed" / "experiments" / "start_models" / "start_seed1_n100")])
    p.add_argument("--gate-out", default=str(ROOT / "data_processed" / "experiments" / "gate"))
    p.add_argument("--gate-splits", type=int, default=5)
    args = p.parse_args()

    if args.gate_study:
        gate_study(args.gate_models, Path(args.gate_out), args.target_precision, args.gate_splits,
                   gold_dir=args.gold_dir)
        return

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(out_dir, args.reference)
        return
    unknown = set(args.arms) - set(DEFAULT_ARMS)
    if unknown:
        p.error(f"unknown arms {sorted(unknown)}; choose from {DEFAULT_ARMS}")

    jobs = [(a, s, out_dir / f"{a}__seed{s}.json") for a in args.arms for s in args.seeds]
    todo = []
    for a, s, path in jobs:
        if not path.exists():
            todo.append((a, s, path))
            continue
        try:
            stored = json.loads(path.read_text()).get("config", {})
        except (OSError, json.JSONDecodeError):
            todo.append((a, s, path))  # unreadable partial output: redo
            continue
        bad = config_mismatches(a, stored, vars(args))
        if bad:
            p.error(f"{path} was produced with a different protocol ({'; '.join(bad)}); use a new --tag "
                    f"(or move the old results away)")
    jobs = todo
    proto_path = out_dir / "protocol.json"
    proto = {k: v for k, v in vars(args).items()}
    if proto_path.exists():
        try:
            old = json.loads(proto_path.read_text())
        except (OSError, json.JSONDecodeError):
            old = {}
        relevant = lambda d: {k: v for k, v in d.items() if k not in _PROTOCOL_IGNORE}
        if relevant(old) != relevant(proto):
            backup = out_dir / f"protocol_{time.strftime('%Y%m%d_%H%M%S', time.localtime(proto_path.stat().st_mtime))}.json"
            proto_path.replace(backup)
            print(f"protocol changed (non-result args or new options); previous protocol kept as {backup.name}")
    proto_path.write_text(json.dumps(proto, indent=2))
    print(f"{len(jobs)} runs to do ({args.workers} workers) -> {out_dir}")
    t0 = time.time()
    # The LLM server is the bottleneck for real-Judge runs; keep workers modest there.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run, a, s, vars(args), str(path)): (a, s) for a, s, path in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            a, s = futs[f]
            try:
                arm, seed, final_f, auc, wall = f.result()
                print(f"  [{i}/{len(jobs)}] {arm} seed={seed}: final F1={final_f:.4f} AUC={auc:.4f} "
                      f"({wall:.0f}s, elapsed {time.time() - t0:.0f}s)", flush=True)
            except Exception as exc:
                print(f"  [{i}/{len(jobs)}] FAILED {a} seed={s}: {exc!r}", flush=True)
    summarize(out_dir, args.reference)


if __name__ == "__main__":
    main()
