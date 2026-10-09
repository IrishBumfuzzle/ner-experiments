#!/usr/bin/env python
"""Phase 7: aggregate every study result on disk into one Markdown report.

Reads (whatever exists):
    <--level1-dir, default data_processed/experiments/level1>/{e1,level1,level1_nw2_m6,grad_variance}.json
    data_processed/experiments/level2/<tag>/*.json   (per-run JSON)
    data_processed/experiments/level3/<tag>/*.json
    data_processed/experiments/foundation.json        (calibration / pool scoring / baselines)
    data_processed/gold_strat_work/report.json        (category-stratified test set + model scores)
and writes docs/STUDY_RESULTS.md (tables only -- no plotting dependency).

    python experiments/make_report.py [--level2-tags main budget25 budget100] [--level3-tags sim sim-p75] [--output docs/STUDY_RESULTS.md]
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecommerce_ner.study_stats import (group_key, learning_curves, load_runs, mean_ci,  # noqa: E402
                                       paired_wilcoxon, summarize)

EXP = ROOT / "data_processed" / "experiments"
STRAT_REPORT = ROOT / "data_processed" / "gold_strat_work" / "report.json"

# Final metrics on gold_test_strat (category-stratified test set), when a run has them.
STRAT_METRICS = {
    "strat_macro_f": lambda r: r.get("final_strat_macro_f"),
    "strat_category_f_std": lambda r: r.get("final_strat_category_f_std"),
}


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _ms(d, digits=3):
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def _ci(cell, digits=4):
    if cell.get("ci95") is None:
        return f"{cell['mean']:.{digits}f}"
    return f"{cell['mean']:.{digits}f} ± {cell['ci95']:.{digits}f}"


# --------------------------------------------------------------------------- Level 1


def level1_section(level1_dir: Path = EXP / "level1") -> list:
    out = ["## Level 1 — online LTR with top-k feedback vs ranking bandits", ""]
    e1 = _load(level1_dir / "e1.json")
    if e1:
        ref = e1.get("paper_reference", {})
        out += ["### E1: replication of Chaudhuri & Tewari (2017), Figs. 1–3", "",
                f"Algorithm 1, m = 20, T = {e1['config'].get('horizon')}, DCG, {e1['fig1_blocks'][next(iter(e1['fig1_blocks']))]['n_seeds']} seeds. "
                "Average regret = cumulative regret / t (mean ± std over seeds); AUC = mean over the curve. "
                "Paper values are read off its single-run figures.", "",
                "| K (blocks), k = 1 | " + " | ".join(e1["fig1_blocks"]) + " |",
                "|---|" + "---|" * len(e1["fig1_blocks"])]
        out.append("| final avg regret | " + " | ".join(_ms(v["final_avg_regret"]["dcg"]) for v in e1["fig1_blocks"].values()) + " |")
        out.append("| AUC avg regret | " + " | ".join(_ms(v["auc_avg_regret"]["dcg"]) for v in e1["fig1_blocks"].values()) + " |")
        paper = ref.get("fig1_final_avg_regret_k1", {})
        out.append("| paper (final) | " + " | ".join(str(paper.get(k, "")) for k in e1["fig1_blocks"]) + " |")
        out += ["", "| k (feedback), K = 200 | " + " | ".join(e1["fig2_feedback"]) + " | full-info FTPL |",
                "|---|" + "---|" * (len(e1["fig2_feedback"]) + 1)]
        out.append("| final avg regret | " + " | ".join(_ms(v["final_avg_regret"]["dcg"]) for v in e1["fig2_feedback"].values())
                   + f" | {_ms(e1['fig3_full_info']['final_avg_regret']['dcg'])} |")
        p2 = ref.get("fig2_final_avg_regret_K200", {})
        out.append("| paper (final) | " + " | ".join(str(p2.get(k, "")) for k in e1["fig2_feedback"])
                   + f" | {ref.get('fig3_final_avg_regret', {}).get('full_info', '')} |")
        aucs = {k: v["auc_avg_regret"]["dcg"]["mean"] for k, v in e1["fig1_blocks"].items()}
        best_k = min(aucs, key=aucs.get)
        f2 = [v["final_avg_regret"]["dcg"]["mean"] for v in e1["fig2_feedback"].values()]
        out += ["", f"**Exit gate.** Regret-vs-K minimum (AUC) at K = {best_k} "
                f"({'near' if 100 <= int(best_k) <= 400 else 'NOT near'} K ≈ 200); regret falls with k: "
                f"{' > '.join(f'{x:.3f}' for x in f2)} ({'yes' if all(a > b for a, b in zip(f2, f2[1:])) else 'NO'}).", ""]
    for fname, heading in (("level1.json", "Arms × environments"),
                           ("level1_nw2_m6.json", "NeighborhoodWatch2 small game (m = 6, n = 2)")):
        lv1 = _load(level1_dir / fname)
        if not lv1:
            continue
        cfg = lv1.get("config", {})
        out += [f"### {heading} (final cumulative DCG regret, mean ± std over seeds; lower is better)", "",
                f"`{fname}`: {cfg.get('seeds')} seeds, horizon {cfg.get('horizon')}, m = {cfg.get('m')}, "
                f"n = {cfg.get('precision_n')}, tuned file: {cfg.get('tuned') or 'none (defaults)'}.", ""]
        by = defaultdict(list)
        for r in lv1["results"]:
            by[(r["env"], r["k"])].append(r)
        for (env, k), rs in sorted(by.items()):
            rs.sort(key=lambda r: r["final_regret"]["dcg"]["mean"])
            out += [f"**{env}, k = {k}** ({rs[0]['regret_comparator']})", "",
                    "| Arm | DCG regret | NDCG@10 of shown lists |", "|---|---|---|"]
            for r in rs:
                nd = r.get("avg_ndcg10") or {}
                out.append(f"| {r['arm']}{' (full info)' if r.get('full_info') else ''} | "
                           f"{_ms(r['final_regret']['dcg'], 1)} | {(_ms(nd) if nd else '—')} |")
            out.append("")
        if lv1.get("skipped"):
            out += ["Skipped: " + "; ".join(f"{s['arm']} on {s['env']} k={s['k']} ({s['reason']})" for s in lv1["skipped"]), ""]
    gv = _load(level1_dir / "grad_variance.json")
    if gv:
        out += ["### Algorithm-2 gradient estimators: exact vs practical denominator", "",
                gv.get("method", ""), "",
                "| Surrogate | t | γ_t | ‖true grad‖ | exact var | practical var | practical bias | practical MSE / exact MSE |",
                "|---|---|---|---|---|---|---|---|"]
        for s, rows in gv["results"].items():
            for r in rows:
                ex, pr = r["exact"], r["practical"]
                ratio = pr["mse"]["mean"] / ex["mse"]["mean"] if ex["mse"]["mean"] else float("nan")
                out.append(f"| {s} | {r['t']} | {r['gamma']:.3f} | {r['true_grad_norm']['mean']:.1f} | "
                           f"{ex['var']['mean']:.3g} | {pr['var']['mean']:.3g} | {pr['bias']['mean']:.2f} | {ratio:.3g} |")
        out.append("")
    return out


# --------------------------------------------------------------------------- Levels 2 / 3


def strat_summary(runs: list, reference: str) -> dict:
    """{(arm, replay, budget): {metric: (mean, ci95), vs_<metric>: paired_wilcoxon,
    n_strat_seeds, n_seeds}} over runs that carry gold_test_strat metrics; the paired test vs
    ``reference`` is by seed, as for AUC. ``n_seeds`` counts every run of the group, so a group
    mixing runs from before and after gold_test_strat existed shows n_strat_seeds < n_seeds."""
    groups = defaultdict(dict)
    all_seeds = defaultdict(set)
    for r in runs:
        all_seeds[group_key(r)].add(r["config"]["seed"])
        if r.get("final_strat_f") is not None:
            groups[group_key(r)][r["config"]["seed"]] = r
    out = {}
    for key, by_seed in groups.items():
        row = {"n_strat_seeds": len(by_seed), "n_seeds": len(all_seeds[key])}
        ref = groups.get((reference, key[1], key[2]))
        for m, fn in STRAT_METRICS.items():
            mean, half, _ = mean_ci([fn(r) for r in by_seed.values()])
            row[m] = {"mean": mean, "ci95": None if math.isnan(half) else half}
            if ref and key[0] != reference:
                common = sorted(set(by_seed) & set(ref))
                if common:
                    row[f"vs_{m}"] = paired_wilcoxon([fn(by_seed[s]) for s in common], [fn(ref[s]) for s in common])
        out[key] = row
    return out


def _row_name(arm, rr, budget) -> str:
    """Row label of an (arm, replay, budget) group. No '|': a pipe inside a Markdown
    cell starts a new cell and shifts every value one column right."""
    return f"{arm} (rr={rr}, B={budget})"


def _cell(text) -> str:
    return str(text).replace("|", "\\|")


def _raw_f(run) -> Optional[float]:
    """Final F1 against the raw (unsnapped) LLM-gold spans, when the run recorded it."""
    return run["curve"][-1]["test"].get("raw_ents_f") if run.get("curve") else None


def raw_f_summary(runs: list) -> dict:
    """{(arm, replay, budget): (mean, ci95 or None, n)} of the final raw-gold F1 over the runs that have it."""
    groups = defaultdict(list)
    for r in runs:
        v = _raw_f(r)
        if v is not None:
            groups[group_key(r)].append(v)
    out = {}
    for key, vals in groups.items():
        mean, half, _ = mean_ci(vals)
        out[key] = (mean, None if math.isnan(half) else half, len(vals))
    return out


def learning_curve_lines(runs: list) -> list:
    """One learning-curve table per (replay, budget) group, with that group's own label grid.

    Arms whose labels are not a subset of the group's longest grid (e.g. the
    single-point upper bound) are listed under the table instead of being
    squeezed into misaligned columns.
    """
    groups = defaultdict(lambda: defaultdict(list))
    for r in runs:
        arm, rr, b = group_key(r)
        groups[(rr, b)][arm].append(r)
    out = []
    for (rr, b), by_arm in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        curves = {arm: next(iter(learning_curves(rs).values())) for arm, rs in by_arm.items()}
        grid = max((c["labels"] for c in curves.values()), key=len)
        aligned = {a: c for a, c in curves.items() if set(c["labels"]) <= set(grid)}
        other = {a: c for a, c in curves.items() if a not in aligned}
        out += [f"**Learning curves, replay (old share) = {rr}, B = {b}** (gold-test micro F1, mean over seeds, "
                "by labels spent)", "",
                "| Arm | " + " | ".join(str(x) for x in grid) + " |", "|---|" + "---|" * len(grid)]
        for arm, c in sorted(aligned.items(), key=lambda kv: -kv[1]["mean"][-1]):
            at = dict(zip(c["labels"], c["mean"]))
            out.append(f"| {_cell(arm)} | " + " | ".join(f"{at[x]:.3f}" if x in at else "—" for x in grid) + " |")
        out.append("")
        for arm, c in sorted(other.items()):
            pts = ", ".join(f"{m:.3f} at {x} labels" for x, m in zip(c["labels"], c["mean"]))
            out += [f"Other label grid — {arm}: {pts}", ""]
    return out


def _vs(vs, n_expected: Optional[int] = None) -> str:
    """Paired difference cell; appends n=<pairs> when fewer pairs than ``n_expected`` seeds."""
    if not vs:
        return "—"
    p = vs["p_value"]
    ci = "" if vs["ci95"] is None or math.isnan(vs["ci95"]) else f" ± {vs['ci95']:.4f}"
    n = vs.get("n_pairs")
    short = f", n={n}" if n_expected is not None and n is not None and n < n_expected else ""
    if not math.isnan(p):
        return f"{vs['mean_diff']:+.4f}{ci} (p={p:.3f}{short})"
    return f"{vs['mean_diff']:+.4f}{ci}" + (f" (n={n})" if short else "")


def runs_section(title: str, directory: Path, reference: str, intro: str, note: str = "") -> list:
    runs = load_runs(directory) if directory.exists() else []
    if not runs:
        return []
    out = [title, "", intro, ""]
    if note:
        out += [f"> **Note:** {note}", ""]
    rows = summarize(runs, reference_arm=reference)
    strat = strat_summary(runs, reference)
    raw_f = raw_f_summary(runs)
    if strat:
        out += ["Strat columns: final metrics on `gold_test_strat` (category-stratified, gold-disjoint test "
                "set; category F1 std over categories with ≥ 10 docs). Their Δ vs "
                f"{reference} is paired by seed (Wilcoxon p), like Δ AUC. A strat cell marked "
                "`[k/N]` averages only the k of N seeds whose run carries strat metrics (runs from "
                "before gold_test_strat existed have none; re-run them under a fresh results tag); "
                "`n=` in a Δ cell is the number of seed pairs when smaller than the arm's seeds.", ""]
    groups = sorted({(r["replay_ratio"], r["budget"]) for r in rows}, key=lambda g: (str(g[0]), str(g[1])))
    for rr, b in groups:
        sub = [r for r in rows if r["replay_ratio"] == rr and r["budget"] == b]
        sub.sort(key=lambda r: -r["auc_f"]["mean"])
        n_rounds = max((len(x["curve"]) - 1 for x in runs), default=0)
        has_strat = any((r["arm"], rr, b) in strat for r in sub)
        has_raw = any((r["arm"], rr, b) in raw_f for r in sub)
        head = "| Arm | Seeds | AUC F1 | Final F1 |"
        if has_raw:
            head += " Final F1 (raw gold) |"
        head += f" Final macro F1 | Cat. F1 std | Demand-wt F1 | Δ AUC vs {reference} |"
        if has_strat:
            head += (f" Strat macro F1 | Δ strat macro vs {reference} | Strat cat. F1 std |"
                     f" Δ strat cat. std vs {reference} |")
        head += " Time (s) |"
        out += [f"**Replay (old share) = {rr}, B = {b}** — sorted by AUC; ± is the 95% CI over seeds; "
                f"Δ vs {reference} is paired by seed (Wilcoxon p).", "",
                head, "|" + "---|" * head.count(" |")]
        for r in sub:
            line = f"| {_cell(r['arm'])} | {r['n_seeds']} | {_ci(r['auc_f'])} | {_ci(r['final_f'])} |"
            if has_raw:
                rf = raw_f.get((r["arm"], rr, b))
                if rf is None:
                    line += " — |"
                else:
                    part = f" [{rf[2]}/{r['n_seeds']}]" if rf[2] < r["n_seeds"] else ""
                    line += f" {_ci({'mean': rf[0], 'ci95': rf[1]})}{part} |"
            line += (f" {_ci(r['final_macro_f'])} | {_ci(r['category_f_std'])} | {_ci(r['demand_weighted_f'])} | "
                     f"{_vs(r.get(f'vs_{reference}_auc_f'))} |")
            if has_strat:
                st = strat.get((r["arm"], rr, b))
                if st:
                    n_all = r["n_seeds"]
                    part = f" [{st['n_strat_seeds']}/{n_all}]" if st["n_strat_seeds"] < n_all else ""
                    line += (f" {_ci(st['strat_macro_f'])}{part} | {_vs(st.get('vs_strat_macro_f'), n_all)} |"
                             f" {_ci(st['strat_category_f_std'])}{part} |"
                             f" {_vs(st.get('vs_strat_category_f_std'), n_all)} |")
                else:
                    line += " — | — | — | — |"
            out.append(line + f" {r['wall_time_s']['mean']:.0f} |")
        out.append("")
    if any(raw_f.values()):
        out += ["Final F1 (raw gold): final micro F1 against the raw LLM-gold character spans, without "
                "snapping them to model tokens (the other F1 columns score against token-snapped gold, which "
                "is what a token-level model can reach). `[k/N]`: only k of N seeds recorded it.", ""]
    # learning curves
    out += learning_curve_lines(runs)
    # per-label final F1
    labels = None
    per_arm = defaultdict(lambda: defaultdict(list))
    for r in runs:
        pl = r["curve"][-1]["test"].get("per_label", {})
        labels = labels or list(pl)
        key = _row_name(r["arm"], r["config"].get("replay_ratio"), r["config"].get("budget"))
        for lab, sc in pl.items():
            per_arm[key][lab].append(sc["f"])
    if labels:
        out += ["**Final per-label F1** (mean over seeds)", "", "| Arm | " + " | ".join(labels) + " |",
                "|---|" + "---|" * len(labels)]
        for key, d in sorted(per_arm.items()):
            out.append(f"| {_cell(key)} | " + " | ".join(f"{mean_ci(d[l])[0]:.3f}" for l in labels) + " |")
        out.append("")
    # per-category final F1 on the stratified test set
    per_cat = defaultdict(lambda: defaultdict(list))
    cats = set()
    for r in runs:
        pc = r["curve"][-1].get("test_strat", {}).get("per_category", {})
        key = _row_name(r["arm"], r["config"].get("replay_ratio"), r["config"].get("budget"))
        for cat, sc in pc.items():
            if sc.get("n_docs", 0) >= 10:
                per_cat[key][cat].append(sc["f"])
                cats.add(cat)
    if per_cat:
        cats = sorted(cats)
        out += ["**Final per-category F1 on gold_test_strat** (mean over seeds; categories with ≥ 10 docs)", "",
                "| Arm | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
        for key, d in sorted(per_cat.items()):
            out.append(f"| {_cell(key)} | " + " | ".join(f"{mean_ci(d[c])[0]:.3f}" if d.get(c) else "—" for c in cats) + " |")
        out.append("")
    extra = [r for r in runs if "llm_tokens" in r or r.get("judge_kind")]
    if extra:
        out += ["**Cost and KG / Judge quality** (mean over seeds; last round for per-round metrics)", "",
                "| Arm | Human labels | LLM tokens | Judge | KG auto-ingest precision | KG judge-verified precision | Judge detection P / R |",
                "|---|---|---|---|---|---|---|"]
        by_arm = defaultdict(list)
        for r in runs:
            by_arm[r["arm"]].append(r)
        for arm, rs in sorted(by_arm.items()):
            last = [r["curve"][-1] for r in rs]
            kp = [c.get("kg_auto", {}).get("precision") for c in last]
            jp = [c.get("kg_judge_verified", {}).get("precision") for c in last]
            det = [c.get("judge", {}).get("detection") for c in last]
            f = lambda xs: f"{mean_ci([x for x in xs if x is not None])[0]:.3f}" if any(x is not None for x in xs) else "—"
            out.append(f"| {arm} | {mean_ci([r['labels_spent'] for r in rs])[0]:.0f} | "
                       f"{mean_ci([r.get('llm_tokens', 0) for r in rs])[0]:.0f} | {rs[0].get('judge_kind', 'none')} | "
                       f"{f(kp)} | {f(jp)} | "
                       f"{f([d['precision'] for d in det if d])} / {f([d['recall'] for d in det if d])} |")
        out.append("")
    return out


def strat_set_section() -> list:
    """The category-stratified test set itself (scripts/llm_gold/gold_data.py strat-report)."""
    d = _load(STRAT_REPORT)
    if not d:
        return []
    ag = d.get("pass_agreement", {})
    out = ["## Category-stratified gold test set (`gold_test_strat`)", "",
           f"{d['records']} titles from {d['n_categories']} main categories (up to "
           f"{d.get('prepare', {}).get('per_category', '?')} per category with ≥ "
           f"{d.get('prepare', {}).get('min_corpus', '?')} corpus rows), disjoint from gold train/dev/test by ASIN "
           f"and title; same two-pass LLM procedure as the main gold set. {d['n_categories_ge_min_docs']} categories "
           f"have ≥ {d['min_category_docs']} docs and enter the category F1 std. Pass agreement: mean span F1 "
           f"{ag.get('mean_span_f1', float('nan')):.3f}, exact match {ag.get('exact_match_rate', float('nan')):.3f}; "
           f"{d['needs_review']} records flagged needs_review.", ""]
    for c in d.get("caveats", []):
        out += [f"> Caveat: {c}", ""]
    models = d.get("models", {})
    if models:
        names = list(models)
        def _bci(ci):
            return f" [{ci['lo']:.3f}, {ci['hi']:.3f}]" if ci else ""

        out += ["Brackets: 95% document-level bootstrap CI (resampled within category). "
                "r(agreement, F1): Pearson correlation across categories between LLM pass agreement and "
                "the model's F1 (p in parentheses).", "",
                "| Model | Strat F1 | Strat F1 excl. near-dups | Strat macro F1 | Strat cat. F1 std (min) | "
                "r(agreement, F1) | gold_test F1 | gold_test cat. F1 std (n cats) |",
                "|---|---|---|---|---|---|---|---|"]
        for n, m in models.items():
            s, t = m["test_strat"], m["gold_test"]
            b = s.get("bootstrap_ci95", {})
            av = s.get("agreement_vs_f1") or {}
            r_cell = "—" if av.get("pearson_r") is None else f"{av['pearson_r']:.2f} ({av['pearson_p']:.3f})"
            nd = s.get("ents_f_excl_near_dup")
            out.append(f"| {n} | {s['ents_f']:.3f}{_bci(b.get('ents_f'))} | {'—' if nd is None else f'{nd:.3f}'} | "
                       f"{s['macro_f']:.3f} | {s['category_f_std']:.3f}{_bci(b.get('category_f_std'))} "
                       f"({s['category_f_min']:.3f}) | {r_cell} | {t['ents_f']:.3f} | {t['category_f_std']:.3f} "
                       f"({t['n_categories_scored']}) |")
        out += ["", "| Category | Docs | Pass agreement | " + " | ".join(names) + " |",
                "|---|---|---|" + "---|" * len(names)]
        for cat, v in d["categories"].items():
            cells = []
            for n in names:
                ms = models[n]["test_strat"]
                f = ms["per_category"].get(cat, {}).get("f")
                ci = ms.get("bootstrap_ci95", {}).get("per_category", {}).get(cat)
                cells.append("—" if f is None else f"{f:.3f}" + (f" [{ci['lo']:.2f}, {ci['hi']:.2f}]" if ci else ""))
            ag = v.get("pass_agreement", {}).get("mean_span_f1")
            out.append(f"| {cat} | {v['records']} | {'—' if ag is None else f'{ag:.3f}'} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def foundation_section() -> list:
    d = _load(EXP / "foundation.json")
    if not d:
        return []
    out = ["## Phase 1 foundation measurements", ""]
    for k, v in d.items():
        out += [f"### {k}", "", "```json", json.dumps(v, indent=2)[:4000], "```", ""]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level2-tags", nargs="+", default=["main", "budget25", "budget100"])
    p.add_argument("--level3-tags", nargs="+", default=["sim", "sim-p75"])
    p.add_argument("--level1-dir", default=str(EXP / "level1"),
                   help="directory holding the Level-1 JSON (e1, level1, level1_nw2_m6, grad_variance)")
    p.add_argument("--tag-note", nargs=2, action="append", default=[], metavar=("TAG", "TEXT"),
                   help="warning printed under the section of a results tag (repeatable), e.g. for an invalid run")
    p.add_argument("--output", default=str(ROOT / "docs" / "STUDY_RESULTS.md"))
    args = p.parse_args()
    notes = dict(args.tag_note)
    lines = ["# Study results (generated)", "",
             "Generated by `experiments/make_report.py` from the result JSON under "
             "`data_processed/experiments/`. Rerun it after new runs. Protocol and interpretation: "
             "`docs/STUDY.md`.", ""]
    lines += foundation_section()
    lines += strat_set_section()
    lines += level1_section(Path(args.level1_dir))
    for i, tag in enumerate(args.level2_tags):
        title = "## Level 2 — AL samplers in the current loop" if i == 0 else f"### Level 2 — `{tag}` sweep"
        lines += runs_section(title + ("" if i == 0 else ""), EXP / "level2" / tag, "random",
                              "Simulated annotator = LLM gold pool (gold_train); evaluation on gold_test (never "
                              "sampled). Same seed set (100 random gold items) and start model per seed for every arm."
                              if i == 0 else f"Results tag `{tag}` (same protocol; see the per-group B and rounds).",
                              notes.get(tag, ""))
    for i, tag in enumerate(args.level3_tags):
        lines += runs_section(("## Level 3 — whole systems at equal human budget" if i == 0 else f"### Level 3 — `{tag}`"),
                              EXP / "level3" / tag, "A0",
                              f"Results tag `{tag}` (KG target precision: see protocol.json). A3-family runs tagged "
                              "`judge = simulated` use the gold-backed SimulatedJudge: they test the harness and answer "
                              "what-if questions about Judge quality, and are NOT valid A3 results (the Judge would "
                              "need to never see gold). Without an LLM, synthetic data is off in every arm.",
                              notes.get(tag, ""))
    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
