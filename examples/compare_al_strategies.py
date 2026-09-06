#!/usr/bin/env python
"""Compare active learning query strategies on the same product pool.

Runs hybrid, BADGE, margin, and committee sampling over an identical set of
unlabeled candidates and reports:
  * the top-K each strategy would send for human annotation,
  * pairwise agreement (Jaccard overlap of selected ASIN sets),
  * per-strategy wall time.

Each strategy's queue is also exported to ``data_processed/al_queues/<name>.json``
so the results can be ingested into the Web Studio for side-by-side review.

Usage:
    python examples/compare_al_strategies.py --pool-size 400 --n-samples 20
    python examples/compare_al_strategies.py --model models/ner_latest --model-b models/ner_v_20260819_104611
"""

import argparse
import json
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from ecommerce_ner.al_strategies import sample_candidates
from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader
from ecommerce_ner.model import EcommerceNERModel

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Compare active learning strategies")
    parser.add_argument("--csv", default="products.csv")
    parser.add_argument("--model", default="models/ner_latest", help="Primary model checkpoint")
    parser.add_argument("--model-b", default=None,
                        help="Second checkpoint for committee (default: oldest ner_v_* next to --model)")
    parser.add_argument("--pool-size", type=int, default=400, help="Candidate pool size")
    parser.add_argument("--n-samples", type=int, default=20, help="Annotation budget per strategy")
    parser.add_argument("--beam-width", type=int, default=8, help="Beam width for margin sampling")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--outdir", default="data_processed/al_queues")
    args = parser.parse_args()

    config = PipelineConfig()
    model = EcommerceNERModel.load(args.model, config=config)

    model_b = None
    if args.model_b:
        model_b = EcommerceNERModel.load(args.model_b, config=config)
    else:
        versions = sorted(Path(args.model).parent.glob("ner_v_*"))
        if versions:
            model_b = EcommerceNERModel.load(str(versions[0]), config=config)
            console.print(f"[dim]committee model B: {versions[0]} (oldest checkpoint)[/]")
        else:
            console.print("[yellow]No ner_v_* checkpoint found — skipping committee.[/]")

    console.print(f"Loading {args.pool_size} candidate records from {args.csv}...")
    loader = AmazonProductsLoader(args.csv)
    records = list(loader.stream_records(limit=args.pool_size, load_embeddings=True))
    console.print(f"Pool: [bold]{len(records)}[/] records\n")

    strategies = {"hybrid": {}, "badge": {"random_state": args.random_state},
                  "margin": {"beam_width": args.beam_width}}
    if model_b is not None:
        strategies["committee"] = {}

    results = {}
    times = {}
    for name, kwargs in strategies.items():
        t0 = time.time()
        cands = sample_candidates(
            name, model, records, args.n_samples,
            model_b=model_b, config=config, **kwargs,
        )
        times[name] = time.time() - t0
        results[name] = cands
        console.print(f"[green]✔ {name}[/]: sampled {len(cands)} in {times[name]:.1f}s")

    # Top-K tables
    for name, cands in results.items():
        table = Table(title=f"{name} — top {len(cands)} (time {times[name]:.1f}s)", show_lines=False)
        table.add_column("#", justify="right", style="dim")
        table.add_column("ASIN", style="cyan")
        table.add_column("Priority", justify="right", style="bold green")
        table.add_column("Title", max_width=70)
        for i, c in enumerate(cands[:20], 1):
            table.add_row(str(i), c.parent_asin, f"{c.combined_priority:.3f}", c.text[:70])
        console.print(table)

    # Pairwise agreement
    names = list(results)
    overlap = Table(title="Pairwise agreement (Jaccard of selected ASIN sets)")
    overlap.add_column("")
    for n in names:
        overlap.add_column(n, justify="right")
    for n1 in names:
        row = [n1]
        for n2 in names:
            s1, s2 = {c.parent_asin for c in results[n1]}, {c.parent_asin for c in results[n2]}
            if n1 == n2:
                row.append("1.00")
            else:
                j = len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 0.0
                row.append(f"{j:.2f}")
        overlap.add_row(*row)
    console.print(overlap)

    # Export queues
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, cands in results.items():
        out = outdir / f"{name}.json"
        payload = [
            {
                "parent_asin": c.parent_asin,
                "text": c.text,
                "brand_hint": c.brand,
                "category": c.category,
                "uncertainty_score": c.uncertainty_score,
                "diversity_score": c.diversity_score,
                "combined_priority": c.combined_priority,
                "model_predictions": c.model_predictions,
            }
            for c in cands
        ]
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    console.print(f"\n[bold green]✔ Queues exported to {outdir}/[/]")


if __name__ == "__main__":
    main()
