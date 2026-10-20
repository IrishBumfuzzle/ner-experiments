"""Command Line Interface for the E-commerce spaCy NER pipeline."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from rich import print as rprint
from rich.console import Console
from rich.table import Table

from ecommerce_ner.active_learning import ActiveLearningOrchestrator, annotations_to_docbin
from ecommerce_ner.al_strategies import AL_STRATEGIES, sample_candidates
from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader
from ecommerce_ner.embeddings import EmbeddingStore
from ecommerce_ner.inference import EcommercePredictor
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.trainer import EcommerceNERTrainer

console = Console()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def cmd_bootstrap(args):
    """Generate silver training data from products.csv."""
    console.rule("[bold cyan]Bootstrapping Silver Training Data")
    config = PipelineConfig(text_field=args.text_field)
    if args.extended_taxonomy:
        config.taxonomy = EntityTaxonomy(extended=True)
    loader = AmazonProductsLoader(args.csv)
    bootstrapper = SilverAnnotationBootstrapper(config=config)

    with console.status(f"[bold green]Processing up to {args.limit} records from {args.csv}..."):
        result = bootstrapper.generate_silver_dataset(
            loader=loader,
            limit=args.limit,
            output_dir=args.output,
            text_field=args.text_field,
        )

    table = Table(title="Generated Silver Dataset")
    table.add_column("Split", style="cyan")
    table.add_column("Count", style="green")
    table.add_column("Path", style="magenta")
    table.add_row("Train", str(result["n_train"]), str(result["train_path"]))
    table.add_row("Dev/Val", str(result["n_val"]), str(result["val_path"]))
    table.add_row("Test", str(result["n_test"]), str(result["test_path"]))
    console.print(table)
    rprint(f"[bold green]✔ Saved silver training JSON to:[/] {result['train_json']}")


def cmd_train(args):
    """Train baseline spaCy NER model."""
    console.rule("[bold cyan]Training Baseline NER Model")
    config = PipelineConfig()
    trainer = EcommerceNERTrainer(config=config)

    train_path = Path(args.train or config.output_dir / "train.spacy")
    val_path = Path(args.val or config.output_dir / "dev.spacy")

    if not train_path.exists():
        rprint(f"[bold red]Error:[/] Training file not found at {train_path}. Run 'bootstrap' first.")
        sys.exit(1)

    rprint(f"[bold blue]Training file:[/] {train_path}")
    rprint(f"[bold blue]Validation file:[/] {val_path}")
    rprint(f"[bold blue]Epochs:[/] {args.epochs} | [bold blue]Base model:[/] {args.base_model}")

    config.base_spacy_model = args.base_model
    model, result = trainer.train(
        train_data=train_path,
        val_data=val_path if val_path.exists() else None,
        n_epochs=args.epochs,
        output_dir=args.output,
    )

    rprint(f"\n[bold green]✔ Training complete! Best validation F1: {result['best_f1']:.4f}[/]")
    rprint(f"[bold green]✔ Model saved to:[/] {result['saved_to']}")


def cmd_retrain(args):
    """Incrementally retrain model on new human annotations / corrections."""
    console.rule("[bold magenta]Incremental Retraining (Active Learning / Feedback)")
    config = PipelineConfig()
    trainer = EcommerceNERTrainer(config=config)

    feedback_path = Path(args.feedback)
    if not feedback_path.exists():
        rprint(f"[bold red]Error:[/] Feedback file not found: {feedback_path}")
        sys.exit(1)

    base_model = args.model or config.latest_model_dir
    gold_dev = config.output_dir / "gold" / "gold_dev.spacy"
    val_path = Path(args.val or (gold_dev if gold_dev.exists() else config.output_dir / "dev.spacy"))
    new_annotations = feedback_path
    if feedback_path.suffix == ".json":
        from ecommerce_ner.active_learning import drop_heldout, filter_trainable
        with open(feedback_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # drops skipped, agreement-only, and gold dev/test items (they gate model selection)
        new_annotations = drop_heldout(filter_trainable(raw), config.output_dir)
        rprint(f"[bold blue]Trainable feedback items:[/] {len(new_annotations)} of {len(raw)}")

    rprint(f"[bold blue]Loading base model from:[/] {base_model}")
    rprint(f"[bold blue]Applying feedback from:[/] {feedback_path}")
    rprint(f"[bold blue]Replay ratio:[/] {args.replay_ratio} | [bold blue]Epochs:[/] {args.epochs}")

    model, result = trainer.retrain(
        new_annotations=new_annotations,
        base_model_path=base_model,
        val_data=val_path if val_path.exists() else None,
        replay_ratio=args.replay_ratio,
        n_epochs=args.epochs,
        output_dir=args.output,
    )

    rprint(f"\n[bold green]✔ Retraining successful! Version: {result['version']}[/]")
    rprint(f"[bold green]✔ Best Val F1: {result['best_f1']:.4f}[/]")
    rprint(f"[bold green]✔ Version checkpoint saved to:[/] {result['version_dir']}")
    rprint(f"[bold green]✔ Latest model updated at:[/] {result['latest_dir']}")


def cmd_evaluate(args):
    """Evaluate a trained model against a test dataset."""
    console.rule("[bold cyan]Model Evaluation")
    config = PipelineConfig()
    trainer = EcommerceNERTrainer(config=config)

    model_path = args.model or config.latest_model_dir
    default_test = config.output_dir / "gold" / "gold_test.spacy"
    if not default_test.exists():
        default_test = config.output_dir / "test.spacy"
    test_path = Path(args.test or default_test)
    if args.detailed and not args.test:
        test_path = config.output_dir / "gold" / "gold_test.json"

    if not Path(model_path).exists():
        rprint(f"[bold red]Error:[/] Model not found at {model_path}")
        sys.exit(1)
    if not test_path.exists():
        rprint(f"[bold red]Error:[/] Test data not found at {test_path}")
        sys.exit(1)

    model = EcommerceNERModel.load(model_path, config=config)
    if args.detailed:
        _print_detailed_eval(model, test_path)
        return
    metrics = trainer.evaluate(model, test_path)

    table = Table(title=f"Evaluation Results ({metrics['n_samples']} samples)")
    table.add_column("Metric / Label", style="cyan")
    table.add_column("Precision", style="yellow")
    table.add_column("Recall", style="magenta")
    table.add_column("F1-Score", style="green")

    table.add_row(
        "[bold]OVERALL[/]",
        f"{metrics['ents_p']:.4f}",
        f"{metrics['ents_r']:.4f}",
        f"[bold]{metrics['ents_f']:.4f}[/]",
    )

    for label, s in metrics.get("ents_per_type", {}).items():
        table.add_row(label, f"{s['p']:.4f}", f"{s['r']:.4f}", f"{s['f']:.4f}")

    console.print(table)


def cmd_predict(args):
    """Run inference on text string or product sample."""
    console.rule("[bold green]NER Prediction")
    config = PipelineConfig()
    model_path = args.model or config.latest_model_dir

    if not Path(model_path).exists():
        rprint(f"[bold red]Error:[/] Model not found at {model_path}. Train a model first.")
        sys.exit(1)

    predictor = EcommercePredictor(model_path=model_path, config=config)

    if args.text:
        text = args.text
    else:
        # Load sample from products.csv
        loader = AmazonProductsLoader(args.csv)
        sample = next(loader.stream_records(limit=1, load_embeddings=False))
        text = sample.title

    res = predictor.model.predict_entities(text)

    rprint(f"\n[bold yellow]Input Text:[/] {text}\n")

    table = Table(title="Extracted Entities")
    table.add_column("Entity Text", style="bold green")
    table.add_column("Label", style="cyan")
    table.add_column("Span (Start-End)", style="magenta")
    table.add_column("Confidence", style="yellow")

    for ent in res["entities"]:
        table.add_row(
            ent["text"],
            ent["label"],
            f"{ent['start_char']} - {ent['end_char']}",
            f"{ent.get('score', 1.0):.2f}",
        )

    console.print(table)


def cmd_sample_active(args):
    """Sample candidate items for active learning.

    Strategies: see ``al_strategies.AL_STRATEGIES`` (hybrid, badge,
    badge-kmeanspp, margin, committee, random, uncertainty,
    uncertainty-cluster, coreset, neyman, ltr).
    """
    console.rule(f"[bold cyan]Active Learning Candidate Sampling (strategy: {args.strategy})")
    config = PipelineConfig()
    model_path = args.model or config.latest_model_dir

    if not Path(model_path).exists():
        rprint(f"[bold red]Error:[/] Model not found at {model_path}. Train a model first.")
        sys.exit(1)

    model = EcommerceNERModel.load(model_path, config=config)

    model_b = None
    if args.strategy == "committee":
        if args.model_b:
            model_b_path = Path(args.model_b)
        else:
            # Default: oldest versioned checkpoint next to the primary model.
            versions = sorted(Path(model_path).parent.glob("ner_v_*"))
            if not versions:
                rprint("[bold red]Error:[/] committee strategy needs --model-b (no ner_v_* checkpoints found).")
                sys.exit(1)
            model_b_path = versions[0]
        if not model_b_path.exists():
            rprint(f"[bold red]Error:[/] Model B not found at {model_b_path}.")
            sys.exit(1)
        rprint(f"Committee members: A={model_path}  B={model_b_path}")
        model_b = EcommerceNERModel.load(str(model_b_path), config=config)

    # Strategies that look at the 768d embeddings.
    needs_embeddings = args.strategy in ("hybrid", "uncertainty-cluster", "coreset", "ltr")
    loader = AmazonProductsLoader(args.csv)

    with console.status(f"[bold green]Loading records from {args.csv}..."):
        records = loader.load_batch(n_samples=args.pool_size, load_embeddings=needs_embeddings)
    if args.pool_scores:
        # Guide step 1: pre-select the most uncertain records of the cached full-pool scoring.
        from ecommerce_ner.uncertainty import load_pool_scores, top_uncertain_asins
        keep = set(top_uncertain_asins(load_pool_scores(args.pool_scores), args.pool_size))
        records = [r for r in loader.stream_records(load_embeddings=needs_embeddings) if r.parent_asin in keep]
        rprint(f"Pre-selected {len(records)} top-uncertain records from {args.pool_scores}")

    strategy_kwargs = {"text_field": args.text_field, "random_state": args.random_state}
    if args.strategy == "hybrid":
        strategy_kwargs = {
            "uncertainty_weight": args.uncertainty_weight,
            "diversity_weight": args.diversity_weight,
        }
    elif args.strategy in ("margin", "uncertainty", "uncertainty-cluster", "neyman", "ltr"):
        strategy_kwargs["beam_width"] = args.beam_width
    ltr_sampler = None
    if args.strategy == "ltr":
        from ecommerce_ner.al_strategies import OnlineLTRSampler
        state = Path(args.ltr_state)
        ltr_sampler = OnlineLTRSampler.load(state, model) if state.exists() else OnlineLTRSampler(model)
        ltr_sampler._pending = []
        strategy_kwargs["ltr_sampler"] = ltr_sampler

    with console.status(f"[bold green]Running {args.strategy} strategy..."):
        candidates = sample_candidates(
            args.strategy,
            model=model,
            records=records,
            n_samples=args.n_samples,
            model_b=model_b,
            config=config,
            **strategy_kwargs,
        )
    if ltr_sampler is not None:
        ltr_sampler.save(args.ltr_state)
        rprint(f"LTR state (with pending top-k rounds) saved to {args.ltr_state}")

    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    export_data = []
    for c in candidates:
        export_data.append({
            "parent_asin": c.parent_asin,
            "text": c.text,
            "brand_hint": c.brand,
            "category": c.category,
            "uncertainty_score": c.uncertainty_score,
            "diversity_score": c.diversity_score,
            "combined_priority": c.combined_priority,
            "model_predictions": c.model_predictions,
        })

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2)

    table = Table(title=f"Sampled Top {len(candidates)} Active Learning Candidates")
    table.add_column("ASIN", style="cyan")
    table.add_column("Title", style="white")
    table.add_column("Uncertainty", style="yellow")
    table.add_column("Diversity", style="magenta")
    table.add_column("Priority", style="bold green")

    for c in candidates[:10]:
        title_snippet = c.text[:50] + "..." if len(c.text) > 50 else c.text
        table.add_row(
            c.parent_asin,
            title_snippet,
            f"{c.uncertainty_score:.2f}",
            f"{c.diversity_score:.2f}",
            f"{c.combined_priority:.2f}",
        )

    console.print(table)
    rprint(f"\n[bold green]✔ Exported active learning queue to:[/] {out_file.resolve()}")


def cmd_convert_annotations(args):
    """Step 4: Convert human-approved JSON annotations to a spaCy DocBin (.spacy) file."""
    console.rule("[bold cyan]Converting JSON Annotations → spaCy DocBin")
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        rprint(f"[bold red]Error:[/] Input file not found: {input_path}")
        sys.exit(1)

    rprint(f"[bold blue]Input JSON:[/] {input_path}")
    rprint(f"[bold blue]Output .spacy:[/] {output_path}")

    with console.status("[bold green]Converting annotations..."):
        out = annotations_to_docbin(annotations=input_path, output_path=output_path)

    rprint(f"\n[bold green]✔ DocBin written to:[/] {out.resolve()}")


def cmd_run_cycle(args):
    """Run a complete active learning cycle (Steps 1–6) and report results."""
    console.rule("[bold magenta]Active Learning: Full 6-Step Cycle")
    config = PipelineConfig()
    orchestrator = ActiveLearningOrchestrator(config=config)

    annotations = Path(args.annotations) if args.annotations else None
    if annotations and not annotations.exists():
        rprint(f"[bold red]Error:[/] Annotations file not found: {annotations}")
        sys.exit(1)

    rprint(f"[bold blue]Pool size:[/] {args.pool_size}  |  [bold blue]Annotation budget (K):[/] {args.n_samples}")
    rprint(f"[bold blue]Replay ratio:[/] {args.replay_ratio}  |  [bold blue]Epochs:[/] {args.epochs}")
    if annotations:
        rprint(f"[bold blue]Annotations:[/] {annotations}")
    else:
        rprint("[yellow]No --annotations provided — will execute Steps 1–3 only (sampling).[/]")

    with console.status("[bold green]Running active learning cycle..."):
        result = orchestrator.run_cycle(
            csv_path=args.csv,
            pool_size=args.pool_size,
            n_samples=args.n_samples,
            uncertainty_weight=args.uncertainty_weight,
            diversity_weight=args.diversity_weight,
            annotations=annotations,
            replay_ratio=args.replay_ratio,
            n_epochs=args.epochs,
            push_to_studio=args.push_to_studio,
            studio_host=args.studio_host,
            studio_port=args.studio_port,
            strategy=args.strategy,
            gate_data=args.gate_data,
            val_data=args.val_data,
            min_f1_improvement=args.min_f1_improvement,
        )

    from rich.table import Table
    table = Table(title=f"Cycle {result.cycle_number} Summary")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Version", result.version)
    table.add_row("New Samples", str(result.new_samples))
    table.add_row("Total Training Samples", str(result.total_training_samples))
    table.add_row("Pre-Retrain Test F1", f"{result.pre_retrain_f1:.4f}")
    table.add_row("Post-Retrain Test F1", f"{result.post_retrain_f1:.4f}")
    table.add_row("F1 Delta", f"{result.f1_delta:+.4f}")
    table.add_row("Model Swapped", "✔ Yes" if result.model_swapped else "✘ No")
    table.add_row("Strategy", result.strategy)
    table.add_row("Gate Set", result.gate_set or "—")
    for label, sc in sorted(result.post_per_label.items()):
        before = result.pre_per_label.get(label, {}).get("f", 0.0)
        table.add_row(f"  {label} F1", f"{before:.4f} → {sc['f']:.4f}")
    table.add_row("Queue Path", result.queue_path)
    table.add_row("DocBin Path", result.docbin_path)
    console.print(table)

    if result.version != "pending":
        rprint(f"\n[bold green]✔ Cycle {result.cycle_number} complete![/] {result}")
    else:
        rprint("\n[bold yellow]Steps 1–3 complete. Annotate the queue and re-run with --annotations to close the loop.[/]")


def cmd_studio(args):
    """Launch the Human-in-the-Loop Active Learning Annotation Studio Web App."""
    import uvicorn
    console.rule("[bold magenta]Starting E-Commerce NER Annotation Studio")
    rprint(f"[bold green]✔ Server starting on http://{args.host}:{args.port}[/]")
    rprint("[cyan]Press Ctrl+C to stop.[/]")
    uvicorn.run("ecommerce_ner.web.app:app", host=args.host, port=args.port, reload=args.reload)


def _print_detailed_eval(model, test_path):
    """Gold-set evaluation with macro / per-category / demand-weighted F1."""
    from ecommerce_ner.evaluation import evaluate_detailed
    items = json.loads(Path(test_path).read_text(encoding="utf-8"))
    m = evaluate_detailed(model, items)
    table = Table(title=f"Detailed evaluation on {test_path} ({m['n_docs']} docs)")
    for col in ("Label", "P", "R", "F1", "Support"):
        table.add_column(col)
    table.add_row("[bold]MICRO[/]", f"{m['ents_p']:.4f}", f"{m['ents_r']:.4f}", f"[bold]{m['ents_f']:.4f}[/]", "")
    table.add_row("[bold]MACRO[/]", "", "", f"{m['macro_f']:.4f}", "")
    for lab, sc in m["per_label"].items():
        table.add_row(lab, f"{sc['p']:.4f}", f"{sc['r']:.4f}", f"{sc['f']:.4f}", str(sc["support"]))
    console.print(table)
    cat = Table(title=f"Per category (F1 std across categories with ≥10 docs: {m['category_f_std']:.4f})")
    for col in ("Category", "Docs", "F1"):
        cat.add_column(col)
    for h, sc in sorted(m["per_category"].items(), key=lambda kv: -kv[1]["n_docs"]):
        cat.add_row(h, str(sc["n_docs"]), f"{sc['f']:.4f}")
    console.print(cat)


def cmd_cache_records(args):
    """Cache ProductRecords (metadata + embeddings) so experiments skip re-streaming the CSV."""
    from ecommerce_ner.evaluation import GOLD_SPLITS, load_gold_split
    from ecommerce_ner.record_cache import build_record_cache
    config = PipelineConfig()
    asins = None
    out = args.output
    if args.gold:
        asins = set()
        for split in GOLD_SPLITS:
            asins |= {g["parent_asin"] for g in load_gold_split(split)}
        out = out or str(config.output_dir / "gold" / "gold_records")
    out = out or str(config.output_dir / "record_cache")
    with console.status("[bold green]Streaming products.csv..."):
        n = build_record_cache(args.csv, out, asins=asins, limit=args.limit)
    rprint(f"[bold green]✔ Cached {n} records to[/] {out}.npz / .jsonl")


def cmd_score_pool(args):
    """Batch job (guide step 1): score every product once and cache the doubt scores."""
    from ecommerce_ner.uncertainty import score_pool_csv
    config = PipelineConfig()
    model = EcommerceNERModel.load(args.model or config.latest_model_dir, config=config)
    with console.status(f"[bold green]Scoring {args.limit or 'all'} records..."):
        summary = score_pool_csv(model, args.csv, args.output, limit=args.limit, text_field=args.text_field,
                                 beam_width=args.beam_width, mandatory_weight=args.mandatory_weight)
    rprint(summary)


def cmd_calibrate(args):
    """Fit the entity-confidence calibrator on gold dev and tune the KG gate tau."""
    from ecommerce_ner.calibration import calibrate_model
    from ecommerce_ner.evaluation import load_gold_split
    config = PipelineConfig()
    model_dir = Path(args.model or config.latest_model_dir)
    model = EcommerceNERModel.load(model_dir, config=config)
    fit = json.loads(Path(args.dev).read_text(encoding="utf-8")) if args.dev else load_gold_split("dev")
    held = json.loads(Path(args.eval).read_text(encoding="utf-8")) if args.eval else None
    cal = calibrate_model(model, fit, held, method=args.method, per_label=args.per_label,
                          target_precision=args.target_precision, beam_width=args.beam_width,
                          calibrator=args.calibrator, z=args.gate_z)
    path = cal.save(Path(args.output) if args.output else model_dir)
    r = cal.report
    table = Table(title=f"Confidence calibration ({args.method}) — {r['n_fit_pairs']} fit / {r['n_eval_pairs']} eval spans")
    table.add_column("Metric")
    table.add_column("Raw beam score")
    table.add_column("Calibrated")
    table.add_row("ECE", f"{r['ece_raw']:.4f}", f"{r['ece_calibrated']:.4f}")
    table.add_row("Brier", f"{r['brier_raw']:.4f}", f"{r['brier_calibrated']:.4f}")
    console.print(table)
    th = r["threshold"]
    rprint(f"Gate for precision ≥ {th['target_precision']}: [bold]tau = {th['tau']}[/] "
           f"(precision {th['precision']}, {th['pass_rate']:.1%} of entities auto-ingested)")
    rprint(f"[bold green]✔ Calibrator saved to[/] {path}")


def cmd_agreement(args):
    """Inter-annotator agreement between two annotation files (matched by ASIN)."""
    from ecommerce_ner.agreement import span_agreement
    a = json.loads(Path(args.a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.b).read_text(encoding="utf-8"))
    res = span_agreement(a, b)
    rprint(res)
    if args.threshold is not None and res["n_docs"]:
        ok = res["token_kappa"] is not None and res["token_kappa"] >= args.threshold
        rprint(f"[bold {'green' if ok else 'red'}]{'✔' if ok else '✘'} token kappa "
               f"{res['token_kappa']} vs threshold {args.threshold}[/]")


def cmd_agreement_sample(args):
    """Export items for double labelling (Studio queue without pre-annotations)."""
    from ecommerce_ner.agreement import export_double_label_sample
    from ecommerce_ner.evaluation import load_gold_split
    items = load_gold_split(args.split)
    out = export_double_label_sample(items, args.output, n=args.n, seed=args.seed)
    rprint(f"[bold green]✔ {args.n} items written to[/] {out} — load it as the Studio queue "
           f"(copy over data_processed/active_learning_queue.json), label independently, then run "
           f"`ecommerce-ner agreement --a data_processed/gold/gold_{args.split}.json --b <your annotations>`")


def cmd_simulate(args):
    """One simulated-annotator AL run (Level 2 harness) for a strategy and seed."""
    from ecommerce_ner.simulation import GoldData, SimulationConfig, run_simulation
    config = PipelineConfig()
    cfg = SimulationConfig(strategy=args.strategy, seed=args.seed, n_seed=args.n_seed, budget=args.budget,
                           n_rounds=args.rounds, replay_ratio=args.replay_ratio, recipe=args.recipe,
                           swap_gate=args.swap_gate, pool_subsample=args.pool_subsample)
    out = Path(args.output or config.output_dir / "experiments" / "simulate" / f"{args.strategy}_seed{args.seed}.json")
    res = run_simulation(cfg, GoldData.load(), config.output_dir / "experiments" / "start_models", out)
    table = Table(title=f"{args.strategy} seed={args.seed}: learning curve on gold test")
    for col in ("Round", "Labels", "Micro F1", "Macro F1", "Cat. F1 std", "Dev F1"):
        table.add_column(col)
    for c in res["curve"]:
        t = c["test"]
        table.add_row(str(c["round"]), str(c["labels"]), f"{t['ents_f']:.4f}", f"{t['macro_f']:.4f}",
                      f"{t['category_f_std']:.4f}", f"{c['dev_f']:.4f}")
    console.print(table)
    rprint(f"AUC(F1) = {res['auc_f']:.4f} — written to {out}")


def _llm_judge(args):
    from ecommerce_ner.judge import LLMJudge
    from ecommerce_ner.llm_client import OpenAICompatibleClient
    if not args.llm_base_url:
        return None
    client = OpenAICompatibleClient(base_url=args.llm_base_url, model=args.llm_model,
                                    llama_cpp=not args.hosted_api)
    return LLMJudge(client)


def cmd_triage(args):
    """Stages 2-4: confidence gate -> LLM Judge -> disagreement pool, ingesting into the KG."""
    from ecommerce_ner.calibration import load_model_calibrator
    from ecommerce_ner.kg import KnowledgeGraph
    from ecommerce_ner.strata import prioritise
    from ecommerce_ner.triage import TriagePipeline, select_review_batch
    config = PipelineConfig()
    model_dir = Path(args.model or config.latest_model_dir)
    model = EcommerceNERModel.load(model_dir, config=config)
    calibrator = load_model_calibrator(model_dir)
    tau = args.tau
    if tau is None:
        tau = calibrator.report.get("threshold", {}).get("tau", 0.9) if calibrator else 0.9
    if calibrator is None:
        rprint("[yellow]No calibration.json next to the model — gating raw beam scores "
               "(run `ecommerce-ner calibrate` first).[/]")
    loader = AmazonProductsLoader(args.csv)
    recs = list(loader.stream_records(limit=args.limit, load_embeddings=False))
    if args.prioritise:
        recs = prioritise(recs)
    records = [{"parent_asin": r.parent_asin, "text": r.title, "brand_hint": r.brand, "category": r.main_category,
                "features_text": r.features_text, "description_text": r.description_text} for r in recs]
    judge = _llm_judge(args)
    if judge is None:
        rprint("[yellow]No --llm-base-url: every uncertain record goes to the disagreement pool (no-Judge mode).[/]")
    kg = KnowledgeGraph()
    outcome = TriagePipeline(model, tau=tau, calibrator=calibrator, judge=judge, kg=kg,
                             model_version=model_dir.name, max_judge=args.max_judge).run(
        records, context_fields=("features_text", "description_text") if args.context else ())
    review = select_review_batch(outcome.disagreement_pool, args.budget, stratified=not args.no_stratify)
    Path(args.queue_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.queue_output).write_text(json.dumps([it.queue_row() for it in review], indent=2, ensure_ascii=False))
    out_dir = Path(args.kg_output)
    out_dir.mkdir(parents=True, exist_ok=True)
    kg.to_jsonl(out_dir / "kg_edges.jsonl")
    kg.to_neo4j_csv(out_dir / "neo4j")
    (out_dir / "audit_sample.json").write_text(json.dumps(outcome.audit_sample, indent=2, ensure_ascii=False))
    rprint(outcome.stats)
    rprint(f"[bold green]✔ Review queue ({len(review)} of {len(outcome.disagreement_pool)} disputed):[/] "
           f"{args.queue_output}\n[bold green]✔ KG:[/] {out_dir}/kg_edges.jsonl, {out_dir}/neo4j/ "
           f"({kg.stats().get('edges', 0)} edges); audit sample: {out_dir}/audit_sample.json")


def cmd_kg_build(args):
    """Build the KG from annotations (gold / human-verified) and export JSONL + Neo4j CSV."""
    from ecommerce_ner.kg import KnowledgeGraph
    items = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    kg = KnowledgeGraph()
    for it in items:
        if it.get("action") == "skipped":
            continue
        kg.add_record(it, route=args.route)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    kg.to_jsonl(out_dir / "kg_edges.jsonl")
    kg.to_neo4j_csv(out_dir / "neo4j")
    rprint(kg.stats())
    rprint(f"[bold green]✔ KG written to[/] {out_dir}")


def cmd_schedule(args):
    """Run AL cycles on a schedule until a stopping criterion fires (cron: use --once)."""
    from ecommerce_ner.scheduler import CycleScheduler, StoppingCriteria
    config = PipelineConfig()
    sched = CycleScheduler(
        ActiveLearningOrchestrator(config=config),
        annotations_path=args.annotations,
        criteria=StoppingCriteria(max_cycles=args.max_cycles, patience=args.patience, target_f1=args.target_f1,
                                  max_labels=args.max_labels),
        min_new_annotations=args.min_new,
        cycle_kwargs={"csv_path": args.csv, "pool_size": args.pool_size, "n_samples": args.n_samples,
                      "strategy": args.strategy, "replay_ratio": args.replay_ratio, "n_epochs": args.epochs},
    )
    if args.once:
        out = sched.tick()
        rprint({k: v for k, v in out.items() if k != "result"})
        if "result" in out:
            r = out["result"]
            rprint(f"cycle {r['cycle_number']}: {r['version']} F1 {r['pre_retrain_f1']:.4f} → "
                   f"{r['post_retrain_f1']:.4f} swapped={r['model_swapped']}")
        return
    reason = sched.run_forever(interval_s=args.interval)
    rprint(f"[bold yellow]Scheduler stopped:[/] {reason}")


#: ``experiment <level>`` -> (runner script, leading runner args)
EXPERIMENT_RUNNERS = {
    "level1": ("level1_benchmark.py", []),
    "level1-tune": ("level1_benchmark.py", ["tune"]),
    "level2": ("level2_samplers.py", []),
    "level2-tune": ("tune_level2.py", []),
    "level3": ("level3_systems.py", []),
    # BADGE vs random at scale (docs/superpowers/specs/2026-10-16-badge-vs-random-at-scale-design.md)
    "scale-prep": ("scale_prep.py", []),                 # fetch | split | inputs | finalize | check-annotator
    "badge-scale": ("badge_scale.py", []),               # run | timing | learning-curve
    "badge-scale-report": ("badge_scale_report.py", []),
}


def cmd_experiment(args):
    """Run a study runner from experiments/ with its own arguments.

    ``level1-tune`` / ``level2-tune`` are the equal-budget tuning sweeps
    (``level1_benchmark.py tune`` and ``tune_level2.py``).
    """
    import runpy
    script_name, prefix = EXPERIMENT_RUNNERS[args.level]
    script = Path(__file__).resolve().parents[1] / "experiments" / script_name
    if not script.exists():
        rprint(f"[bold red]Error:[/] {script} not found (the experiments/ runners ship with the repo, not the wheel).")
        sys.exit(1)
    sys.argv = [str(script), *prefix, *args.runner_args]
    runpy.run_path(str(script), run_name="__main__")


def main():
    parser = argparse.ArgumentParser(description="E-commerce Retrainable spaCy NER Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # convert-annotations (Step 4)
    p_convert = subparsers.add_parser(
        "convert-annotations",
        help="Step 4: Convert human-approved JSON annotations to spaCy DocBin (.spacy)",
    )
    p_convert.add_argument("--input", required=True, help="Input JSON annotations file")
    p_convert.add_argument(
        "--output", default="data_processed/new_annotations.spacy", help="Output .spacy path"
    )
    p_convert.set_defaults(func=cmd_convert_annotations)

    # run-cycle (Steps 1–6)
    p_cycle = subparsers.add_parser(
        "run-cycle",
        help="Run a complete active learning cycle (Steps 1–6): sample → annotate → retrain → eval",
    )
    p_cycle.add_argument("--csv", default="products.csv", help="Path to products.csv")
    p_cycle.add_argument("--pool-size", type=int, default=5000, help="Unlabeled pool size to score")
    p_cycle.add_argument("--n-samples", type=int, default=50, help="Annotation budget (K)")
    p_cycle.add_argument("--uncertainty-weight", type=float, default=0.6, help="Uncertainty blend weight")
    p_cycle.add_argument("--diversity-weight", type=float, default=0.4, help="Diversity blend weight")
    p_cycle.add_argument(
        "--annotations",
        default=None,
        help="Path to collected human annotations JSON (Steps 4–6). Omit to run Steps 1–3 only.",
    )
    p_cycle.add_argument("--replay-ratio", type=float, default=0.8, help="Exemplar replay fraction")
    p_cycle.add_argument("--epochs", type=int, default=6, help="Retraining epochs")
    p_cycle.add_argument(
        "--push-to-studio",
        action="store_true",
        help="POST candidate queue to running Web Studio after sampling",
    )
    p_cycle.add_argument("--studio-host", default="127.0.0.1", help="Studio host for push")
    p_cycle.add_argument("--studio-port", type=int, default=8000, help="Studio port for push")
    p_cycle.add_argument("--strategy", choices=list(AL_STRATEGIES), default="hybrid", help="AL query strategy")
    p_cycle.add_argument("--gate-data", default=None, help="Swap-gate set (default: gold test, else silver test)")
    p_cycle.add_argument("--val-data", default=None, help="Early-stopping set (default: gold dev, else silver dev)")
    p_cycle.add_argument("--min-f1-improvement", type=float, default=0.0, help="Swap only if F1 delta >= this")
    p_cycle.set_defaults(func=cmd_run_cycle)

    # schedule (step 6 automation)
    p_sched = subparsers.add_parser("schedule", help="Run AL cycles on a schedule with stopping criteria")
    p_sched.add_argument("--once", action="store_true", help="One scheduling decision (for cron)")
    p_sched.add_argument("--interval", type=float, default=1800.0, help="Seconds between ticks")
    p_sched.add_argument("--annotations", default=None, help="Human annotations JSON (default: Studio output)")
    p_sched.add_argument("--min-new", type=int, default=20, help="New trainable annotations needed for a cycle")
    p_sched.add_argument("--max-cycles", type=int, default=None)
    p_sched.add_argument("--patience", type=int, default=3, help="Stop after N cycles without a swap")
    p_sched.add_argument("--target-f1", type=float, default=None, help="Stop once gate F1 reaches this")
    p_sched.add_argument("--max-labels", type=int, default=None, help="Human label budget")
    p_sched.add_argument("--csv", default="products.csv")
    p_sched.add_argument("--pool-size", type=int, default=5000)
    p_sched.add_argument("--n-samples", type=int, default=50)
    p_sched.add_argument("--strategy", choices=list(AL_STRATEGIES), default="uncertainty-cluster")
    p_sched.add_argument("--replay-ratio", type=float, default=0.8)
    p_sched.add_argument("--epochs", type=int, default=6)
    p_sched.set_defaults(func=cmd_schedule)

    # cache-records
    p_cache = subparsers.add_parser("cache-records", help="Cache records + embeddings for fast experiments")
    p_cache.add_argument("--csv", default="products.csv")
    p_cache.add_argument("--gold", action="store_true", help="Only the gold-set ASINs")
    p_cache.add_argument("--limit", type=int, default=None)
    p_cache.add_argument("--output", default=None, help="Cache path prefix (writes .npz + .jsonl)")
    p_cache.set_defaults(func=cmd_cache_records)

    # score-pool (guide step 1 batch job)
    p_score = subparsers.add_parser("score-pool", help="Score the whole corpus once and cache doubt scores")
    p_score.add_argument("--csv", default="products.csv")
    p_score.add_argument("--model", help="Model directory")
    p_score.add_argument("--output", default="data_processed/pool_scores.npz")
    p_score.add_argument("--limit", type=int, default=None)
    p_score.add_argument("--beam-width", type=int, default=4)
    p_score.add_argument("--mandatory-weight", type=float, default=0.2)
    p_score.add_argument("--text-field", choices=["title", "full"], default="title")
    p_score.set_defaults(func=cmd_score_pool)

    # calibrate
    p_cal = subparsers.add_parser("calibrate", help="Calibrate entity confidence on gold dev; tune the KG gate")
    p_cal.add_argument("--model", help="Model directory (calibration.json is saved next to it)")
    p_cal.add_argument("--dev", default=None, help="Fit set JSON (default: gold dev)")
    p_cal.add_argument("--eval", default=None, help="Held-out JSON for ECE / tau (default: half of --dev)")
    p_cal.add_argument("--method", choices=["isotonic", "platt"], default="isotonic")
    p_cal.add_argument("--per-label", action="store_true")
    p_cal.add_argument("--target-precision", type=float, default=0.9)
    p_cal.add_argument("--calibrator", choices=["isotonic", "per-label", "features"], default=None,
                       help="Calibrator family (overrides --method/--per-label; the study default is features)")
    p_cal.add_argument("--gate-z", type=float, default=1.0,
                       help="tau needs the Wilson lower bound (z SEs) of held-out precision to reach the target; 0 = point estimate")
    p_cal.add_argument("--beam-width", type=int, default=4)
    p_cal.add_argument("--output", default=None, help="Where to save (default: the model dir)")
    p_cal.set_defaults(func=cmd_calibrate)

    # agreement
    p_agree = subparsers.add_parser("agreement", help="Inter-annotator agreement between two annotation files")
    p_agree.add_argument("--a", required=True)
    p_agree.add_argument("--b", required=True)
    p_agree.add_argument("--threshold", type=float, default=None, help="Required token kappa")
    p_agree.set_defaults(func=cmd_agreement)
    p_asamp = subparsers.add_parser("agreement-sample", help="Export items for double labelling")
    p_asamp.add_argument("--split", default="train",
                         help="Gold split to sample (default train: dev/test are early-stopping/reporting sets)")
    p_asamp.add_argument("--n", type=int, default=100)
    p_asamp.add_argument("--seed", type=int, default=42)
    p_asamp.add_argument("--output", default="data_processed/agreement_queue.json")
    p_asamp.set_defaults(func=cmd_agreement_sample)

    # simulate (Level 2 harness, single run)
    p_sim = subparsers.add_parser("simulate", help="Simulated-annotator AL run on the gold pool")
    p_sim.add_argument("--strategy", choices=list(AL_STRATEGIES), default="random")
    p_sim.add_argument("--seed", type=int, default=0)
    p_sim.add_argument("--n-seed", type=int, default=100)
    p_sim.add_argument("--budget", type=int, default=50)
    p_sim.add_argument("--rounds", type=int, default=8)
    p_sim.add_argument("--replay-ratio", type=float, default=0.8)
    p_sim.add_argument("--recipe", choices=["incremental", "scratch"], default="incremental")
    p_sim.add_argument("--swap-gate", action="store_true")
    p_sim.add_argument("--pool-subsample", type=int, default=None)
    p_sim.add_argument("--output", default=None)
    p_sim.set_defaults(func=cmd_simulate)

    # triage (stages 2-4) and KG export
    p_tri = subparsers.add_parser("triage", help="Confidence gate -> LLM Judge -> review queue, building the KG")
    p_tri.add_argument("--csv", default="products.csv")
    p_tri.add_argument("--model", help="Model directory")
    p_tri.add_argument("--limit", type=int, default=500, help="Records to ingest")
    p_tri.add_argument("--prioritise", action="store_true", help="Highest demand first (rating_number x category weight)")
    p_tri.add_argument("--tau", type=float, default=None, help="Gate threshold (default: from calibration.json)")
    p_tri.add_argument("--budget", type=int, default=50, help="Human review budget")
    p_tri.add_argument("--max-judge", type=int, default=None,
                       help="Cap on LLM Judge calls; the overflow is deferred (not judged, not ingested)")
    p_tri.add_argument("--no-stratify", action="store_true", help="Top disagreement instead of Neyman allocation")
    p_tri.add_argument("--context", action="store_true", help="Give the Judge features/description text")
    p_tri.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL"),
                       help="OpenAI-compatible endpoint for the Judge (e.g. llama.cpp server)")
    p_tri.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "qwen3.6-35b-a3b"))
    p_tri.add_argument("--hosted-api", action="store_true", help="Not llama.cpp: drop llama.cpp-only request fields")
    p_tri.add_argument("--queue-output", default="data_processed/review_queue.json")
    p_tri.add_argument("--kg-output", default="data_processed/kg")
    p_tri.set_defaults(func=cmd_triage)
    p_kg = subparsers.add_parser("kg-build", help="Build the KG from annotations and export JSONL + Neo4j CSV")
    p_kg.add_argument("--annotations", default="data_processed/gold/gold_train.json")
    p_kg.add_argument("--route", choices=["auto", "judge", "human"], default="human")
    p_kg.add_argument("--output", default="data_processed/kg_gold")
    p_kg.set_defaults(func=cmd_kg_build)

    # experiment runners (study Levels 1-3)
    p_exp = subparsers.add_parser(
        "experiment", help="Run a study runner: level1 (online LTR vs bandits), level2 (AL samplers), level3 (systems), "
                           "scale-prep / badge-scale / badge-scale-report (BADGE vs random at scale)")
    p_exp.add_argument("level", choices=list(EXPERIMENT_RUNNERS))
    p_exp.add_argument("runner_args", nargs=argparse.REMAINDER, help="Arguments passed to the runner (see its --help)")
    p_exp.set_defaults(func=cmd_experiment)

    # studio / web
    p_studio = subparsers.add_parser("studio", help="Launch Human Annotation & Active Learning Web Studio")
    p_studio.add_argument("--host", default="127.0.0.1", help="Server host IP")
    p_studio.add_argument("--port", type=int, default=8000, help="Server port")
    p_studio.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    p_studio.set_defaults(func=cmd_studio)

    p_web = subparsers.add_parser("web", help="Alias for studio")
    p_web.add_argument("--host", default="127.0.0.1", help="Server host IP")
    p_web.add_argument("--port", type=int, default=8000, help="Server port")
    p_web.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    p_web.set_defaults(func=cmd_studio)

    # bootstrap
    p_boot = subparsers.add_parser("bootstrap", help="Generate silver annotations from products.csv")
    p_boot.add_argument("--csv", default="products.csv", help="Path to products.csv")
    p_boot.add_argument("--limit", type=int, default=3000, help="Number of records to process")
    p_boot.add_argument("--output", default="data_processed", help="Output directory for .spacy files")
    p_boot.add_argument("--text-field", choices=["title", "full"], default="title",
                        help="full = title | features | description")
    p_boot.add_argument("--extended-taxonomy", action="store_true", help="Add the TECH_SPEC label")
    p_boot.set_defaults(func=cmd_bootstrap)

    # train
    p_train = subparsers.add_parser("train", help="Train baseline spaCy NER model")
    p_train.add_argument("--train", help="Path to train.spacy")
    p_train.add_argument("--val", help="Path to dev.spacy")
    p_train.add_argument("--epochs", type=int, default=10, help="Training epochs")
    p_train.add_argument("--base-model", default="en_core_web_sm", help="Base spaCy model or blank:en")
    p_train.add_argument("--output", default="models/ner_latest", help="Output model directory")
    p_train.set_defaults(func=cmd_train)

    # retrain
    p_retrain = subparsers.add_parser("retrain", help="Incrementally retrain model on new feedback")
    p_retrain.add_argument("--feedback", required=True, help="JSON file containing new human annotations")
    p_retrain.add_argument("--model", help="Base model directory to fine-tune")
    p_retrain.add_argument("--val", help="Validation dataset path")
    p_retrain.add_argument("--replay-ratio", type=float, default=0.8, help="Proportion of replay buffer samples")
    p_retrain.add_argument("--epochs", type=int, default=6, help="Retraining epochs")
    p_retrain.add_argument("--output", default="models/ner_latest", help="Output model directory")
    p_retrain.set_defaults(func=cmd_retrain)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate model on test dataset")
    p_eval.add_argument("--model", help="Path to model directory")
    p_eval.add_argument("--test", help="Path to test set (.spacy, or gold .json with --detailed)")
    p_eval.add_argument("--detailed", action="store_true",
                        help="Macro / per-category / demand-weighted F1 on a gold JSON (default gold test)")
    p_eval.set_defaults(func=cmd_evaluate)

    # predict
    p_pred = subparsers.add_parser("predict", help="Predict entities on raw text")
    p_pred.add_argument("--text", help="Text to extract entities from")
    p_pred.add_argument("--csv", default="products.csv", help="products.csv path if text is not provided")
    p_pred.add_argument("--model", help="Path to model directory")
    p_pred.set_defaults(func=cmd_predict)

    # sample-active
    p_active = subparsers.add_parser("sample-active", help="Sample active learning candidate pool")
    p_active.add_argument("--csv", default="products.csv", help="Path to products.csv")
    p_active.add_argument("--model", help="Model directory")
    p_active.add_argument("--pool-size", type=int, default=500, help="Initial candidate pool size to load")
    p_active.add_argument("--n-samples", type=int, default=30, help="Number of items to sample for labeling")
    p_active.add_argument("--strategy", choices=list(AL_STRATEGIES), default="hybrid",
                          help="Query strategy: hybrid (uncertainty+diversity), badge (gradient embeddings), margin (beam gap), committee (2-model disagreement)")
    p_active.add_argument("--model-b", help="Second checkpoint for the committee strategy (default: oldest ner_v_* next to the model)")
    p_active.add_argument("--beam-width", type=int, default=8, help="Beam width for the margin strategy")
    p_active.add_argument("--random-state", type=int, default=42, help="RNG seed (BADGE, K-Means, random, core-set)")
    p_active.add_argument("--text-field", choices=["title", "full"], default="title")
    p_active.add_argument("--pool-scores", default=None,
                          help="Cached full-pool scores (score-pool): draw the pool from the top-uncertain records")
    p_active.add_argument("--ltr-state", default="data_processed/ltr_state.json", help="Online-LTR learner state")
    p_active.add_argument("--uncertainty-weight", type=float, default=0.6, help="Weight for uncertainty (hybrid strategy)")
    p_active.add_argument("--diversity-weight", type=float, default=0.4, help="Weight for embedding diversity (hybrid strategy)")
    p_active.add_argument("--output", default="data_processed/active_learning_queue.json", help="Export file")
    p_active.set_defaults(func=cmd_sample_active)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
