"""Command Line Interface for the E-commerce spaCy NER pipeline."""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from rich import print as rprint
from rich.console import Console
from rich.table import Table

from ecommerce_ner.active_learning import ActiveLearningOrchestrator, annotations_to_docbin
from ecommerce_ner.al_strategies import AL_STRATEGIES, sample_candidates
from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import PipelineConfig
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
    config = PipelineConfig()
    loader = AmazonProductsLoader(args.csv)
    bootstrapper = SilverAnnotationBootstrapper(config=config)

    with console.status(f"[bold green]Processing up to {args.limit} records from {args.csv}..."):
        result = bootstrapper.generate_silver_dataset(
            loader=loader,
            limit=args.limit,
            output_dir=args.output,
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
    val_path = Path(args.val or config.output_dir / "dev.spacy")

    rprint(f"[bold blue]Loading base model from:[/] {base_model}")
    rprint(f"[bold blue]Applying feedback from:[/] {feedback_path}")
    rprint(f"[bold blue]Replay ratio:[/] {args.replay_ratio} | [bold blue]Epochs:[/] {args.epochs}")

    model, result = trainer.retrain(
        new_annotations=feedback_path,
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
    test_path = Path(args.test or config.output_dir / "test.spacy")

    if not Path(model_path).exists():
        rprint(f"[bold red]Error:[/] Model not found at {model_path}")
        sys.exit(1)
    if not test_path.exists():
        rprint(f"[bold red]Error:[/] Test data not found at {test_path}")
        sys.exit(1)

    model = EcommerceNERModel.load(model_path, config=config)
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

    Strategies: hybrid (uncertainty + 768d diversity), badge (diverse gradient
    embeddings), margin (beam-parse confidence gap), committee (2-model
    disagreement).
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

    # Only the hybrid strategy needs the 768d embeddings.
    needs_embeddings = args.strategy == "hybrid"
    loader = AmazonProductsLoader(args.csv)

    with console.status(f"[bold green]Loading records from {args.csv}..."):
        records = loader.load_batch(n_samples=args.pool_size, load_embeddings=needs_embeddings)

    strategy_kwargs = {}
    if args.strategy == "hybrid":
        strategy_kwargs = {
            "uncertainty_weight": args.uncertainty_weight,
            "diversity_weight": args.diversity_weight,
        }
    elif args.strategy == "badge":
        strategy_kwargs = {"random_state": args.random_state}
    elif args.strategy == "margin":
        strategy_kwargs = {"beam_width": args.beam_width}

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
    p_cycle.add_argument("--replay-ratio", type=float, default=0.25, help="Exemplar replay fraction")
    p_cycle.add_argument("--epochs", type=int, default=6, help="Retraining epochs")
    p_cycle.add_argument(
        "--push-to-studio",
        action="store_true",
        help="POST candidate queue to running Web Studio after sampling",
    )
    p_cycle.add_argument("--studio-host", default="127.0.0.1", help="Studio host for push")
    p_cycle.add_argument("--studio-port", type=int, default=8000, help="Studio port for push")
    p_cycle.set_defaults(func=cmd_run_cycle)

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
    p_retrain.add_argument("--replay-ratio", type=float, default=0.25, help="Proportion of replay buffer samples")
    p_retrain.add_argument("--epochs", type=int, default=6, help="Retraining epochs")
    p_retrain.add_argument("--output", default="models/ner_latest", help="Output model directory")
    p_retrain.set_defaults(func=cmd_retrain)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate model on test dataset")
    p_eval.add_argument("--model", help="Path to model directory")
    p_eval.add_argument("--test", help="Path to test.spacy")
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
    p_active.add_argument("--random-state", type=int, default=42, help="RNG seed for BADGE K-Means")
    p_active.add_argument("--uncertainty-weight", type=float, default=0.6, help="Weight for uncertainty (hybrid strategy)")
    p_active.add_argument("--diversity-weight", type=float, default=0.4, help="Weight for embedding diversity (hybrid strategy)")
    p_active.add_argument("--output", default="data_processed/active_learning_queue.json", help="Export file")
    p_active.set_defaults(func=cmd_sample_active)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
