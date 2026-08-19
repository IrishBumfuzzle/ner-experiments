"""End-to-End Demonstration Script for E-Commerce spaCy NER Pipeline.

Demonstrates:
1. Loading products.csv and parsing 768d dense embeddings.
2. Bootstrapping silver annotations from metadata and patterns.
3. Training the baseline spaCy NER model.
4. Evaluating precision, recall, and F1 per entity type.
5. Querying 768d embeddings for semantic similarity and active learning candidates.
6. Simulating human-in-the-loop annotations and incrementally retraining the model.
"""

import json
from pathlib import Path
from rich import print as rprint
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader
from ecommerce_ner.embeddings import EmbeddingStore
from ecommerce_ner.inference import EcommercePredictor
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.trainer import EcommerceNERTrainer

console = Console()


def run_demo():
    console.print(Panel.fit(
        "[bold green]E-Commerce spaCy NER Pipeline[/bold green]\n"
        "[cyan]Amazon Products NER with 768d Embeddings & Incremental Retraining[/cyan]",
        border_style="green",
    ))

    # Step 1: Load Sample from products.csv
    console.rule("[bold cyan]Step 1: Inspecting products.csv & 768d Embeddings")
    loader = AmazonProductsLoader("products.csv")
    sample_records = loader.load_batch(n_samples=500, load_embeddings=True)
    rprint(f"[green]✔ Loaded {len(sample_records)} product records.[/green]")
    sample = sample_records[0]
    rprint(f"[yellow]Sample Title:[/] {sample.title}")
    rprint(f"[yellow]Sample Brand:[/] {sample.brand}")
    rprint(f"[yellow]Embedding Shape:[/] {sample.embedding.shape if sample.embedding is not None else 'None'}")

    # Step 2: Bootstrap Silver Annotations
    console.rule("[bold cyan]Step 2: Bootstrapping Silver Training Data")
    config = PipelineConfig(
        output_dir=Path("data_processed"),
        models_dir=Path("models"),
        latest_model_dir=Path("models/ner_latest"),
        n_epochs=6,
        retrain_epochs=4,
    )
    bootstrapper = SilverAnnotationBootstrapper(config=config)
    split_info = bootstrapper.generate_silver_dataset(loader=loader, limit=1200)

    table = Table(title="Generated Dataset Splits")
    table.add_column("Split", style="cyan")
    table.add_column("Count", style="green")
    table.add_column("Location", style="magenta")
    table.add_row("Train", str(split_info["n_train"]), str(split_info["train_path"]))
    table.add_row("Dev/Val", str(split_info["n_val"]), str(split_info["val_path"]))
    table.add_row("Test", str(split_info["n_test"]), str(split_info["test_path"]))
    console.print(table)

    # Step 3: Train Baseline NER Model
    console.rule("[bold cyan]Step 3: Training Baseline spaCy NER Model")
    trainer = EcommerceNERTrainer(config=config)
    model, train_res = trainer.train(
        train_data=split_info["train_path"],
        val_data=split_info["val_path"],
        n_epochs=5,
    )
    rprint(f"[green]✔ Baseline model trained! Best Val F1: {train_res['best_f1']:.4f}[/green]")

    # Step 4: Evaluate on Test Set
    console.rule("[bold cyan]Step 4: Model Evaluation on Unseen Test Split")
    test_metrics = trainer.evaluate(model, split_info["test_path"])

    eval_table = Table(title="Test Set Performance")
    eval_table.add_column("Entity / Overall", style="cyan")
    eval_table.add_column("Precision", style="yellow")
    eval_table.add_column("Recall", style="magenta")
    eval_table.add_column("F1-Score", style="green")
    eval_table.add_row(
        "[bold]OVERALL[/]",
        f"{test_metrics['ents_p']:.4f}",
        f"{test_metrics['ents_r']:.4f}",
        f"[bold]{test_metrics['ents_f']:.4f}[/]",
    )
    for label, s in test_metrics.get("ents_per_type", {}).items():
        eval_table.add_row(label, f"{s['p']:.4f}", f"{s['r']:.4f}", f"{s['f']:.4f}")
    console.print(eval_table)

    # Step 5: Test Inference
    console.rule("[bold cyan]Step 5: Real-World Inference Example")
    predictor = EcommercePredictor(model_path=config.latest_model_dir, config=config)
    test_text = "MMOBIEL Earspeaker Light Sensor Flex Cable Incl Mic Compatible with iPhone Xs Max 6.5 inch incl. Screwdrivers"
    pred_res = predictor.model.predict_entities(test_text)

    rprint(f"[bold white]Query:[/] {test_text}")
    pred_table = Table(title="Extracted Entities")
    pred_table.add_column("Entity Text", style="bold green")
    pred_table.add_column("Label", style="cyan")
    pred_table.add_column("Span", style="magenta")
    for ent in pred_res["entities"]:
        pred_table.add_row(ent["text"], ent["label"], f"{ent['start_char']} - {ent['end_char']}")
    console.print(pred_table)

    # Step 6: Active Learning Sampling with 768d Embeddings
    console.rule("[bold cyan]Step 6: Active Learning Candidate Sampling (Uncertainty + 768d Diversity)")
    emb_store = EmbeddingStore(sample_records)
    candidates = emb_store.sample_active_learning_pool(
        model=model,
        n_samples=5,
        uncertainty_weight=0.6,
        diversity_weight=0.4,
    )

    al_table = Table(title="Top 5 Active Learning Candidates for Human Review")
    al_table.add_column("ASIN", style="cyan")
    al_table.add_column("Title", style="white")
    al_table.add_column("Uncertainty", style="yellow")
    al_table.add_column("Diversity", style="magenta")
    al_table.add_column("Priority", style="bold green")
    for c in candidates:
        al_table.add_row(
            c.parent_asin,
            c.text[:55] + "..." if len(c.text) > 55 else c.text,
            f"{c.uncertainty_score:.2f}",
            f"{c.diversity_score:.2f}",
            f"{c.combined_priority:.2f}",
        )
    console.print(al_table)

    # Step 7: Simulate Human Annotator Feedback & Incremental Retraining
    console.rule("[bold cyan]Step 7: Incremental Retraining with Human-in-the-Loop Feedback")
    human_corrections = [
        {
            "text": "Anker 737 Power Bank 24000mAh 140W Portable Fast Charger for Laptop",
            "entities": [
                [0, 5, "BRAND"],
                [10, 20, "PRODUCT_TYPE"],
                [35, 56, "PRODUCT_TYPE"],
            ],
        },
        {
            "text": "ESR Classic Hybrid Magnetic Case for iPhone 14 Pro Max Clear Transparent",
            "entities": [
                [0, 3, "BRAND"],
                [4, 32, "PRODUCT_TYPE"],
                [37, 54, "COMPATIBLE_DEVICE"],
                [55, 72, "COLOR_ATTR"],
            ],
        },
        {
            "text": "JETech Screen Protector for iPad Pro 12.9 inch Tempered Glass Film",
            "entities": [
                [0, 6, "BRAND"],
                [7, 23, "PRODUCT_TYPE"],
                [28, 46, "COMPATIBLE_DEVICE"],
                [47, 61, "MATERIAL"],
            ],
        },
    ]

    feedback_file = Path("data_processed/sample_human_feedback.json")
    with open(feedback_file, "w", encoding="utf-8") as f:
        json.dump(human_corrections, f, indent=2)

    rprint(f"[blue]Simulating human annotator corrections ({len(human_corrections)} examples) saved to {feedback_file}[/blue]")

    retrained_model, retrain_res = trainer.retrain(
        new_annotations=feedback_file,
        base_model_path=config.latest_model_dir,
        val_data=split_info["val_path"],
        replay_ratio=0.25,
        n_epochs=4,
        output_dir=config.latest_model_dir,
    )

    rprint(f"[bold green]✔ Retraining complete! Checkpoint version: {retrain_res['version']}[/bold green]")
    rprint(f"[bold green]✔ Total samples trained (New + Replay Buffer): {retrain_res['total_training_samples']}[/bold green]")
    rprint(f"[bold green]✔ Best Retrained Val F1: {retrain_res['best_f1']:.4f}[/bold green]")

    console.print(Panel.fit(
        "[bold green]All Pipeline Steps Executed Successfully![/bold green]\n"
        "[white]The model is fully retrainable and ready for future active learning + web UI annotation integration.[/white]",
        border_style="green",
    ))


if __name__ == "__main__":
    run_demo()
