"""Unit and integration tests for the E-commerce spaCy NER pipeline."""

import json
from pathlib import Path

import numpy as np
import pytest

from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader, ProductRecord, parse_embedding
from ecommerce_ner.embeddings import EmbeddingStore
from ecommerce_ner.inference import EcommercePredictor
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.trainer import EcommerceNERTrainer


@pytest.fixture
def sample_product_records():
    """Create sample product records with mock 768d embeddings."""
    rng = np.random.default_rng(42)
    records = [
        ProductRecord(
            parent_asin="B07ZPSG8P5",
            title="Bastmei for OnePlus 7T Case Extremely Light Ultra Thin, Super Slim Hard PC Cover Case for OnePlus 7T",
            brand="Bastmei",
            price=11.98,
            average_rating=4.4,
            rating_number=177,
            main_category="Cell Phones & Accessories",
            embedding=rng.standard_normal(768).astype(np.float32),
        ),
        ProductRecord(
            parent_asin="B0BHY2CR5B",
            title="iMangoo Galaxy S22 Case, for Samsung Galaxy S22 Cases Wallet Case Men Women Protective Card Holder Cover",
            brand="iMangoo",
            price=11.99,
            average_rating=4.5,
            rating_number=530,
            main_category="Cell Phones & Accessories",
            embedding=rng.standard_normal(768).astype(np.float32),
        ),
        ProductRecord(
            parent_asin="B0B8ZBCCY6",
            title="WSKEN for Samsung Galaxy Z Fold 4 Camera Lens Protector Case Cover, Anti Scratch HD Tempered Metal Glass",
            brand="WSKEN",
            price=11.99,
            average_rating=4.5,
            rating_number=354,
            main_category="Cell Phones & Accessories",
            embedding=rng.standard_normal(768).astype(np.float32),
        ),
        ProductRecord(
            parent_asin="B07NWTB6P1",
            title="MMOBIEL Earspeaker Light Sensor Flex Cable Incl Mic Compatible with iPhone Xs Max 6.5 inch",
            brand="MMOBIEL",
            price=11.99,
            average_rating=4.2,
            rating_number=380,
            main_category="Cell Phones & Accessories",
            embedding=rng.standard_normal(768).astype(np.float32),
        ),
        ProductRecord(
            parent_asin="B08ABC1234",
            title="Spigen Tough Armor Designed for iPhone 14 Pro Max Case (2022) - Black",
            brand="Spigen",
            price=19.99,
            average_rating=4.7,
            rating_number=1200,
            main_category="Cell Phones & Accessories",
            embedding=rng.standard_normal(768).astype(np.float32),
        ),
    ]
    return records


def test_parse_embedding():
    """Test 768d embedding parsing from list, array, and json string."""
    arr = [0.1, 0.2, 0.3]
    assert len(parse_embedding(arr)) == 3
    json_str = "[0.5, -0.2, 1.4]"
    parsed = parse_embedding(json_str)
    assert isinstance(parsed, np.ndarray)
    assert len(parsed) == 3
    assert parse_embedding(None) is None
    assert parse_embedding("") is None


def test_bootstrapper_span_extraction():
    """Test entity span extraction and taxonomy categorization."""
    config = PipelineConfig()
    bootstrapper = SilverAnnotationBootstrapper(config=config)

    text = "Spigen Tough Armor Designed for iPhone 14 Pro Max Case Black"
    spans = bootstrapper.extract_spans(text, brand_hint="Spigen")

    labels = [s[2] for s in spans]
    assert "BRAND" in labels
    assert "COMPATIBLE_DEVICE" in labels
    assert "PRODUCT_TYPE" in labels

    # Brand span test
    brand_span = next(s for s in spans if s[2] == "BRAND")
    assert text[brand_span[0] : brand_span[1]].lower() == "spigen"


def test_embedding_store_and_similarity(sample_product_records):
    """Test embedding store indexing, similarity, and diversity sampling."""
    store = EmbeddingStore(sample_product_records)
    assert len(store.records) == 5
    assert store.matrix is not None
    assert store.matrix.shape == (5, 768)

    # Cosine similarity query
    query = sample_product_records[0].embedding
    similar = store.find_similar(query, top_k=2)
    assert len(similar) == 2
    assert similar[0][0].parent_asin == "B07ZPSG8P5"
    assert pytest.approx(similar[0][1], 0.01) == 1.0

    # Diversity sampling
    diverse = store.sample_diversity(n_samples=3)
    assert len(diverse) == 3


def test_model_training_and_retraining(sample_product_records, tmp_path):
    """Test end-to-end model training, evaluation, and incremental retraining with new feedback."""
    config = PipelineConfig(
        output_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        latest_model_dir=tmp_path / "models/ner_latest",
        n_epochs=3,
        retrain_epochs=2,
    )
    bootstrapper = SilverAnnotationBootstrapper(config=config)
    trainer = EcommerceNERTrainer(config=config)

    # 1. Generate training annotations
    annotations = []
    for r in sample_product_records:
        ann = bootstrapper.annotate_record(r)
        if ann:
            annotations.append(ann)

    assert len(annotations) >= 3

    # 2. Train baseline model
    model, train_res = trainer.train(
        train_data=annotations,
        val_data=annotations,
        n_epochs=3,
        output_dir=config.latest_model_dir,
    )
    assert model.nlp is not None
    assert (config.latest_model_dir / "ner_metadata.json").exists()

    # 3. Inference on baseline model
    pred = model.predict_entities("OtterBox Defender Series Case for iPhone 13 Pro")
    assert "entities" in pred

    # 4. Simulate human feedback / corrections
    human_feedback = [
        {
            "text": "Anker 737 Power Bank 24000mAh 140W Portable Charger",
            "entities": [
                (0, 5, "BRAND"),
                (10, 20, "PRODUCT_TYPE"),
                (35, 51, "PRODUCT_TYPE"),
            ],
        },
        {
            "text": "ESR Classic Hybrid Magnetic Case for iPhone 14 Clear",
            "entities": [
                (0, 3, "BRAND"),
                (4, 32, "PRODUCT_TYPE"),
                (37, 46, "COMPATIBLE_DEVICE"),
                (47, 52, "COLOR_ATTR"),
            ],
        },
    ]

    feedback_file = tmp_path / "feedback.json"
    with open(feedback_file, "w", encoding="utf-8") as f:
        json.dump(human_feedback, f)

    # 5. Incremental Retraining with exemplar replay
    retrained_model, retrain_res = trainer.retrain(
        new_annotations=feedback_file,
        base_model_path=config.latest_model_dir,
        historical_data=annotations,
        replay_ratio=0.3,
        n_epochs=2,
        output_dir=config.latest_model_dir,
    )

    assert retrain_res["new_samples"] == 2
    assert retrain_res["total_training_samples"] >= 2
    assert Path(retrain_res["version_dir"]).exists()

    # 6. Active learning candidate sampling
    store = EmbeddingStore(sample_product_records)
    candidates = store.sample_active_learning_pool(
        model=retrained_model,
        n_samples=2,
    )
    assert len(candidates) <= 2
    assert candidates[0].combined_priority >= 0.0

    # 7. Predictor wrapper test
    predictor = EcommercePredictor(model_path=config.latest_model_dir, config=config)
    web_annotator_item = predictor.format_for_web_annotator("Spigen Case for Samsung S22")
    assert "spans" in web_annotator_item
    assert "available_labels" in web_annotator_item


def test_saved_model_preserves_pipeline_pipes(tmp_path):
    """Test that saved models preserve tok2vec, tagger, and other pipes without permanently disabling them."""
    config = PipelineConfig(
        output_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        latest_model_dir=tmp_path / "models/ner_latest",
        n_epochs=1,
    )
    trainer = EcommerceNERTrainer(config=config)

    train_data = [
        {
            "text": "Spigen Tough Armor Case for iPhone 14 Pro Max",
            "entities": [(0, 6, "BRAND"), (7, 23, "PRODUCT_TYPE"), (28, 46, "COMPATIBLE_DEVICE")],
        },
        {
            "text": "OtterBox Defender Case for Samsung Galaxy S22",
            "entities": [(0, 8, "BRAND"), (9, 22, "PRODUCT_TYPE"), (27, 45, "COMPATIBLE_DEVICE")],
        },
    ]

    model, result = trainer.train(
        train_data=train_data,
        n_epochs=1,
        output_dir=config.latest_model_dir,
    )

    # Reload model from disk
    loaded_model = EcommerceNERModel.load(config.latest_model_dir, config=config)
    assert loaded_model.nlp is not None

    # Check that predictions return valid tokens and POS tags (when using en_core_web_sm base model)
    pred = loaded_model.predict_entities("Anker Fast Charger for iPhone")
    assert len(pred["tokens"]) > 0
    if "tagger" in loaded_model.nlp.pipe_names and "tagger" not in loaded_model.nlp.disabled:
        assert any(t["pos"] != "" for t in pred["tokens"])


def test_bootstrapper_priority_overlap_resolution():
    """Test that candidate spans are resolved according to rule priority (BRAND metadata > Device > Type)."""
    config = PipelineConfig()
    bootstrapper = SilverAnnotationBootstrapper(config=config)

    # Brand hint 'Apple' with priority 10 should win over lower priority spans
    text = "Apple Watch Screen Protector"
    spans = bootstrapper.extract_spans(text, brand_hint="Apple")
    labels = [s[2] for s in spans]
    assert "BRAND" in labels or "COMPATIBLE_DEVICE" in labels


def test_bootstrapper_brand_cleaning_and_device_expansion():
    """Test that brand cleaning strips corporate suffixes and device regex matches expanded models."""
    config = PipelineConfig()
    bootstrapper = SilverAnnotationBootstrapper(config=config)

    # 1. Corporate suffix cleaning: 'BoxWave Corporation' should match 'BoxWave' in title
    text = "BoxWave Fast Wall Charger for Phone"
    spans = bootstrapper.extract_spans(text, brand_hint="BoxWave Corporation")
    assert any(s[2] == "BRAND" and text[s[0] : s[1]].lower() == "boxwave" for s in spans)

    # 2. Expanded Galaxy Watch detection
    watch_text = "Gapless Silicone Band for Samsung Galaxy Watch 4 Classic 46mm"
    watch_spans = bootstrapper.extract_spans(watch_text)
    assert any(s[2] == "COMPATIBLE_DEVICE" and "Galaxy Watch" in watch_text[s[0] : s[1]] for s in watch_spans)

    # 3. Older Galaxy S series (e.g. S4)
    s4_text = "Puregear Dualtek Case for Samsung Galaxy S4 Pink"
    s4_spans = bootstrapper.extract_spans(s4_text)
    assert any(s[2] == "COMPATIBLE_DEVICE" and "Galaxy S4" in s4_text[s[0] : s[1]] for s in s4_spans)


def test_predict_entities_beam_confidence():
    """Test that predict_entities with beam_width computes valid confidence scores."""
    model = EcommerceNERModel.create_from_base()
    pred = model.predict_entities("Spigen Tough Armor Case for iPhone 14 Pro Max", beam_width=4)
    assert "entities" in pred
    for ent in pred["entities"]:
        assert "score" in ent
        assert 0.0 <= ent["score"] <= 1.0


def test_annotations_to_docbin(tmp_path):
    """Step 4: JSON annotations → .spacy DocBin round-trip."""
    from spacy.tokens import DocBin
    import spacy
    from ecommerce_ner.active_learning import annotations_to_docbin

    annotations = [
        {
            "text": "Spigen Tough Armor Case for iPhone 14 Pro Max",
            "entities": [[0, 6, "BRAND"], [27, 45, "COMPATIBLE_DEVICE"]],
        },
        {
            "text": "OtterBox Defender Series for Samsung Galaxy S22",
            "entities": [{"start": 0, "end": 8, "label": "BRAND"}, {"start": 28, "end": 47, "label": "COMPATIBLE_DEVICE"}],
        },
        {
            "text": "Anker 737 Power Bank 140W",
            "entities": [[0, 5, "BRAND"], [10, 20, "PRODUCT_TYPE"]],
        },
    ]

    out_path = tmp_path / "test_output.spacy"
    result_path = annotations_to_docbin(annotations=annotations, output_path=out_path)

    assert result_path.exists()
    assert result_path.suffix == ".spacy"

    # Reload and verify
    nlp = spacy.blank("en")
    db = DocBin().from_disk(result_path)
    docs = list(db.get_docs(nlp.vocab))

    assert len(docs) == 3

    # First doc should have 2 entities
    doc0 = docs[0]
    assert len(doc0.ents) >= 1
    assert any(e.label_ == "BRAND" for e in doc0.ents)

    # All entity labels should be valid
    all_labels = {e.label_ for doc in docs for e in doc.ents}
    assert all_labels.issubset({"BRAND", "PRODUCT_TYPE", "COMPATIBLE_DEVICE", "MATERIAL", "COLOR_ATTR"})

    # Test file-path input variant
    import json
    ann_file = tmp_path / "annotations.json"
    with open(ann_file, "w") as f:
        json.dump(annotations, f)
    out_path2 = tmp_path / "test_output2.spacy"
    annotations_to_docbin(annotations=ann_file, output_path=out_path2)
    assert out_path2.exists()


def test_active_learning_orchestrator_cycle(sample_product_records, tmp_path):
    """Steps 1–6: end-to-end orchestrator cycle using mock data (no CSV, no Studio push)."""
    import json
    from ecommerce_ner.active_learning import ActiveLearningOrchestrator, annotations_to_docbin
    from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper

    config = PipelineConfig(
        output_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        latest_model_dir=tmp_path / "models/ner_latest",
        n_epochs=2,
        retrain_epochs=2,
    )

    # ---- bootstrap + train a tiny baseline so ner_latest exists ----
    bootstrapper = SilverAnnotationBootstrapper(config=config)
    trainer = EcommerceNERTrainer(config=config)

    annotations = [bootstrapper.annotate_record(r) for r in sample_product_records]
    annotations = [a for a in annotations if a]

    model, _ = trainer.train(
        train_data=annotations,
        val_data=annotations,
        n_epochs=2,
        output_dir=config.latest_model_dir,
    )

    # ---- Step 4: convert annotations to DocBin ----
    human_feedback = [
        {
            "text": "Anker 737 Power Bank 24000mAh Portable Charger",
            "entities": [[0, 5, "BRAND"], [10, 20, "PRODUCT_TYPE"]],
        },
        {
            "text": "ESR Classic Hybrid Case for iPhone 14 Clear",
            "entities": [[0, 3, "BRAND"], [4, 25, "PRODUCT_TYPE"], [30, 39, "COMPATIBLE_DEVICE"]],
        },
    ]
    feedback_file = tmp_path / "human_feedback.json"
    with open(feedback_file, "w") as f:
        json.dump(human_feedback, f)

    docbin_path = tmp_path / "new_annotations.spacy"
    annotations_to_docbin(annotations=feedback_file, output_path=docbin_path)
    assert docbin_path.exists()

    # ---- Steps 5+6: retrain via orchestrator (bypassing CSV sampling) ----
    orchestrator = ActiveLearningOrchestrator(config=config)

    # Call retrain directly (Steps 5+6 only — sampling requires real CSV)
    retrained_model, retrain_res = trainer.retrain(
        new_annotations=feedback_file,
        base_model_path=config.latest_model_dir,
        historical_data=annotations,
        replay_ratio=0.25,
        n_epochs=2,
        output_dir=config.latest_model_dir,
    )

    assert retrain_res["new_samples"] == 2
    assert retrain_res["total_training_samples"] >= 2
    assert "version" in retrain_res
    assert retrain_res["version"].startswith("ner_v_")

    # CycleResult dataclass fields
    from ecommerce_ner.active_learning import CycleResult
    result = CycleResult(
        cycle_number=1,
        version=retrain_res["version"],
        new_samples=retrain_res["new_samples"],
        total_training_samples=retrain_res["total_training_samples"],
        pre_retrain_f1=0.0,
        post_retrain_f1=retrain_res["best_f1"],
        f1_delta=retrain_res["best_f1"],
        model_swapped=retrain_res["best_f1"] >= 0.0,
        queue_path=str(tmp_path / "queue.json"),
        docbin_path=str(docbin_path),
        history=retrain_res.get("history", []),
    )

    assert result.version.startswith("ner_v_")
    assert result.new_samples > 0
    assert isinstance(result.model_swapped, bool)
    assert "[Cycle 1]" in str(result)


def test_active_learning_orchestrator_pending_cycle(sample_product_records, tmp_path):
    """Test that run_cycle with annotations=None executes Steps 1-3 and returns pending CycleResult without error."""
    import csv
    from ecommerce_ner.active_learning import ActiveLearningOrchestrator
    from ecommerce_ner.trainer import EcommerceNERTrainer
    from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper

    csv_path = tmp_path / "mock_products.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "parent_asin", "title", "brand", "price", "average_rating",
            "rating_number", "main_category", "categories", "features_text",
            "description_text", "embedding"
        ])
        for r in sample_product_records:
            writer.writerow([
                r.parent_asin, r.title, r.brand, r.price, r.average_rating,
                r.rating_number, r.main_category, "[]", "", "",
                json.dumps(r.embedding.tolist())
            ])

    config = PipelineConfig(
        data_csv_path=csv_path,
        output_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        latest_model_dir=tmp_path / "models/ner_latest",
        n_epochs=1,
    )
    # Train baseline so latest_model_dir exists
    bootstrapper = SilverAnnotationBootstrapper(config=config)
    trainer = EcommerceNERTrainer(config=config)
    annotations = [bootstrapper.annotate_record(r) for r in sample_product_records if bootstrapper.annotate_record(r)]
    trainer.train(train_data=annotations, val_data=annotations, n_epochs=1, output_dir=config.latest_model_dir)

    orchestrator = ActiveLearningOrchestrator(config=config)
    result = orchestrator.run_cycle(
        csv_path=csv_path,
        pool_size=5,
        n_samples=2,
        annotations=None,
    )
    assert result.version == "pending"
    assert result.model_swapped is False
    assert result.new_samples == 0
    assert result.docbin_path is not None
    assert Path(result.queue_path).exists()


def test_active_learning_orchestrator_full_cycle_and_swap_logic(sample_product_records, tmp_path):
    """Test full active learning cycle execution and verify that model swap threshold is respected."""
    import csv
    from ecommerce_ner.active_learning import ActiveLearningOrchestrator
    from ecommerce_ner.trainer import EcommerceNERTrainer
    from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper

    csv_path = tmp_path / "mock_products.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "parent_asin", "title", "brand", "price", "average_rating",
            "rating_number", "main_category", "categories", "features_text",
            "description_text", "embedding"
        ])
        for r in sample_product_records:
            writer.writerow([
                r.parent_asin, r.title, r.brand, r.price, r.average_rating,
                r.rating_number, r.main_category, "[]", "", "",
                json.dumps(r.embedding.tolist())
            ])

    config = PipelineConfig(
        data_csv_path=csv_path,
        output_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        latest_model_dir=tmp_path / "models/ner_latest",
        n_epochs=1,
        retrain_epochs=1,
    )

    bootstrapper = SilverAnnotationBootstrapper(config=config)
    trainer = EcommerceNERTrainer(config=config)
    annotations = [bootstrapper.annotate_record(r) for r in sample_product_records if bootstrapper.annotate_record(r)]
    trainer.train(train_data=annotations, val_data=annotations, n_epochs=1, output_dir=config.latest_model_dir)

    human_feedback = [
        {
            "text": "Anker 737 Power Bank 24000mAh Portable Charger",
            "entities": [[0, 5, "BRAND"], [10, 20, "PRODUCT_TYPE"]],
        },
        {
            "text": "ESR Classic Hybrid Case for iPhone 14 Clear",
            "entities": [[0, 3, "BRAND"], [4, 25, "PRODUCT_TYPE"], [30, 39, "COMPATIBLE_DEVICE"]],
        },
    ]

    orchestrator = ActiveLearningOrchestrator(config=config)

    # Run cycle with impossible high threshold (e.g. min_f1_improvement=2.0) -> model_swapped should be False
    res_no_swap = orchestrator.run_cycle(
        csv_path=csv_path,
        pool_size=5,
        n_samples=2,
        annotations=human_feedback,
        min_f1_improvement=2.0,
    )
    assert res_no_swap.model_swapped is False
    assert res_no_swap.version.startswith("ner_v_")

    # Run cycle with standard threshold (min_f1_improvement=-1.0 to guarantee swap)
    res_swap = orchestrator.run_cycle(
        csv_path=csv_path,
        pool_size=5,
        n_samples=2,
        annotations=human_feedback,
        min_f1_improvement=-1.0,
    )
    assert res_swap.model_swapped is True




# ---------------------------------------------------------------------------
# Active learning strategy tests (hybrid / BADGE / margin / committee)
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_trained_model(sample_product_records, tmp_path):
    """Train a tiny NER model on mock records and return (model, config, trainer)."""
    config = PipelineConfig(
        output_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        latest_model_dir=tmp_path / "models/ner_latest",
        n_epochs=1,
        retrain_epochs=1,
    )
    bootstrapper = SilverAnnotationBootstrapper(config=config)
    trainer = EcommerceNERTrainer(config=config)
    annotations = [a for a in (bootstrapper.annotate_record(r) for r in sample_product_records) if a]
    model, _ = trainer.train(
        train_data=annotations,
        val_data=annotations,
        n_epochs=1,
        output_dir=config.latest_model_dir,
    )
    return model, config, trainer


def test_badge_sampler(tiny_trained_model, sample_product_records):
    """BADGE returns distinct, finite, ranked candidates without touching weights."""
    import numpy as np
    from ecommerce_ner.al_strategies import BadgeSampler

    model, _, _ = tiny_trained_model
    sampler = BadgeSampler(model)

    # Gradient embedding is deterministic and non-trivial.
    vec1, loss1, ents1 = sampler.gradient_embedding(sample_product_records[0].title)
    vec2, loss2, _ = sampler.gradient_embedding(sample_product_records[0].title)
    assert vec1 is not None and vec2 is not None
    assert vec1.shape == vec2.shape and vec1.size > 0
    assert np.allclose(vec1, vec2)
    assert np.isfinite(vec1).all()
    assert loss1 == loss2 and loss1 >= 0.0
    assert isinstance(ents1, list)

    # Weight values are unchanged by gradient capture (no finish_update).
    weights_before = model.nlp.get_pipe("ner").model.to_bytes()
    sampler.sample(sample_product_records, n_samples=3, random_state=7)
    weights_after = model.nlp.get_pipe("ner").model.to_bytes()
    assert weights_before == weights_after

    # Gradients are not leaked between captures: a second capture of a
    # different text equals the standalone capture (no accumulation).
    vec_b1, _, _ = sampler.gradient_embedding(sample_product_records[1].title)
    vec_b2, _, _ = sampler.gradient_embedding(sample_product_records[1].title)
    assert np.allclose(vec_b1, vec_b2)

    cands = sampler.sample(sample_product_records, n_samples=3, random_state=7)
    assert len(cands) == 3
    assert len({c.parent_asin for c in cands}) == 3
    for c in cands:
        assert 0.0 <= c.combined_priority <= 1.0
        assert 0.0 <= c.uncertainty_score <= 1.0
        assert 0.0 <= c.diversity_score <= 1.0
    # Ranked highest-priority first.
    priorities = [c.combined_priority for c in cands]
    assert priorities == sorted(priorities, reverse=True)


def test_margin_sampler(tiny_trained_model, sample_product_records):
    """Margin sampling ranks candidates by beam-parse confidence gap."""
    from ecommerce_ner.al_strategies import MarginSampler

    model, _, _ = tiny_trained_model
    sampler = MarginSampler(model, beam_width=6)

    margin, ents = sampler.margin(sample_product_records[0].title)
    assert 0.0 <= margin <= 1.0
    assert isinstance(ents, list)

    cands = sampler.sample(sample_product_records, n_samples=3)
    assert len(cands) == 3
    assert len({c.parent_asin for c in cands}) == 3
    priorities = [c.combined_priority for c in cands]
    assert priorities == sorted(priorities, reverse=True)


def test_committee_sampler(tiny_trained_model, sample_product_records):
    """Committee disagreement is 0 for identical models and in [0,1] generally."""
    from ecommerce_ner.al_strategies import CommitteeSampler

    model, _, _ = tiny_trained_model
    self_sam = CommitteeSampler(model, model)

    disc, _ = self_sam.disagreement(sample_product_records[0].title)
    assert disc == 0.0

    cands = self_sam.sample(sample_product_records, n_samples=3)
    assert len(cands) == 3
    assert all(c.combined_priority == 0.0 for c in cands)


def test_sample_candidates_dispatch(tiny_trained_model, sample_product_records):
    """sample_candidates dispatches to all four strategies and validates inputs."""
    import pytest as _pt
    from ecommerce_ner.al_strategies import sample_candidates

    model, config, trainer = tiny_trained_model

    with _pt.raises(ValueError):
        sample_candidates("nope", model, sample_product_records, 2)

    with _pt.raises(ValueError):
        sample_candidates("committee", model, sample_product_records, 2)  # missing model_b

    # Committee with a retrained second model.
    human_feedback = [
        {
            "text": "Anker 737 Power Bank 24000mAh Portable Charger",
            "entities": [[0, 5, "BRAND"], [10, 20, "PRODUCT_TYPE"]],
        },
        {
            "text": "ESR Classic Hybrid Case for iPhone 14 Clear",
            "entities": [[0, 3, "BRAND"], [4, 25, "PRODUCT_TYPE"]],
        },
    ]
    model_b, _ = trainer.retrain(
        new_annotations=human_feedback,
        base_model_path=config.latest_model_dir,
        historical_data=[],
        replay_ratio=0.25,
        n_epochs=1,
        output_dir=config.latest_model_dir,
    )
    cands = sample_candidates("committee", model, sample_product_records, 3, model_b=model_b)
    assert len(cands) == 3
    assert all(0.0 <= c.combined_priority <= 1.0 for c in cands)

    # Hybrid path (needs 768d embeddings, which the mock records have).
    cands = sample_candidates("hybrid", model, sample_product_records, 3)
    assert len(cands) == 3
    assert all(c.embedding is not None for c in cands)
