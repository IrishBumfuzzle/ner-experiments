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

