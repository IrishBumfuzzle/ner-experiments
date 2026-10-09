"""configs/transformer_ner.cfg (transformer-backbone NER, plan Phase 4).

Needs spacy-transformers, which only the separate ``.venv-trf`` has (see
experiments/train_transformer.py); skipped cleanly in the shared ``.venv``.
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("spacy_transformers")

import spacy  # noqa: E402
from spacy import util  # noqa: E402
from spacy.training import Example  # noqa: E402

from ecommerce_ner.config import EntityTaxonomy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "transformer_ner.cfg"
LABELS = set(EntityTaxonomy().all_labels)


def _runner():
    spec = importlib.util.spec_from_file_location("train_transformer", ROOT / "experiments" / "train_transformer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _config(tmp_path: Path):
    labels = _runner().write_label_file(tmp_path / "ner_labels.json", CONFIG)
    return util.load_config(CONFIG, interpolate=True, overrides={
        "paths.train": str(tmp_path / "x.spacy"), "paths.dev": str(tmp_path / "y.spacy"),
        "paths.ner_labels": str(labels)})


def test_config_parses_and_declares_five_labels(tmp_path):
    cfg = _config(tmp_path)
    assert cfg["nlp"]["pipeline"] == ["ner"]
    tok2vec = cfg["components"]["ner"]["model"]["tok2vec"]
    assert tok2vec["@architectures"].startswith("spacy-transformers.Tok2VecTransformer")
    assert tok2vec["mixed_precision"] is True
    assert list(cfg["taxonomy"]["labels"]) == EntityTaxonomy().all_labels
    reader = cfg["initialize"]["components"]["ner"]["labels"]
    assert reader["@readers"] == "spacy.read_labels.v1" and reader["require"] is True
    table = util.registry.resolve({"x": reader})["x"]
    assert {lab for moves in table.values() for lab in moves if lab} == LABELS


def test_config_builds_ner_only_pipeline(tmp_path):
    # Builds the component graph only; the HF weights load on initialize.
    nlp = util.load_model_from_config(_config(tmp_path), auto_fill=True, validate=True)
    assert nlp.pipe_names == ["ner"]


def test_move_table_initializes_all_labels_and_outside_move():
    """The table alone fixes the NER output layer: 4 BILU moves x 5 labels + U- + O."""
    table = _runner().ner_move_table(EntityTaxonomy().all_labels)
    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")
    doc = nlp.make_doc("Apple iPhone case black silicone")
    ner.initialize(lambda: [Example(doc, doc.copy())], nlp=nlp, labels=table)
    assert set(ner.labels) == LABELS
    names = {ner.moves.get_class_name(i) for i in range(ner.moves.n_moves)}
    assert "O" in names and len(names) == 4 * len(LABELS) + 2
