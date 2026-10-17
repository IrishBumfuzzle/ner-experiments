"""experiments/scale_prep.py end to end on mock files: split -> inputs -> (fake labels) -> finalize / annotator check."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ecommerce_ner import scale_data as sd

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
spec = importlib.util.spec_from_file_location("scale_prep", EXPERIMENTS / "scale_prep.py")
sp = importlib.util.module_from_spec(spec)
sys.modules["scale_prep"] = sp
spec.loader.exec_module(sp)


def _raw_line(i):
    cats = ["Cell Phones & Accessories", ["Cases", "Chargers", "Cables"][i % 3], "x"] if i % 7 else ["Cell Phones & Accessories"]
    return json.dumps({"parent_asin": f"A{i:04d}", "title": f"Brand{i} Phone Case number {i} Black", "store": f"Brand{i}",
                       "main_category": "Cell Phones & Accessories", "categories": cats, "rating_number": i})


@pytest.fixture()
def work(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text("\n".join(_raw_line(i) for i in range(400)) + "\n")
    csv = tmp_path / "products.csv"
    csv.write_text("parent_asin,title\n" + "\n".join(f"A{i:04d},t" for i in range(0, 400, 10)) + "\n")
    d = tmp_path / "scale"
    sp.main(["--dir", str(d), "fetch", "--source", str(raw)])
    sp.main(["--dir", str(d), "split", "--csv", str(csv), "--test-per-stratum", "10", "--dev-size", "20",
             "--pool-new", "150", "--min-stratum", "30"])
    return d


def test_fetch_split_inputs(work):
    stats = json.loads((work / "fetch_stats.json").read_text())
    assert stats["kept"] == 400
    man = json.loads((work / "splits" / "manifest.json").read_text())
    assert man["n_test"] == 40 and man["n_dev"] == 20 and man["n_pool_new"] == 150 and man["n_existing_asins"] == 40
    assert man["strata_level"] == 3
    assert man["test_by_stratum"] == {"Cases > x": 10, "Chargers > x": 10, "Cables > x": 10, "uncategorised": 10}
    assert man["test_by_subcat_l2"] == {"Cases": 10, "Chargers": 10, "Cables": 10, "uncategorised": 10}
    sp.main(["--dir", str(work), "inputs"])
    rows = [json.loads(l) for l in open(work / "label_inputs.jsonl")]
    assert len(rows) == man["n_test"] + man["n_dev"] + man["n_pool"]
    assert [r["split"] for r in rows[: man["n_test"]]] == ["test"] * man["n_test"]
    assert {"id", "text", "brand_hint", "category", "split", "stratum", "subcat_l2", "subcat_l3"} <= set(rows[0])


def _label_all(work, skip=()):
    rows = [json.loads(l) for l in open(work / "label_inputs.jsonl")]
    with open(work / "labels.jsonl", "w") as f:
        for r in rows:
            if r["id"] in skip:
                f.write(json.dumps({"id": r["id"], "text": r["text"], "entities": None, "error": "BadResponse: x"}) + "\n")
                continue
            word = r["text"].split()[0]
            f.write(json.dumps({"id": r["id"], "text": r["text"], "entities": [{"text": word, "label": "BRAND"}],
                                "model": "qwen3.5-9b", "prompt_version": "v1-test", "finish_reason": "stop",
                                "error": None}) + "\n")
    return rows


def test_finalize_gate(work):
    sp.main(["--dir", str(work), "inputs"])
    rows = _label_all(work)
    sp.main(["--dir", str(work), "finalize"])
    report = json.loads((work / "labelled" / "report.json").read_text())
    assert report["gate_ok"] and report["n_labelled"] == len(rows)
    lab = [json.loads(l) for l in open(work / "labelled" / "labelled_test.jsonl")]
    assert lab[0]["annotator"] == "qwen3.5-9b" and lab[0]["prompt_version"] == "v1-test" and lab[0]["entities"][0][2] == "BRAND"
    _label_all(work, skip={rows[3]["id"]})                 # one failed title: the gate must trip (exit 1)
    with pytest.raises(SystemExit) as e:
        sp.main(["--dir", str(work), "finalize"])
    assert e.value.code == 1


def test_finalize_drop_failed(work):
    sp.main(["--dir", str(work), "inputs"])
    rows = _label_all(work, skip={"__none__"})
    failed = {rows[3]["id"], rows[7]["id"]}
    _label_all(work, skip=failed)
    with open(work / "labels.jsonl") as f:                   # a title with no row at all must still trip the gate
        kept = [l for l in f if json.loads(l)["id"] != rows[5]["id"]]
    (work / "labels.jsonl").write_text("".join(kept))
    with pytest.raises(SystemExit) as e:
        sp.main(["--dir", str(work), "finalize", "--drop-failed"])
    assert e.value.code == 1
    _label_all(work, skip=failed)
    sp.main(["--dir", str(work), "finalize", "--drop-failed"])  # only failure rows: dropped, gate passes
    report = json.loads((work / "labelled" / "report.json").read_text())
    assert report["gate_ok"] and report["n_labelled"] == len(rows) - 2
    assert sorted(report["dropped_failed_ids"]) == sorted(failed) and sum(report["dropped_by_split"].values()) == 2
    labelled = {json.loads(l)["parent_asin"] for p in (work / "labelled").glob("labelled_*.jsonl") for l in open(p)}
    assert not labelled & failed


def test_check_annotator(work, tmp_path):
    gold = [{"parent_asin": f"G{i}", "text": f"Anker Case {i}", "brand_hint": "Anker", "category": "Cell",
             "entities": [[0, 5, "BRAND"], [6, 10, "PRODUCT_TYPE"]]} for i in range(5)]
    gpath = tmp_path / "gold_test.json"
    gpath.write_text(json.dumps(gold))
    sp.main(["--dir", str(work), "check-inputs", "--gold", str(gpath)])
    inputs = [json.loads(l) for l in open(work / "annotator_check" / "inputs.jsonl")]
    assert len(inputs) == 5 and inputs[0]["id"] == "G0"
    labels = tmp_path / "check_labels.jsonl"
    with open(labels, "w") as f:
        for r in inputs:
            f.write(json.dumps({"id": r["id"], "text": r["text"], "error": None, "finish_reason": "stop",
                                "entities": [{"text": "Anker", "label": "BRAND"}], "model": "qwen3.5-9b",
                                "prompt_version": "v1-test"}) + "\n")
    sp.main(["--dir", str(work), "check-annotator", "--labels", str(labels), "--gold", str(gpath)])
    res = json.loads((work / "annotator_check" / "result.json").read_text())
    assert res["n_titles"] == 5 and res["span"]["p"] == 1.0 and res["span"]["r"] == 0.5
