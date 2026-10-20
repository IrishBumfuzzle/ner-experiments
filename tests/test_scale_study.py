"""Study core: data, base-model cache, one run (both samplers), resume, cost projection. Mock data only."""

import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ecommerce_ner import scale_study as ss  # noqa: E402

BRANDS = ["Anker", "Spigen", "Ugreen", "Belkin", "Otterbox", "Mophie"]
TYPES = ["Case", "Charger", "Screen Protector", "Cable", "Holder"]
DEVICES = ["iPhone 13", "Galaxy S22", "Pixel 7"]
COLORS = ["Black", "Blue", "Clear", "Red"]
STRATA = ["Cases", "Chargers", "Cables", "uncategorised"]


def _rows(n, prefix, seed):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        b, t, d, c = rnd.choice(BRANDS), rnd.choice(TYPES), rnd.choice(DEVICES), rnd.choice(COLORS)
        text = f"{b} {t} for {d} {c} model {prefix}{i}"
        ents = []
        for s, lab in ((b, "BRAND"), (t, "PRODUCT_TYPE"), (d, "COMPATIBLE_DEVICE"), (c, "COLOR_ATTR")):
            j = text.find(s)
            ents.append([j, j + len(s), lab])
        out.append({"parent_asin": f"{prefix}{i}", "text": text, "entities": sorted(ents), "category": "Cell",
                    "subcategory": rnd.choice(STRATA), "split": prefix})
    return out


@pytest.fixture(scope="module")
def data():
    return ss.ScaleData(pool=_rows(260, "P", 1), dev=_rows(30, "D", 2), test=_rows(60, "T", 3))


def test_scale_data_load_keeps_only_study_fields(tmp_path):
    # each spawned worker loads its own copy: the full labelled rows were 1.9 GB per worker (8 workers + 2.3 GB
    # BADGE embeddings each overflowed the 30 GB job on ada), so only what the study reads is kept
    from ecommerce_ner import scale_labels as sl
    full = {n: [dict(r, action="llm_gold", annotator="qwen3.5-9b", prompt_version="v1", timestamp=1.0,
                     unaligned_mentions=[], brand_hint="B", split=n, subcategory_l2="Cases")
                for r in _rows(k, n[0].upper(), i)] for i, (n, k) in enumerate((("pool", 30), ("dev", 5), ("test", 8)))}
    sl.write_labelled([r for rows in full.values() for r in rows], tmp_path)
    d = ss.ScaleData.load(tmp_path)
    assert set(d.pool[0]) == {"parent_asin", "text", "entities", "category", "subcategory", "subcategory_l2"}
    assert all(isinstance(e, tuple) and len(e) == 3 for r in d.pool for e in r["entities"])
    assert [list(e) for e in d.pool[3]["entities"]] == [list(e) for e in full["pool"][3]["entities"]]
    assert d.fingerprint == ss.ScaleData(full["pool"], full["dev"], full["test"]).fingerprint


def _cfg(**kw):
    base = dict(n_base=40, batch=20, n_rounds=3, epochs=1, patience=1, train_batch_size=16, embed_batch_size=32,
                seed=0)
    base.update(kw)
    return ss.ScaleRunConfig(**base)


def _run(cfg, data, tmp_path, name=None, **kw):
    bb = ss.make_backbone(cfg)
    return ss.run_scale_run(cfg, data, bb, tmp_path / "base", tmp_path / "runs" / (name or f"{cfg.sampler}.json"),
                            device="cpu", **kw)


def test_config_validation_and_specs():
    with pytest.raises(ValueError):
        ss.ScaleRunConfig(sampler="margin")
    with pytest.raises(ValueError):
        ss.ScaleRunConfig(backbone="lstm")
    a, b = _cfg(sampler="badge"), _cfg(sampler="random", batch=7, n_rounds=9)
    assert a.base_spec() == b.base_spec()            # samplers / batch sizes of a seed share the base model
    assert _cfg(epochs=2).base_spec() != a.base_spec()
    assert ss.ScaleRunConfig(backbone="transformer").dtype == "float16" and a.dtype == "float32"


def test_data_must_be_disjoint():
    rows = _rows(5, "P", 1)
    with pytest.raises(ValueError, match="disjoint"):
        ss.ScaleData(pool=rows, dev=[], test=[dict(rows[0], split="test")])
    dup_title = dict(rows[1], parent_asin="ZZ", text=rows[1]["text"].upper())
    with pytest.raises(ValueError, match="disjoint"):
        ss.ScaleData(pool=rows, dev=[dup_title], test=[])


def test_transformer_schedule_and_overrides(tmp_path):
    s = ss.transformer_schedule(100_000, epochs=3.0, titles_per_step=50, warmup=200)
    assert s["max_steps"] == 6000 and s["eval_frequency"] == 600 and s["patience"] == 1800 and s["warmup_steps"] == 200
    assert ss.transformer_schedule(60, 3.0, 50)["max_steps"] == 100         # floor, a multiple of eval_frequency
    odd = ss.transformer_schedule(104_321, 3.0, 50)                          # spacy train only evaluates at multiples
    assert odd["max_steps"] % odd["eval_frequency"] == 0 and odd["max_steps"] >= 6260
    bb = ss.TransformerBackbone(_cfg(backbone="transformer", trf_model="tiny"), gpu_id=-1)
    ov = bb.overrides(50_000, 7, tmp_path / "t.spacy", tmp_path / "d.spacy", tmp_path / "l.json")
    assert ov["paths.transformer"] == "tiny" and ov["system.seed"] == 7 and ov["training.max_steps"] == 3000
    table = ss.ner_move_table(["A", "B"])
    assert table["4"] == {"A": 1, "B": 1, "": 1} and table["5"] == {"": 1}


def test_selection_summary_near_dups():
    items = [{"text": "Anker Case black 123", "subcategory": "Cases"},
             {"text": "Anker Case black 456", "subcategory": "Cases"},        # same 40-letter key as the first
             {"text": "Belkin Charger", "subcategory": "Chargers"}]
    s = ss.selection_summary(items, labelled_keys={ss.near_dup_key("Belkin Charger 9")})
    assert s["by_stratum"] == {"Cases": 2, "Chargers": 1} and s["n"] == 3
    assert s["by_stratum_l2"] == {"Cases": 2, "Chargers": 1}
    assert s["near_dup_rate"] == round(2 / 3, 4)


def test_subcat_l2_and_per_group_prf():
    assert ss.subcat_l2({"subcategory": "Cases > Basic Cases", "subcategory_l2": "Cases"}) == "Cases"
    assert ss.subcat_l2({"subcategory": "Cases > Basic Cases"}) == "Cases"        # derived when not recorded
    assert ss.subcat_l2({"subcategory": None}) == "uncategorised"
    docs = [{"tp": 2, "fp": 0, "fn": 2}, {"tp": 1, "fp": 1, "fn": 0}, {"tp": 0, "fp": 0, "fn": 1}]
    out = ss.per_group_prf(docs, ["A", "A", "B"])
    assert out["A"] == {"p": 0.75, "r": 0.6, "f": 0.6667, "n_docs": 2}
    assert out["B"] == {"p": 0.0, "r": 0.0, "f": 0.0, "n_docs": 1}


def test_run_scale_run_tiny_both_samplers(data, tmp_path):
    res = {}
    for sampler in ("badge", "random"):
        res[sampler] = _run(_cfg(sampler=sampler), data, tmp_path)
    for sampler, r in res.items():
        curve = r["curve"]
        assert r["complete"] and [c["round"] for c in curve] == [0, 1, 2, 3]
        assert [c["labels"] for c in curve] == [40, 60, 80, 100]
        assert r["labels_spent"] == 60
        for c in curve:
            assert c["train_loss"] >= 0 and c["test_loss"] > 0 and 0 <= c["test"]["ents_f"] <= 1
            assert set(c["test"]["per_category"]) <= set(STRATA) and c["test"]["per_category"]
            assert set(c["test"]["per_label"]) == {"BRAND", "PRODUCT_TYPE", "COMPATIBLE_DEVICE", "MATERIAL", "COLOR_ATTR"}
        picked = [a for c in curve[1:] for a in c["selected"]["asins"]]
        assert len(picked) == len(set(picked)) == 60                       # no repeats
        base_ids = set(a["parent_asin"] for a in [data.pool[i] for i in ss.base_set(data.pool, 40, 0)])
        assert not base_ids & set(picked)
        assert all(a.startswith("P") for a in picked)                      # never from dev / test
        for c in curve[1:]:
            assert sum(c["selected"]["by_stratum"].values()) == 20 and c["time_pick_s"] >= 0
        assert r["auc_test_loss"] > 0 and r["auc_f"] >= 0
    # paired: identical round-0 entry (shared base model), different picks
    assert res["badge"]["curve"][0] == res["random"]["curve"][0]
    assert res["badge"]["curve"][1]["selected"]["asins"] != res["random"]["curve"][1]["selected"]["asins"]
    assert res["badge"]["curve"][0]["test_loss"] > res["badge"]["curve"][3]["test_loss"] * 0.5   # sane scale
    assert (tmp_path / "base" / "spacy" / "seed0_n40" / ss.BASE_MARKER).exists()


def test_complete_run_is_not_redone_and_config_mismatch_raises(data, tmp_path):
    cfg = _cfg(sampler="random", n_rounds=1)
    a = _run(cfg, data, tmp_path)
    again = _run(cfg, data, tmp_path)
    assert again == a
    with pytest.raises(ValueError, match="another config"):
        _run(_cfg(sampler="random", n_rounds=2), data, tmp_path, name="random.json")


def test_base_model_cache_spec_mismatch(data, tmp_path):
    cfg = _cfg()
    bb = ss.make_backbone(cfg)
    _, m1 = ss.get_base_model(cfg, data, bb, tmp_path)
    _, m2 = ss.get_base_model(cfg, data, bb, tmp_path)            # served from the cache
    assert m1["test_loss"] == m2["test_loss"]
    with pytest.raises(ValueError, match="other settings"):
        ss.get_base_model(_cfg(epochs=2), data, ss.make_backbone(_cfg(epochs=2)), tmp_path)


class _Crash(Exception):
    pass


class _CrashingBackbone(ss.SpacyBackbone):
    """Fails in the round-3 training (labelled = 40 + 3 * 20 = 100), like a killed job."""

    def train(self, items, dev, workdir, seed):
        if len(items) == 100:
            raise _Crash()
        return super().train(items, dev, workdir, seed)


@pytest.mark.parametrize("sampler", ["random", "badge"])
def test_resume_equals_clean_run(data, tmp_path, sampler):
    cfg = _cfg(sampler=sampler)
    clean = _run(cfg, data, tmp_path / "clean")
    crash_dir = tmp_path / "crash"
    out = crash_dir / "runs" / f"{sampler}.json"
    with pytest.raises(_Crash):
        ss.run_scale_run(cfg, data, _CrashingBackbone(cfg), crash_dir / "base", out, device="cpu")
    partial = json.loads(out.read_text())
    assert partial["complete"] is False and [c["round"] for c in partial["curve"]] == [0, 1, 2]
    resumed = ss.run_scale_run(cfg, data, ss.SpacyBackbone(cfg), crash_dir / "base", out, device="cpu")
    assert resumed["complete"] and [c["labels"] for c in resumed["curve"]] == [40, 60, 80, 100]
    for a, b in zip(clean["curve"], resumed["curve"]):
        assert a["selected"]["asins"] == b["selected"]["asins"] if "selected" in a else True
    assert not out.with_suffix(".ckpt").exists()                   # checkpoint removed on completion


def test_resume_without_checkpoint_retrains(data, tmp_path):
    cfg = _cfg(sampler="random")
    clean = _run(cfg, data, tmp_path / "clean")
    out = tmp_path / "x" / "runs" / "random.json"
    with pytest.raises(_Crash):
        ss.run_scale_run(cfg, data, _CrashingBackbone(cfg), tmp_path / "x" / "base", out, device="cpu", checkpoint=False)
    resumed = ss.run_scale_run(cfg, data, ss.SpacyBackbone(cfg), tmp_path / "x" / "base", out, device="cpu",
                               checkpoint=False)
    assert [c["selected"]["asins"] for c in resumed["curve"][1:]] == [c["selected"]["asins"] for c in clean["curve"][1:]]


def test_pool_smaller_than_batch(data, tmp_path):
    small = ss.ScaleData(pool=data.pool[:50], dev=data.dev, test=data.test)
    r = _run(_cfg(sampler="badge", n_base=40, batch=20, n_rounds=2), small, tmp_path)
    assert [c["labels"] for c in r["curve"]] == [40, 50]            # the 10 remaining titles, then nothing left
    assert r["labels_spent"] == 10


def test_project_cost_arithmetic():
    timings = [
        {"backbone": "spacy", "batch": 1000, "n_base": 50_000, "n_pool": 400_000, "train_s_per_title": 0.01,
         "embed_s": 400.0, "pick_s": 40.0, "eval_s": 100.0, "base_train_s": 3600.0},
        {"backbone": "transformer", "batch": 1000, "n_base": 50_000, "n_pool": 400_000, "train_s_per_title": 0.05,
         "embed_s": 800.0, "pick_s": 100.0, "eval_s": 200.0, "base_train_s": 7200.0},
    ]
    out = ss.project_cost(timings, seeds={"spacy": 20, "transformer": 6}, batches=(10_000,))
    cells = {(c["backbone"], c["batch"], c.get("sampler")): c for c in out["cells"]}
    # spaCy random, b=10k: rounds 1..5 train on 60k..100k titles
    run_s = sum(0.01 * (50_000 + r * 10_000) + 100 for r in range(1, 6))
    assert cells[("spacy", 10_000, "random")]["cpu_hours"] == round(20 * run_s / 3600, 1)
    # BADGE adds the pool embedding (1 ms / title) and one pool pass per pick (40 s / (400k x 1k) per pool-pick)
    extra = sum(0.001 * (400_000 - (r - 1) * 10_000) + 1e-7 * (400_000 - (r - 1) * 10_000) * 10_000
                for r in range(1, 6))
    assert cells[("spacy", 10_000, "badge")]["cpu_hours"] == round(20 * (run_s + extra) / 3600, 1)
    assert cells[("spacy", "base", None)]["cpu_hours"] == 20.0
    assert cells[("transformer", 10_000, "badge")]["gpu_hours"] > cells[("transformer", 10_000, "random")]["gpu_hours"]
    assert out["totals"]["cpu_hours"] == round(sum(c["cpu_hours"] for c in out["cells"] if "cpu_hours" in c), 1)
    assert not any(c["needs_owner_signoff"] for c in out["cells"])
    big = ss.project_cost(timings, seeds={"spacy": 20, "transformer": 6}, batches=(1_000,))
    assert {c["rounds"] for c in big["cells"] if "rounds" in c} == {50}
    tiny_allowance = ss.project_cost(timings, seeds={"spacy": 20, "transformer": 6}, batches=(10_000,),
                                     week_fraction_limit=1e-4)
    assert any(c["needs_owner_signoff"] for c in tiny_allowance["cells"])
    bigger_pool = ss.project_cost(timings, seeds={"spacy": 1}, batches=(10_000,), pool_total=900_000)
    small_pool = ss.project_cost(timings, seeds={"spacy": 1}, batches=(10_000,))
    c1 = {(c["backbone"], c["batch"], c.get("sampler")): c for c in bigger_pool["cells"]}[("spacy", 10_000, "badge")]
    c0 = {(c["backbone"], c["batch"], c.get("sampler")): c for c in small_pool["cells"]}[("spacy", 10_000, "badge")]
    assert c1["per_run_hours"] > c0["per_run_hours"]


def test_learning_curve_resumable(data, tmp_path):
    cfg = _cfg(sampler="random")
    bb = ss.make_backbone(cfg)
    out = tmp_path / "lc.json"
    r = ss.learning_curve(cfg, data, bb, [20, 40, 80], out)
    assert [p["labels"] for p in r["points"]] == [20, 40, 80]
    assert all(p["test_loss"] > 0 and p["test"]["per_category"] for p in r["points"])
    again = ss.learning_curve(cfg, data, bb, [20, 40, 80, 120], out)      # only the new size is trained
    assert [p["labels"] for p in again["points"]] == [20, 40, 80, 120]
    assert again["points"][:3] == r["points"]
    with pytest.raises(ValueError):
        ss.learning_curve(_cfg(sampler="random", epochs=3), data, bb, [20], out)


def test_gpu_lock_is_exclusive_and_noop_without_path(tmp_path):
    import threading
    import time as _t
    with ss._GpuLock(None):
        pass
    lock_path = tmp_path / "x" / ".gpu.lock"
    order = []

    def hold(tag, secs):
        with ss._GpuLock(lock_path):
            order.append(f"{tag}-in")
            _t.sleep(secs)
            order.append(f"{tag}-out")

    a = threading.Thread(target=hold, args=("a", 0.3))
    a.start()
    _t.sleep(0.1)
    b = threading.Thread(target=hold, args=("b", 0.0))
    b.start()
    a.join(); b.join()
    assert order == ["a-in", "a-out", "b-in", "b-out"]


def test_badge_pick_holds_an_embed_slot_random_does_not(monkeypatch):
    # Each spaCy worker's BADGE matrix is ~2 GB of the pool (8 workers x 4.8 GB peak overflowed a 30 GB ada job):
    # --embed-slots caps how many workers hold one at a time. The slot must cover the embedding AND the pick.
    from ecommerce_ner import badge_fast as bf
    events = []

    class Slot:
        def __enter__(self):
            events.append("acquire")

        def __exit__(self, *exc):
            events.append("release")

    def fake_embed(nlp, texts, batch_size, dtype):
        events.append("embed")
        return np.ones((len(texts), 3), dtype=dtype), None, None

    def fake_pick(G, k, seed, device=None):
        events.append("pick")
        return list(range(k))

    monkeypatch.setattr(bf, "batched_gradient_embeddings", fake_embed)
    monkeypatch.setattr(bf, "pick_badge", fake_pick)
    monkeypatch.setattr(ss, "_EMBED_SLOTS", Slot())
    assert ss.pick(ss.ScaleRunConfig(sampler="badge"), None, ["a", "b", "c"], 2, 0, device="cpu")[0] == [0, 1]
    assert events == ["acquire", "embed", "pick", "release"]
    events.clear()
    ss.pick(ss.ScaleRunConfig(sampler="random"), None, ["a", "b", "c"], 2, 0, device="cpu")
    assert events == []


def test_gpu_lock_is_per_slurm_job(tmp_path, monkeypatch):
    # The lock serialises the workers of ONE job on its GPU. Two jobs on one node have different GPUs but share the
    # node-local cache dir (ada jobs 29534/29535 waited on each other's picks): key the lock by the Slurm job.
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert ss.gpu_lock_path(tmp_path) == tmp_path / ".gpu_pick.lock"
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    a = ss.gpu_lock_path(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "124")
    assert a != ss.gpu_lock_path(tmp_path) and a.parent == tmp_path and "123" in a.name
