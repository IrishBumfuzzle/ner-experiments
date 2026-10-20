"""experiments/badge_scale.py: job building, protocol checks, timing projection, end-to-end smoke. Mock data."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

from ecommerce_ner import scale_labels as sl  # noqa: E402
from ecommerce_ner import scale_study as ss  # noqa: E402
from ecommerce_ner.cli import EXPERIMENT_RUNNERS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_scale_study import _rows  # noqa: E402

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bs = _load("badge_scale")

SMALL = ["--n-base", "40", "--total", "80", "--epochs", "1", "--patience", "1", "--train-batch-size", "16",
         "--embed-batch-size", "32"]


def _args(tmp_path, *extra, cmd="run"):
    ap_args = [cmd, "--tag", "t", "--out-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "base"),
               "--data-dir", str(tmp_path / "labelled"), "--device", "cpu", *SMALL, *extra]
    import argparse
    captured = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, argv=None, namespace=None):
        captured["args"] = orig(self, argv, namespace)
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = grab
    try:
        with pytest.raises(SystemExit):
            bs.main(ap_args)
    finally:
        argparse.ArgumentParser.parse_args = orig
    return captured["args"]


@pytest.fixture()
def labelled(tmp_path):
    rows = _rows(120, "P", 1) + _rows(20, "D", 2) + _rows(40, "T", 3)
    for r in rows:
        r["split"] = {"P": "pool", "D": "dev", "T": "test"}[r["parent_asin"][0]]
    sl.write_labelled(rows, tmp_path / "labelled")
    return tmp_path


def test_run_path_layout_and_rounds():
    assert bs.run_path(Path("o"), "spacy", 10_000, "badge", 3) == Path("o/spacy/b10000/badge_seed3.json")
    assert [bs.n_rounds(100_000, 50_000, b) for b in (10_000, 5_000, 1_000)] == [5, 10, 50]
    assert bs.n_rounds(100, 50, 7) == 8


def test_cli_entry_points_resolve():
    for name in ("scale-prep", "badge-scale", "badge-scale-report"):
        script, _ = EXPERIMENT_RUNNERS[name]
        assert (EXPERIMENTS / script).exists(), script


def test_build_jobs_skips_complete_resumes_partial_and_orders(tmp_path):
    args = _args(tmp_path, "--seeds", "0", "1", "--batches", "20", "10")
    out = tmp_path / "runs" / "t"
    jobs = bs.build_jobs(args, out)
    assert len(jobs) == 2 * 2 * 2
    assert [j[0]["seed"] for j in jobs] == [0, 0, 0, 0, 1, 1, 1, 1]            # seed-major
    assert [j[0]["batch"] for j in jobs[:4]] == [20, 20, 10, 10]                # big batches first
    assert jobs[0][0]["n_rounds"] == 2 and jobs[2][0]["n_rounds"] == 4
    done_cfg, done_path = jobs[0]
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done_path.write_text(json.dumps({"config": done_cfg, "complete": True}))
    part_cfg, part_path = jobs[1]
    part_path.write_text(json.dumps({"config": part_cfg, "complete": False}))
    again = bs.build_jobs(args, out)
    assert len(again) == 7 and done_path not in [j[1] for j in again] and part_path in [j[1] for j in again]
    part_path.write_text("{ torn")                                              # unreadable partial output: redo
    assert part_path in [j[1] for j in bs.build_jobs(args, out)]


def test_protocol_mismatch(tmp_path):
    args = _args(tmp_path, "--seeds", "0", "--batches", "20")
    out = tmp_path / "runs" / "t"
    cfg, path = bs.build_jobs(args, out)[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"config": dict(cfg, epochs=7), "complete": True}))
    with pytest.raises(bs.ProtocolMismatch, match="epochs"):
        bs.build_jobs(args, out)
    assert bs.config_mismatches({"a": 1.0, "b": "x"}, {"a": 1, "b": "y", "c": 3}) == ["b: 'x' != 'y'"]


def test_protocol_json_keeps_previous(tmp_path):
    args = _args(tmp_path, "--seeds", "0", "--batches", "20")
    out = tmp_path / "runs" / "t"
    out.mkdir(parents=True)
    bs.write_protocol(args, out)
    bs.write_protocol(args, out)
    assert not list(out.glob("protocol_*.json"))
    args.epochs = 3
    bs.write_protocol(args, out)
    assert len(list(out.glob("protocol_*.json"))) == 1
    assert json.loads((out / "protocol.json").read_text())["epochs"] == 3


def test_timing_projection_with_stub(tmp_path, capsys):
    args = _args(tmp_path, "--spacy-seeds", "20", "--trf-seeds", "6", cmd="timing")

    def stub(cfg, data, bb, cache_dir, device=None):
        per_title = 0.01 if cfg.backbone == "spacy" else 0.05
        n_pool = 400_000
        return {"backbone": cfg.backbone, "batch": cfg.batch, "n_base": cfg.n_base, "n_pool": n_pool,
                "n_train": cfg.n_base + cfg.batch, "base_train_s": 3600.0, "train_s": per_title * (cfg.n_base + cfg.batch),
                "train_s_per_title": per_title, "embed_s": 400.0, "pick_s": 1e-7 * n_pool * cfg.batch,
                "eval_s": 60.0, "epochs_run": 5}

    args.batches = [10_000, 5_000, 1_000]
    args.total, args.n_base, args.pool_total, args.week_fraction = 100_000, 50_000, None, 0.04
    res = bs.run_timing(args, ss.ScaleData([], [], []), measure=stub)
    assert [t["batch"] for t in res["timings"] if t["backbone"] == "spacy"] == [10_000, 5_000, 1_000]
    cells = {(c["backbone"], c["batch"], c.get("sampler")): c for c in res["projection"]["cells"]}
    assert cells[("spacy", 1_000, "badge")]["rounds"] == 50 and cells[("spacy", 5_000, "random")]["rounds"] == 10
    assert cells[("spacy", 1_000, "badge")]["cpu_hours"] > cells[("spacy", 10_000, "badge")]["cpu_hours"]
    assert res["seeds"] == {"spacy": 20, "transformer": 6}
    bs.print_projection(res)
    out = capsys.readouterr().out
    assert "projected cost" in out and "weeks of the 40-CPU cap" in out
    assert cells[("spacy", 1_000, "badge")]["needs_owner_signoff"]
    assert not cells[("spacy", 10_000, "random")]["needs_owner_signoff"]
    assert "NEED OWNER SIGN-OFF" in out and "spacy/b1000" in out


def _cli(args):
    """Run the runner as a script in a clean process (the real invocation). In-process this would fork a pytest
    process that has already used torch/OpenMP threads, which can deadlock the forked workers."""
    import subprocess
    return subprocess.run([sys.executable, str(EXPERIMENTS / "badge_scale.py"), *args], capture_output=True, text=True,
                          timeout=600, cwd=str(EXPERIMENTS.parent))


def test_end_to_end_run_and_resume_noop_and_mismatch(labelled, tmp_path):
    base = ["run", "--tag", "e2e", "--out-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "base"),
            "--data-dir", str(tmp_path / "labelled"), "--device", "cpu", *SMALL, "--seeds", "0",
            "--batches", "20", "--workers", "1"]
    r = _cli(base)
    assert r.returncode == 0, r.stderr[-2000:]
    d = tmp_path / "runs" / "e2e" / "spacy" / "b20"
    runs = {p.name: json.loads(p.read_text()) for p in d.glob("*.json")}
    assert set(runs) == {"badge_seed0.json", "random_seed0.json"} and all(r["complete"] for r in runs.values())
    assert [c["labels"] for c in runs["badge_seed0.json"]["curve"]] == [40, 60, 80]
    mtimes = {p.name: p.stat().st_mtime_ns for p in d.glob("*.json")}
    r = _cli(base)                                         # nothing left to do
    assert r.returncode == 0 and "0 runs to do" in r.stdout
    assert {p.name: p.stat().st_mtime_ns for p in d.glob("*.json")} == mtimes
    r = _cli(base + ["--learn-rate", "0.005"])
    assert r.returncode != 0 and "different protocol" in r.stderr + r.stdout and "learn_rate" in r.stderr + r.stdout
    r = _cli(base + ["--max-cpus", "0"])
    assert r.returncode != 0 and "exceeds" in r.stderr + r.stdout


def test_workers_are_spawned_from_an_importable_module():
    # thinc probes CUDA at import (thinc.compat: cupy.cuda.runtime.getDeviceCount()), so a parent that imports spaCy
    # has initialised CUDA; forked workers then die with cudaErrorInitializationError on a GPU node (ada job 27356).
    # Workers must be spawned, and spawn can only pickle functions from an importable module.
    assert bs.worker_context().get_start_method() == "spawn"
    for fn in (ss.init_worker, ss.base_job, ss.run_job):
        assert fn.__module__ == "ecommerce_ner.scale_study"


def test_end_to_end_through_ecommerce_ner_experiment(labelled, tmp_path):
    # `ecommerce-ner experiment badge-scale` loads the script with runpy: the spawned workers must still start
    args = ["run", "--tag", "cli", "--out-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "base"),
            "--data-dir", str(tmp_path / "labelled"), "--device", "cpu", *SMALL, "--seeds", "0",
            "--batches", "20", "--workers", "2", "--embed-slots", "1"]   # a real semaphore through spawn
    import subprocess
    r = subprocess.run([sys.executable, "-m", "ecommerce_ner.cli", "experiment", "badge-scale", *args],
                       capture_output=True, text=True, timeout=600, cwd=str(EXPERIMENTS.parent))
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    d = tmp_path / "runs" / "cli" / "spacy" / "b20"
    assert sorted(p.name for p in d.glob("*.json")) == ["badge_seed0.json", "random_seed0.json"]


def test_learning_curve_command(labelled, tmp_path):
    bs.main(["learning-curve", "--tag", "lc", "--out-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "base"),
             "--data-dir", str(tmp_path / "labelled"), *SMALL, "--sizes", "20", "40"])
    res = json.loads((tmp_path / "runs" / "lc" / "learning_curve_spacy.json").read_text())
    assert [p["labels"] for p in res["points"]] == [20, 40]


def test_transformer_requires_gpu(monkeypatch):
    monkeypatch.setattr(bs, "has_cuda", lambda: False)
    with pytest.raises(SystemExit, match="needs a GPU"):
        bs.check_transformer_device(["transformer"], None)
    bs.check_transformer_device(["spacy"], None)                    # the CNN never needs one
    bs.check_transformer_device(["transformer"], -1)                # explicit CPU (tiny test model)
    monkeypatch.setattr(bs, "has_cuda", lambda: True)
    bs.check_transformer_device(["transformer"], None)
