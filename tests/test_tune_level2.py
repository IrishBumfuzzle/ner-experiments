"""Tests for the Level-2 tuning runner (experiments/tune_level2.py) and the
``--tuned`` / replay-default changes in experiments/level2_samplers.py."""

import inspect
import json
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))

import level2_samplers as l2  # noqa: E402
import tune_level2 as tl  # noqa: E402


def _default(fn, name):
    return inspect.signature(fn).parameters[name].default


def test_grids_have_equal_size_and_default_first():
    from ecommerce_ner.al_strategies import NeymanSampler, OnlineLTRSampler, UncertaintyClusterSampler
    from ecommerce_ner.embeddings import EmbeddingStore

    sizes = {a: len(tl.grid_for(a, tl.DEFAULT_GRID_SIZE)) for a in tl.GRIDS}
    assert set(sizes.values()) == {tl.DEFAULT_GRID_SIZE}
    assert not set(tl.GRIDS) & set(tl.UNTUNED)

    ltr = tl.GRIDS["ltr"]["candidates"][0]
    for k in ("eta0", "gamma0", "surrogate"):
        assert ltr[k] == _default(OnlineLTRSampler.__init__, k)
    assert tl.GRIDS["uncertainty-cluster"]["candidates"][0]["top_factor"] == \
        _default(UncertaintyClusterSampler.__init__, "top_factor")
    hy = tl.GRIDS["hybrid"]["candidates"][0]
    for k in ("uncertainty_weight", "diversity_weight"):
        assert hy[k] == _default(EmbeddingStore.sample_active_learning_pool, k)
    ney = tl.GRIDS["neyman"]["candidates"][0]
    assert ney["within"] == _default(NeymanSampler.__init__, "within")
    assert ney["spread"] == _default(NeymanSampler.__init__, "spread")
    assert tl.GRIDS["margin"]["candidates"][0] == {"beam_width": 8}  # sample_candidates' margin default

    for arm in tl.GRIDS:  # config ids unique within an arm
        slugs = [tl.config_slug(c) for c in tl.GRIDS[arm]["candidates"]]
        assert len(set(slugs)) == len(slugs)


def test_grid_size_limits_and_seed_guard():
    assert len(tl.grid_for("margin", 2)) == 2
    with pytest.raises(ValueError):
        tl.grid_for("margin", 99)
    with pytest.raises(KeyError):
        tl.grid_for("random", 4)
    tl.check_tuning_seeds([100, 101, 102])
    with pytest.raises(ValueError):
        tl.check_tuning_seeds([100, 5])


def _fake_run(arm, kw, seed, dev_fs, test_fs=None, i=0):
    labels = [100 + 50 * r for r in range(len(dev_fs))]
    test_fs = test_fs or [0.0] * len(dev_fs)
    return {
        "arm": f"{arm}@{tl.config_slug(kw)}",
        "config": {"seed": seed, "replay_ratio": 0.8, "budget": 50, "strategy_kwargs": kw},
        "curve": [{"labels": x, "dev_f": d, "test": {"ents_f": t}} for x, d, t in zip(labels, dev_fs, test_fs)],
        "tuning": {"arm": arm, "config_index": i, "config_id": tl.config_slug(kw), "config": kw},
    }


def test_dev_auc_ignores_test():
    a = _fake_run("margin", {"beam_width": 8}, 100, [0.5, 0.7], test_fs=[0.9, 0.9])
    assert tl.dev_auc(a) == pytest.approx(0.6)


def test_select_picks_best_dev_auc_ties_go_to_default_and_incomplete_is_none():
    grid = tl.grid_for("margin", 3)
    seeds = [100, 101]
    dev = {0: [0.5, 0.6], 1: [0.5, 0.7], 2: [0.5, 0.65]}
    # test curve favours config 2 -- must not matter
    runs = {"margin": {tl.config_slug(kw): {s: _fake_run("margin", kw, s, dev[i], [0.1, 0.1 if i < 2 else 0.99])
                                            for s in seeds} for i, kw in enumerate(grid)}}
    sel = tl.select_configs(runs, {"margin": grid}, seeds)["margin"]
    assert sel["complete"] and sel["chosen_index"] == 1 and sel["chosen"] == grid[1]
    assert sel["configs"][1]["delta_vs_default"] == pytest.approx(0.05)

    tie = {"margin": {tl.config_slug(kw): {s: _fake_run("margin", kw, s, [0.5, 0.6]) for s in seeds}
                      for kw in grid}}
    assert tl.select_configs(tie, {"margin": grid}, seeds)["margin"]["chosen_index"] == 0

    del runs["margin"][tl.config_slug(grid[2])][101]
    sel = tl.select_configs(runs, {"margin": grid}, seeds)["margin"]
    assert not sel["complete"] and sel["chosen"] is None


def test_build_tuned_from_run_files(tmp_path):
    runs_dir = tmp_path / "tune"
    runs_dir.mkdir()
    seeds = [100, 101]
    for arm in ("margin", "ltr"):
        for i, kw in enumerate(tl.grid_for(arm, 2)):
            for s in seeds:
                r = _fake_run(arm, kw, s, [0.5, 0.6 + 0.05 * i], i=i)
                tl.run_path(runs_dir, arm, tl.config_slug(kw), 0.8, 50, s).write_text(json.dumps(r))
    (runs_dir / "protocol.json").write_text("{}")  # ignored by load_runs
    tuned = tl.build_tuned(runs_dir, ["margin", "ltr"], 2, seeds, {"replay_ratio": 0.8, "budget": 50})
    on_disk = json.loads((tmp_path / "tuned.json").read_text())
    assert on_disk == tuned
    assert tuned["chosen"] == {"margin": {"beam_width": 4}, "ltr": tl.grid_for("ltr", 2)[1]}
    assert tuned["grid"]["ltr"]["configs"][0]["eta0"] == 0.01
    assert "random" in tuned["untuned"] and not tuned["incomplete"]
    assert len(tuned["scores"]["margin"]) == 2


def test_apply_tuned_and_protocol_check():
    tuned = {"chosen": {"ltr": {"eta0": 1.0, "gamma0": 0.1, "surrogate": "squared"}},
             "chosen_index": {"ltr": 2}, "grid": {"ltr": {"strategy": "ltr"}}, "tuning_seeds": [100, 101, 102],
             "untuned": {"random": "no hyperparameters"}, "incomplete": ["margin"],
             "protocol": {"replay_ratio": 0.8, "budget": 50, "n_rounds": 8}}
    kw, rec = l2.apply_tuned("ltr", "ltr", {}, tuned)
    assert kw == tuned["chosen"]["ltr"] and rec["tuned"] and rec["tuned_index"] == 2
    kw, rec = l2.apply_tuned("ltr", "ltr", {"n_pca": 4}, tuned)  # extra knob, not overriding
    assert kw["n_pca"] == 4 and kw["eta0"] == 1.0 and rec["tuned"]
    with pytest.warns(UserWarning):
        kw, rec = l2.apply_tuned("ltr", "ltr", {"eta0": 0.1}, tuned)
    assert kw["eta0"] == 0.1 and not rec["tuned"]
    kw, rec = l2.apply_tuned("random", "random", {}, tuned)
    assert kw == {} and not rec["tuned"] and rec["untuned_reason"] == "no hyperparameters"
    assert l2.apply_tuned("margin", "margin", {}, tuned)[1]["untuned_reason"] == "tuning incomplete"
    assert not l2.apply_tuned("ltr-x", "ltr", {}, tuned)[1]["tuned"]

    class A:
        replay_ratios, budgets, rounds, seeds = [0.8], [25], 8, [0, 100]
    msgs = l2.check_tuned_protocol(tuned, A())
    assert any("budget" in m for m in msgs) and any("100" in m for m in msgs)
    assert not any("replay" in m or "n_rounds" in m for m in msgs)
    assert l2.run_path(Path("x"), "ltr", 0.8, 50, 0, tuned=True).name == "ltr__rr0.8__B50__seed0__tuned.json"


def test_level2_defaults_replay_08_and_tuned_tag(tmp_path, monkeypatch):
    out = tmp_path / "l2"
    (out / "main").mkdir(parents=True)
    l2.run_path(out / "main", "random", 0.8, 50, 0).write_text("{}")  # done -> no jobs to run
    monkeypatch.setattr(sys, "argv", ["level2_samplers.py", "--out-dir", str(out), "--arms", "random",
                                      "--seeds", "0", "--workers", "1"])
    l2.main()
    proto = json.loads((out / "main" / "protocol.json").read_text())
    assert proto["replay_ratios"] == [0.8] and proto["tuned"] is None

    tuned_path = tmp_path / "tuned.json"
    tuned_path.write_text(json.dumps({"chosen": {}, "untuned": {"random": "no hyperparameters"},
                                      "protocol": {"replay_ratio": 0.8}, "tuning_seeds": [100]}))
    (out / "tuned").mkdir()
    l2.run_path(out / "tuned", "random", 0.8, 50, 0).write_text("{}")
    monkeypatch.setattr(sys, "argv", ["level2_samplers.py", "--out-dir", str(out), "--arms", "random",
                                      "--seeds", "0", "--workers", "1", "--tuned", str(tuned_path)])
    l2.main()
    assert json.loads((out / "tuned" / "protocol.json").read_text())["tuned"] == str(tuned_path)


def test_sample_candidates_forwards_neyman_knobs(monkeypatch):
    from ecommerce_ner import al_strategies as al

    seen = {}

    class Fake:
        def __init__(self, model, **kw):
            seen.update(kw)

        def sample(self, *a, **k):
            return []

    monkeypatch.setattr(al, "NeymanSampler", Fake)
    al.sample_candidates("neyman", None, [], 5)
    assert seen["spread"] == "bernoulli" and seen["min_per_stratum"] == 1 and seen["within"] == "uncertainty"
    al.sample_candidates("neyman", None, [], 5, spread="std", min_per_stratum=0, within="uncertainty-cluster")
    assert seen["spread"] == "std" and seen["min_per_stratum"] == 0 and seen["within"] == "uncertainty-cluster"


# ---------------------------------------------------------------------------
# --tuned wiring and resume safety
# ---------------------------------------------------------------------------

_TUNED = {"chosen": {"ltr": {"eta0": 1.0, "gamma0": 0.1, "surrogate": "squared"}}, "chosen_index": {"ltr": 2},
          "grid": {"ltr": {"strategy": "ltr"}}, "tuning_seeds": [100, 101, 102],
          "untuned": {"random": "no hyperparameters"}, "incomplete": [], "protocol": {"replay_ratio": 0.8}}


def _l2_args(**over):
    import argparse
    a = dict(tuned="tuned.json", with_defaults=True, replay_ratios=[0.8], budgets=[50], seeds=[0, 1], n_seed=100,
             rounds=8, retrain_epochs=8, start_epochs=15, recipe="incremental", swap_gate=False,
             pool_subsample=None, beam_width=4)
    a.update(over)
    return argparse.Namespace(**a)


def test_level2_tuned_jobs_carry_chosen_kwargs_and_default_baseline(tmp_path):
    arms = [l2.parse_arm("ltr"), l2.parse_arm("random")]
    jobs = l2.build_jobs(arms, _l2_args(), _TUNED, tmp_path)
    by = {(c["label"], c["seed"]): (c, p, e) for c, p, e in jobs}
    assert len(jobs) == 3 * 2  # ltr (tuned), ltr-default, random x 2 seeds
    cfg, path, extra = by[("ltr", 0)]
    assert cfg["strategy_kwargs"] == _TUNED["chosen"]["ltr"] and cfg["replay_ratio"] == 0.8
    assert extra["tuned"] is True and extra["tuned_config"] == _TUNED["chosen"]["ltr"]
    assert path.name.endswith("__tuned.json")
    cfg, path, extra = by[("ltr-default", 1)]
    assert cfg["strategy"] == "ltr" and cfg["strategy_kwargs"] == {} and not extra["tuned"]
    assert extra["default_of"] == "ltr" and not path.name.endswith("__tuned.json")
    assert not by[("random", 0)][2]["tuned"]
    assert len(l2.build_jobs(arms, _l2_args(with_defaults=False), _TUNED, tmp_path)) == 2 * 2
    assert all(e is None for _, _, e in l2.build_jobs(arms, _l2_args(tuned=None), None, tmp_path))


def test_level2_run_merges_extra_into_run_json(tmp_path, monkeypatch):
    from ecommerce_ner import simulation as sim

    def fake_run_simulation(cfg, data, cache_dir, out_path):
        assert out_path is None  # _run writes the file itself after merging `extra`
        return {"arm": cfg.arm, "config": {"seed": cfg.seed, "strategy_kwargs": cfg.strategy_kwargs},
                "curve": [], "final_test_f": 0.5, "auc_f": 0.4, "wall_time_s": 1.0}

    monkeypatch.setattr(sim, "run_simulation", fake_run_simulation)
    monkeypatch.setattr(sim.GoldData, "load", classmethod(lambda cls, *a, **k: None))
    cfg, path, extra = next(j for j in l2.build_jobs([l2.parse_arm("ltr")], _l2_args(seeds=[0]), _TUNED, tmp_path)
                            if j[2]["tuned"])
    l2._run(cfg, str(tmp_path / "cache"), str(path), extra)
    res = json.loads(path.read_text())
    assert res["tuned"] is True and res["tuned_config"] == _TUNED["chosen"]["ltr"] and res["tuned_index"] == 2
    assert res["config"]["strategy_kwargs"] == _TUNED["chosen"]["ltr"]
    assert not list(tmp_path.glob("*.partial"))


def test_level2_resume_reruns_stale_tuned_file_and_flags_collisions(tmp_path):
    arms = [l2.parse_arm("ltr")]
    args = _l2_args(seeds=[0], with_defaults=False)
    path = l2.run_path(tmp_path, "ltr", 0.8, 50, 0, tuned=True)
    path.write_text(json.dumps({"tuned": True, "tuned_config": _TUNED["chosen"]["ltr"]}))
    assert l2.build_jobs(arms, args, _TUNED, tmp_path) == []  # same config -> skipped
    path.write_text(json.dumps({"tuned": True, "tuned_config": {"eta0": 0.1, "gamma0": 0.1,
                                                                "surrogate": "squared"}}))
    with pytest.warns(UserWarning, match="another tuned config"):
        jobs = l2.build_jobs(arms, args, _TUNED, tmp_path)
    assert [p for _, p, _ in jobs] == [path]

    assert l2.tuned_collisions(tmp_path) == []
    l2.run_path(tmp_path, "ltr", 0.8, 50, 0).write_text("{}")
    msgs = l2.tuned_collisions(tmp_path)
    assert len(msgs) == 1 and "ltr__rr0.8__B50__seed0.json" in msgs[0]


_PROTO = {"replay_ratio": 0.8, "budget": 50, "n_rounds": 2, "n_seed": 100, "retrain_epochs": 8,
          "start_epochs": 15, "recipe": "incremental", "swap_gate": False, "pool_subsample": None, "beam_width": 4}


def test_tune_collect_runs_skips_other_protocols(tmp_path):
    seeds = [100, 101]
    grid = tl.grid_for("margin", 2)
    for i, kw in enumerate(grid):
        for s in seeds:
            r = _fake_run("margin", kw, s, [0.5, 0.6 + 0.05 * i], i=i)
            r["config"].update(_PROTO)
            tl.run_path(tmp_path, "margin", tl.config_slug(kw), 0.8, 50, s).write_text(json.dumps(r))
    # an older run of config 0 at another --rounds, same file-name key space but another file
    odd = _fake_run("margin", grid[0], 102, [0.9, 0.99])
    odd["config"].update({**_PROTO, "n_rounds": 8})
    (tmp_path / "margin__old__seed102.json").write_text(json.dumps(odd))

    skipped = []
    runs = tl.collect_runs(tmp_path, _PROTO, skipped)
    assert 102 not in runs["margin"][tl.config_slug(grid[0])] and len(skipped) == 1 and "n_rounds" in skipped[0]
    assert 102 in tl.collect_runs(tmp_path)["margin"][tl.config_slug(grid[0])]  # no protocol -> no filter
    tuned = tl.build_tuned(tmp_path, ["margin"], 2, seeds, _PROTO, tmp_path / "t.json")
    assert tuned["chosen_index"]["margin"] == 1 and len(tuned["skipped_other_protocol"]) == 1


def test_tune_build_jobs_resume_and_protocol_rerun(tmp_path):
    grids = {"margin": tl.grid_for("margin", 2)}
    jobs = tl.build_jobs(grids, [100], tmp_path, _PROTO)
    assert len(jobs) == 2
    cfg, path, tuning = jobs[1]
    assert cfg["strategy_kwargs"] == grids["margin"][1] and cfg["n_rounds"] == 2 and tuning["config_index"] == 1
    r = _fake_run("margin", grids["margin"][1], 100, [0.5, 0.6], i=1)
    r["config"].update(_PROTO)
    path.write_text(json.dumps(r))
    assert [j[1] for j in tl.build_jobs(grids, [100], tmp_path, _PROTO)] == [jobs[0][1]]  # resumed
    redo = tl.build_jobs(grids, [100], tmp_path, {**_PROTO, "n_rounds": 8})
    assert {j[1] for j in redo} == {jobs[0][1], path}  # other protocol -> re-run, not silently kept
    assert tl.estimate_cpu_seconds(redo) > 0
