"""Linux-runnable tests for drift-adaptive refresh (MLX replaced by numpy array helpers).

Covers: FixedPolicy == the engine's old rule, the DriftPolicy trigger (1-step lag, cap,
missing working set, prefill seed), per-layer tau config, recorder causes, the harness drift
arms and the offline tau replay on synthetic RI=1 traces.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from palimpsest.mlx_x0 import refresh_policy as rp
from palimpsest.mlx_x0.prefetch_probe import RefreshRecorder

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bench = _load("hkv_prefetch_bench_rp", "hamon_prefetch_bench.py")
replay = _load("hkv_tau_replay", "hamon_tau_replay.py")


class _Tracked:
    """numpy scalar wrapper that records when it is read."""

    reads: list = []

    def __init__(self, v):
        self.v = v

    def item(self):
        _Tracked.reads.append(self)
        return float(self.v)


def _drift_policy(tau=0.2, n_kv=2, scheduled=None):
    sch = (lambda x: scheduled.append(x)) if scheduled is not None else (lambda x: None)
    return rp.DriftPolicy(tau, n_kv, schedule=sch, float32=np.float32)


def _q(direction: int, h: int = 4, d: int = 8, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    v = np.zeros((h, 1, d), np.float32)
    v[:, 0, direction % d] = 1.0
    if noise:
        v += np.random.default_rng(seed).normal(0, noise, v.shape).astype(np.float32)
    return v


def _engine_loop(policy, n_steps, cap, clears, queries=None):
    """Mirror of forward_chunk's flash-branch bookkeeping. `clears` = steps before which the
    engine cleared the working set (hot_window / new_chunk). Returns refresh steps."""
    cache, age, out = None, 0, []
    for t in range(n_steps):
        if t in clears:
            cache, age = None, 0
        q = queries[t] if queries is not None else None
        if policy(cache is None, age, cap, q):
            cache, age = "pack", 0
            out.append(t)
        age += 1
    return out


# ------------------------------------------------------------------------- FixedPolicy


def test_fixed_policy_matches_the_old_engine_rule_everywhere():
    pol = rp.FixedPolicy()
    for missing in (False, True):
        for cap in range(1, 34):
            for age in range(0, 70):
                assert pol.should_refresh(missing, age, cap, None) == (missing or age >= cap)


def test_fixed_policy_gives_the_same_refresh_steps_as_before_with_random_clears():
    rnd = random.Random(7)
    for _ in range(200):
        cap = rnd.choice([1, 2, 8, 16, 32])
        n = rnd.randint(1, 200)
        clears = {rnd.randrange(n) for _ in range(rnd.randint(0, 5))}
        old = _engine_loop(lambda m, a, c, q: m or a >= c, n, cap, clears)
        new = _engine_loop(rp.FixedPolicy().should_refresh, n, cap, clears)
        assert old == new


def test_engine_uses_the_policy_hook_and_defaults_to_fixed():
    src = (REPO_ROOT / "palimpsest" / "mlx_x0" / "engine.py").read_text(encoding="utf-8")
    assert "self._l4_cache_age >= ref_int" not in src
    assert src.count("self.refresh_policy.should_refresh(") == 1
    assert "self.refresh_policy: _refresh_policy.Policy = _refresh_policy.FixedPolicy()" in src


# ------------------------------------------------------------------------- DriftPolicy


def test_drift_refreshes_one_step_after_the_jump():
    pol = _drift_policy(tau=0.3)
    queries = [_q(0)] * 5 + [_q(3)] * 10  # topic jump at step 5 (cosine 0 -> drift 1)
    steps = _engine_loop(pol.should_refresh, 15, 100, set(), queries)
    assert steps == [0, 6]  # step 0: empty working set; jump seen at 5, acted on at 6
    assert pol.last_cause == "drift"


def test_drift_is_scheduled_when_computed_and_read_only_on_the_next_step():
    scheduled: list = []
    pol = _drift_policy(tau=0.5, scheduled=scheduled)
    real = pol.drift
    pol.drift = lambda q, ref: _Tracked(real(q, ref))
    _Tracked.reads = []
    pol.should_refresh(True, 0, 32, _q(0))             # refresh, no drift computed
    assert scheduled == [] and pol.last_drift is None
    pol.should_refresh(False, 1, 32, _q(0))            # computes + schedules drift(1), reads nothing
    assert len(scheduled) == 1 and _Tracked.reads == []
    pol.should_refresh(False, 2, 32, _q(0))            # reads drift(1), computes drift(2)
    assert _Tracked.reads == [scheduled[0]] and len(scheduled) == 2
    assert pol.last_drift == pytest.approx(0.0, abs=1e-5)


def test_drift_cap_and_missing_cache_and_no_drift_below_tau():
    pol = _drift_policy(tau=0.5)
    queries = [_q(0, noise=0.01, seed=t) for t in range(20)]
    assert _engine_loop(pol.should_refresh, 20, 4, set(), queries) == [0, 4, 8, 12, 16]
    assert pol.last_cause == "cap"
    pol2 = _drift_policy(tau=0.5)
    assert _engine_loop(pol2.should_refresh, 20, 100, {7}, queries) == [0, 7]  # cleared before step 7


def test_layer_drift_is_the_max_over_groups():
    pol = _drift_policy(tau=0.5, n_kv=2)
    ref = pol.group_mean(_q(0))
    q = _q(0)
    q[2:, 0, :] = 0.0
    q[2:, 0, 1] = 1.0  # group 1 (heads 2-3) turns 90 degrees, group 0 unchanged
    assert float(pol.drift(pol.group_mean(q), ref)) == pytest.approx(1.0, abs=1e-5)


def test_prefill_seed_resets_the_reference_and_drops_old_drift():
    pol = _drift_policy(tau=0.3)
    pol.should_refresh(True, 0, 64, _q(0))
    pol.should_refresh(False, 1, 64, _q(5))   # big drift pending
    # A query prefill chunk rebuilt the working set: age 0, cache present.
    assert pol.should_refresh(False, 0, 64, _q(5)) is False
    assert pol.last_drift is None
    assert pol.should_refresh(False, 1, 64, _q(5)) is False   # no pending drift any more
    assert pol.should_refresh(False, 2, 64, _q(5)) is False   # drift vs the new reference is 0


def test_drift_policy_rejects_bad_tau():
    with pytest.raises(ValueError):
        rp.DriftPolicy(float("nan"), 2)


# ------------------------------------------------------------------------- config / install


class _St:
    def __init__(self, n_kv=2):
        self.n_kv = n_kv


class _C:
    def __init__(self, li):
        self.layer_state = _St()
        self.layer_idx = li


def test_tau_config_per_layer_install_label_and_file(tmp_path):
    cfg = rp.TauConfig(0.2, {1: 0.05})
    caches = [_C(0), _C(1), object()]
    pols = rp.install(caches, "drift", cfg, schedule=lambda x: None, float32=np.float32)
    assert [p.tau for p in pols] == [0.2, 0.05]
    assert caches[1].layer_state.refresh_policy is pols[1]
    assert rp.TauConfig(0.2).label() == "0.2"
    assert cfg.label().startswith("per-layer:") and cfg.label() == rp.TauConfig(0.2, {1: 0.05}).label()
    assert cfg.label() != rp.TauConfig(0.2, {1: 0.06}).label()
    f = tmp_path / "tau.json"
    f.write_text(json.dumps(cfg.to_json()))
    back = rp.TauConfig.load(f)
    assert back.tau_for(1) == 0.05 and back.tau_for(9) == 0.2
    with pytest.raises(ValueError):
        rp.TauConfig.from_json({"per_layer": {}})
    with pytest.raises(ValueError):
        rp.install(caches, "nope")
    assert all(isinstance(p, rp.FixedPolicy) for p in rp.install(caches, "fixed"))


def test_default_tau_is_shared_by_harness_and_policy():
    assert bench.SweepConfig(mode="x", model="m", target_tokens=1, tasks=(), samples_per_task=1, ris=(1,)).tau == rp.DEFAULT_TAU
    assert bench.parse_args([]).tau == rp.DEFAULT_TAU


def test_recorder_takes_the_cause_from_the_policy():
    rec = RefreshRecorder(sync=lambda *a: None)
    st = type("S", (), {})()
    st.n_kv, st.l4_archives, st._l4_cache_pos_sets = 1, [], [set()]
    st._l4_cache = ("pack",)
    st.refresh_policy = _drift_policy()
    st.refresh_policy.last_cause = "drift"
    rec.bind([type("C", (), {"layer_state": st, "layer_idx": 0})()])
    rec.start_step(3)
    rec.refresh_begin(st, None)
    rec.refresh_end(st)
    st.refresh_policy = rp.FixedPolicy()
    st.refresh_policy.last_cause = "interval"
    rec.refresh_begin(st, None)
    rec.refresh_end(st)
    s = rec.summary(4)
    assert s["refresh_causes"] == {"drift": 1, "interval": 1}
    assert s["refresh_event_log"] == [[3, 0, "drift"], [3, 0, "interval"]]


# ------------------------------------------------------------------------- harness arms


def test_arms_paths_and_summary_keep_drift_apart_from_fixed(tmp_path):
    ns = bench.parse_args(["--drift-caps", "128", "32", "--ri", "32", "1"])
    cfg = bench.full_config(ns)
    arms = bench.plan_arms(cfg)
    assert [a.label for a in arms] == ["1", "32", "drift_c32", "drift_c128"]
    assert bench.arm_path(tmp_path, arms[1], "s") == bench.result_path(tmp_path, 32, "s")  # Phase 1 layout kept
    assert bench.arm_path(tmp_path, arms[2], "s").parent.name == "drift_c032"
    recs = [
        {"status": "ok", "refresh_interval": 32, "score": 0.5, "sample_idx": 0, "decode_tps": 9.0, "prefill_s": 1.0,
         "decode_step_s": [0.1], "refresh": {"refresh_wait_total_s": 0.0, "refresh_wait_mean_per_step_s": 0.0},
         "io": {"logical_bytes_read": 0, "physical_bytes_read_system": 0, "cache_verdict": "x"},
         "kl": {}, "memory": {"mx_peak_gib": 1.0, "rss_peak_gib": 1.0}},
    ]
    recs.append(dict(recs[0], policy="drift", tau="0.2", score=1.0, sample_idx=1))
    rows = bench.summarize_by_ri(recs)
    assert [(r["arm"], r["recall_mean"]) for r in rows] == [("32", 0.5), ("drift_c32", 1.0)]
    assert rows[1]["recall_mean_odd"] == 1.0 and rows[1]["recall_mean_even"] is None


def test_dry_run_includes_a_drift_arm_in_every_suite():
    rep = bench.run_dry(None)
    assert rep["dry_run_ok"], rep
    for suite in ("needle", "longgen", "longbench"):
        s = rep["suites"][suite]
        assert s["drift_results"] > 0 and s["drift_arm_ok"], (suite, s)


def test_drift_arms_run_on_longgen_and_longbench_with_the_same_items(tmp_path):
    for suite in ("longgen", "longbench"):
        cfg = bench.dry_config(suite)
        cfg.ris, cfg.drift_caps = (1, 8), (8, 32)
        out = tmp_path / suite
        rep = bench.run_sweep(bench.FakeBackend(cfg, out), cfg, out, lambda m: None)
        by_arm: dict = {}
        for r in rep["results"]:
            by_arm.setdefault(r["arm"], set()).add(r["sample_id"])
        assert set(by_arm) == {"1", "8", "drift_c8", "drift_c32"}
        assert len({frozenset(v) for v in by_arm.values()}) == 1  # every arm on the same items
        drift = [r for r in rep["results"] if r["policy"] == "drift"]
        assert all(r["grade"]["checks"] and r["kl"].get("kl_mean") is not None for r in drift)
        skey = bench.score_key(suite)
        rows = {row["arm"]: row for row in rep["summary_by_ri"]}
        assert rows["drift_c8"][skey] is not None and f"{skey}_even" in rows["drift_c8"]
        checks = {row["arm"] for row in rep["summary_by_check"]}
        assert {"1", "8", "drift_c8", "drift_c32", "stock_full_kv"} <= checks


def test_overhead_control_tau_1e9_refreshes_exactly_like_fixed(tmp_path):
    # the cto overhead-control smoke: --smoke --ri 1 8 --drift-caps 8 --tau 1e9
    cfg = bench.smoke_config(bench.parse_args(["--smoke", "--ri", "1", "8", "--drift-caps", "8", "--tau", "1e9"]),
                             "needle")
    tau = bench.tau_config(cfg)
    b = bench.FakeBackend(cfg, tmp_path)
    stream = [5] * 41  # teacher-forced, so both arms run the same 40 steps (the fake queries jump every 6)
    fixed = b.decode("s", 8, first_token=5, max_new_tokens=41, teacher_tokens=stream, policy="fixed")
    drift = b.decode("s", 8, first_token=5, max_new_tokens=41, teacher_tokens=stream, policy="drift", tau=tau)
    assert len(drift.step_s) == len(fixed.step_s) == 40
    assert drift.refresh["refresh_event_log"] == [
        [s, l, "cap" if c == "interval" else c] for s, l, c in fixed.refresh["refresh_event_log"]]
    assert "drift" not in drift.refresh["refresh_causes"] and drift.refresh["refresh_causes"]["cap"] > 0
    loose = b.decode("s", 8, first_token=5, max_new_tokens=41, teacher_tokens=stream, policy="drift",
                     tau=bench.tau_config(dataclasses.replace(cfg, tau=0.2)))
    assert loose.refresh["refresh_causes"].get("drift", 0) > 0  # the same queries do trip a normal tau


# ------------------------------------------------------------------------- cache deep copy


def test_policy_clone_is_fresh_and_keeps_settings():
    pol = _drift_policy(tau=0.07, n_kv=2)
    pol.should_refresh(True, 0, 8, _q(0))
    pol.should_refresh(False, 1, 8, _q(0))  # schedules a pending drift
    assert pol._ref is not None and pol._pending is not None
    c = pol.clone()
    assert c is not pol and isinstance(c, rp.DriftPolicy)
    assert (c.tau, c.n_kv, c.eps, c._schedule, c._f32) == (pol.tau, pol.n_kv, pol.eps, pol._schedule, pol._f32)
    assert c._ref is None and c._pending is None and c.last_drift is None and c.last_cause is None
    f = rp.FixedPolicy()
    assert isinstance(f.clone(), rp.FixedPolicy) and f.clone() is not f


def _gqa_deepcopy_fn():
    """HorizonGQACache.__deepcopy__ from horizonkv/gqa_cache.py, compiled on its own: the module
    imports MLX at the top, so on Linux the method runs against stub arrays and archives."""
    import ast
    import copy as _copy

    src = (REPO_ROOT / "horizonkv" / "gqa_cache.py").read_text(encoding="utf-8")
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "HorizonGQACache")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__deepcopy__")
    fn.returns = None
    fn.args.args[0].annotation = fn.args.args[1].annotation = None

    class HorizonGQACache:  # what the method instantiates via __new__
        pass

    ns = {"copy": _copy, "HorizonGQACache": HorizonGQACache, "_clone_l4_archive": lambda a: a,
          "mx": type("MX", (), {"contiguous": staticmethod(lambda x: x)})}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "gqa_cache.__deepcopy__", "exec"), ns)
    return ns["__deepcopy__"]


class _LayerState:
    def __init__(self, policy):
        for name in ("l4_archives", "ep_k", "ep_v", "ep_ks", "ep_vs", "ep_pos", "ep_score", "hh_k", "hh_v",
                     "hh_ks", "hh_vs", "hh_pos", "hh_score", "K_ep_g", "K_hh_g"):
            setattr(self, name, [])
        self._rng = random.Random(0)
        self._l4_cache = ("pack",)
        self.refresh_policy = policy

    def _clear_l4_cache(self):
        self._l4_cache = None


def test_gqa_cache_deepcopy_gives_each_clone_its_own_policy():
    deepcopy = _gqa_deepcopy_fn()
    pol = _drift_policy(tau=0.05)
    pol.should_refresh(True, 0, 8, _q(0))
    cache = type("Cache", (), {})()
    cache.n_q, cache.n_kv, cache.head_dim, cache.layer_idx, cache.cfg = 4, 2, 8, 3, None
    cache._io_error, cache._session_health = None, [None]
    cache.layer_state = _LayerState(pol)
    clones = [deepcopy(cache, {}) for _ in range(2)]
    p1, p2 = (c.layer_state.refresh_policy for c in clones)
    assert p1 is not pol and p2 is not pol and p1 is not p2
    assert p1.tau == p2.tau == 0.05 and p1._ref is None
    assert cache.layer_state.refresh_policy is pol and pol._ref is not None  # original untouched
    assert clones[0].layer_state._l4_cache is None
    # driving one clone's policy leaves the other's and the original's state alone
    p1.should_refresh(True, 0, 8, _q(3))
    assert p2._ref is None and np.allclose(pol._ref, pol.group_mean(_q(0)))
    cache.layer_state.refresh_policy = rp.FixedPolicy()
    fixed_clone = deepcopy(cache, {}).layer_state.refresh_policy
    assert isinstance(fixed_clone, rp.FixedPolicy) and fixed_clone is not cache.layer_state.refresh_policy


def test_bad_tau_file_fails_before_any_work(tmp_path):
    bad = tmp_path / "tau.json"
    bad.write_text("{}")
    cfg = bench.smoke_config(bench.parse_args(["--smoke", "--drift-caps", "8", "--tau-file", str(bad)]))
    b = bench.FakeBackend(cfg, tmp_path)
    with pytest.raises(ValueError):
        bench.run_sweep(b, cfg, tmp_path / "out", lambda m: None)
    assert not b.prefills


# ------------------------------------------------------------------------- tau replay


def _write_trace(root: Path, sid: str, idx: int, jump_layers: set[int], n_steps=40, n_layers=3, jump_every=10):
    """Synthetic RI=1 trace: in `jump_layers` the query turns and the block set changes every
    `jump_every` steps; elsewhere both stay put. Small query noise everywhere."""
    g, d = 2, 8
    rng = np.random.default_rng(idx)
    q = np.zeros((n_steps, n_layers, g, d), np.float16)
    blocks = {}
    for s in range(n_steps):
        for li in range(n_layers):
            topic = (s // jump_every) if li in jump_layers else 0
            v = np.zeros((g, d), np.float32)
            v[:, topic % d] = 1.0
            q[s, li] = v + rng.normal(0, 0.02, (g, d))
            base = 100 * topic
            blocks[(s, li)] = [list(range(base, base + 10)), list(range(base + 50, base + 60))]
    bench.write_queries(root / "traces" / sid / "ri001_queries.npz", q, np.arange(n_steps, dtype=np.int32),
                        np.arange(n_layers, dtype=np.int32))
    bench.write_block_ids(root / "traces" / sid / "ri001_block_ids.jsonl.gz", blocks)
    res = root / "results" / "ri001" / f"{sid}.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps({"sample_idx": idx, "status": "ok"}))


def test_replay_matches_the_live_policy_rule():
    tr = replay.SampleTrace("s", 1, list(range(30)), [0],
                            np.stack([_q(t // 10)[:, 0, :].reshape(2, 2, 8).mean(1)[None] for t in range(30)]),
                            {(t, 0): [{t // 10}] for t in range(30)})
    live = _engine_loop(_drift_policy(tau=0.3).should_refresh, 30, 128, set(), [_q(t // 10) for t in range(30)])
    st = replay.replay_layer(tr, 0, 0.3, 128, 0.8)
    assert st["refreshes"] == len(live) == 3 and st["causes"]["drift"] == 2
    assert st["stale_steps"] == 2  # the lag step after each jump keeps old blocks


def test_replay_picks_tau_per_layer_on_odd_samples_only(tmp_path):
    # Odd samples: layer 1 jumps. Even samples: layer 2 jumps (must not influence the choice).
    for idx in range(4):
        _write_trace(tmp_path, f"niah_multikey_2-L4096-s{idx}", idx, {1} if idx % 2 else {2})
    out = tmp_path / "tau.json"
    grid = ["0.001", "0.1", "0.5", "0.9", "1.2", "1.5"]
    assert replay.main(["--traces", str(tmp_path), "--out", str(out), "--cap", "128", "--max-stale", "0.1",
                        "--grid", *grid]) == 0
    rep = json.loads(out.read_text())
    assert rep["selection"]["tuned_on"] == ["niah_multikey_2-L4096-s1", "niah_multikey_2-L4096-s3"]
    taus = {int(k): v for k, v in rep["per_layer"].items()}
    # Layer 1 must fire on the jumps: the largest tau below the jump drift (~1) wins.
    # Layers 0 and 2 never go stale on odd samples, so they get the largest tau.
    assert taus[1] == 0.9 and taus[0] == 1.5 and taus[2] == 1.5
    assert rep["stats"]["1"]["tune"]["drift_refreshes"] == 2 * 3  # 3 jumps x 2 odd samples
    assert rep["stats"]["2"]["held_out"]["stale_share"] > 0.1     # visible in the report, not used
    cfg = rp.TauConfig.load(out)                                     # the bench can read it
    assert cfg.tau_for(1) == taus[1]


def test_replay_target_interval_global_and_split_errors(tmp_path):
    _write_trace(tmp_path, "smoke-s0", 0, {0, 1, 2})
    out = tmp_path / "t.json"
    with pytest.raises(SystemExit):
        replay.main(["--traces", str(tmp_path), "--out", str(out)])  # no odd samples
    assert replay.main(["--traces", str(tmp_path), "--out", str(out), "--split", "all", "--global",
                        "--target-interval", "10", "--cap", "128"]) == 0
    rep = json.loads(out.read_text())
    assert rep["per_layer"] == {} and rep["selection"]["mode"] == "global"
    assert rep["stats"]["0"]["tune"]["mean_refresh_interval"] == pytest.approx(10.0, abs=2.5)
    with pytest.raises(SystemExit):
        replay.main(["--traces", str(tmp_path / "missing"), "--out", str(out)])


def test_replay_warns_when_tau_is_low_enough_to_pass_the_time_budget(tmp_path, capsys):
    _write_trace(tmp_path, "smoke-s0", 0, {0, 1, 2})
    out = tmp_path / "t.json"
    # a tiny tau: query noise alone passes it, so every layer refreshes about every other step
    assert replay.main(["--traces", str(tmp_path), "--out", str(out), "--split", "all", "--grid", "0.0001"]) == 0
    rep = json.loads(out.read_text())
    assert rep["warnings"] and "rerun the same command" in rep["warnings"][0]
    assert "WARNING: low tau" in capsys.readouterr().out
    assert replay.main(["--traces", str(tmp_path), "--out", str(out), "--split", "all", "--grid", "1.5"]) == 0
    assert json.loads(out.read_text())["warnings"] == []
    assert "WARNING" not in capsys.readouterr().out
