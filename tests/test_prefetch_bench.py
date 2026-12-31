"""Linux-runnable tests for the prefetch baseline harness (MLX parts mocked).

Covers the opt-in refresh recorder, KL/top-1 maths, resume logic, output schema,
trace files, file-cache eviction helpers and the dry-run pipeline.
"""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from palimpsest.mlx_x0 import prefetch_probe
from palimpsest.mlx_x0.prefetch_probe import RefreshRecorder, gold_share

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_bench():
    spec = importlib.util.spec_from_file_location("hkv_prefetch_bench", REPO_ROOT / "scripts" / "hamon_prefetch_bench.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


bench = _load_bench()


# ----------------------------------------------------------------------------- recorder


class _Arch:
    def __init__(self, block: int = 16) -> None:
        self.total_bytes_read = 0
        self.box_block_size = block


class _State:
    def __init__(self, n_kv: int = 2) -> None:
        self.n_kv = n_kv
        self.l4_archives = [_Arch(), None][:n_kv] if n_kv == 2 else [_Arch() for _ in range(n_kv)]
        self._l4_cache = None
        self._l4_cache_pos_sets = [set() for _ in range(n_kv)]
        self.n_sink = 4
        self.ring_pos = np.arange(100, 110)
        self.med_pos = np.zeros(0, dtype=np.int32)
        self.ep_pos = [np.array([50, 51]), np.array([-1])]
        self.hh_pos = [np.zeros(0), np.zeros(0)]


class _Cache:
    def __init__(self, st: _State, li: int) -> None:
        self.layer_state = st
        self.layer_idx = li


def _fake_clock():
    t = [0.0]

    def clock() -> float:
        return t[0]

    return t, clock


def test_recorder_is_off_by_default_and_restored():
    assert prefetch_probe.active() is None
    rec = RefreshRecorder(sync=lambda *a: None)
    with prefetch_probe.recording(rec):
        assert prefetch_probe.active() is rec
    assert prefetch_probe.active() is None


def test_engine_hooks_are_guarded_and_only_in_refresh_branches():
    src = (REPO_ROOT / "palimpsest" / "mlx_x0" / "engine.py").read_text(encoding="utf-8")
    # Two read sites of the slot, each followed by an `is not None` guard before any call.
    assert len(re.findall(r"_probe\._ACTIVE", src)) == 2
    assert src.count("_rec.refresh_begin(") == 2 and src.count("_rec.refresh_end(") == 2
    assert src.count("if _rec is not None:") == 4
    flash = src.index("if self.refresh_policy.should_refresh(self._l4_cache is None, self._l4_cache_age, ref_int, q_raw):")
    assert src.index("_rec = _probe._ACTIVE", flash) - flash < 200


def test_recorder_records_wait_bytes_blocks_causes_and_queries():
    t, clock = _fake_clock()
    synced = []
    rec = RefreshRecorder(capture_block_ids=True, capture_queries=True, sync=lambda *a: synced.append(len(a)), clock=clock)
    st0, st1 = _State(), _State()
    assert rec.bind([_Cache(st0, 3), object(), _Cache(st1, 7)]) == 2

    # Outside a marked decode step nothing is recorded (e.g. prefill chunks).
    rec.refresh_begin(st0, "q", "q")
    rec.refresh_end(st0)
    assert rec.events == []

    rec.start_step(0)
    q = np.arange(4 * 1 * 3, dtype=np.float32).reshape(4, 1, 3)  # H=4, C=1, D=3, n_kv=2
    rec.refresh_begin(st0, q, q)
    t[0] += 0.25
    st0.l4_archives[0].total_bytes_read += 4096
    st0._l4_cache_pos_sets = [{0, 5, 16, 17, 40}, set()]
    rec.refresh_end(st0)
    rec.stop()

    st1._l4_cache = ("cached",)  # a live working set -> this refresh is the interval firing
    rec.start_step(1)
    rec.refresh_begin(st1, q, q)
    t[0] += 0.5
    rec.refresh_end(st1, positions=[np.array([32, 33]), None])
    rec.stop()

    assert synced == [2, 2]  # q_rot and q_raw synced before the clock starts
    e0, e1 = rec.events
    assert (e0["step"], e0["layer"], e0["bytes"], e0["cause"]) == (0, 3, 4096, "empty")
    assert e0["wait_s"] == pytest.approx(0.25)
    assert (e1["step"], e1["layer"], e1["cause"]) == (1, 7, "interval")
    assert rec.block_ids[(0, 3)] == [[0, 1, 2], []]
    assert rec.block_ids[(1, 7)] == [[2], []]
    qm = rec.queries[(0, 3)]
    assert qm.dtype == np.float16 and qm.shape == (2, 3)
    np.testing.assert_allclose(qm.astype(np.float32), q[:, 0, :].reshape(2, 2, 3).mean(axis=1), rtol=1e-3)

    s = rec.summary(3)
    assert s["refresh_wait_per_step_s"] == pytest.approx([0.25, 0.5, 0.0])
    assert s["refresh_wait_total_s"] == pytest.approx(0.75)
    assert s["logical_bytes_read"] == 4096
    assert s["refresh_steps"] == 2
    assert s["refreshes_per_layer"] == {"3": {"total": 1, "empty": 1}, "7": {"total": 1, "interval": 1}}
    assert s["refresh_causes"] == {"empty": 1, "interval": 1}
    arr, steps, layers = rec.query_array()
    assert arr.shape == (2, 2, 2, 3) and list(steps) == [0, 1] and list(layers) == [3, 7]
    assert np.isnan(arr[0, 1]).all() and np.isnan(arr[1, 0]).all()


def test_recorder_reads_engine_clear_cause_once():
    rec = RefreshRecorder(sync=lambda *a: None)
    st = _State()
    st._l4_clear_cause = "hot_window"
    rec.start_step(0)
    rec.refresh_begin(st, None)
    rec.refresh_end(st)
    rec.start_step(1)
    rec.refresh_begin(st, None, path="generic")
    rec.refresh_end(st)
    rec.start_step(2)
    rec.refresh_begin(st, None)
    rec.refresh_end(st)
    assert [e["cause"] for e in rec.events] == ["hot_window", "every_step", "empty"]


def test_gold_share_counts_hot_l2_and_cold():
    st = _State()
    # watch: 2 (sink), 105 (ring), 50 (L2 group 0 only), 900 (cold group 1 only), 7000 (nowhere)
    watch = np.array([2, 105, 50, 900, 7000])
    share = gold_share(st, watch, [None, np.array([900])])
    # group 0 holds {2, 105, 50} = 3/5; group 1 holds {2, 105, 900} = 3/5
    assert share == pytest.approx(0.6)
    rec = RefreshRecorder(watch_positions=[900, 2], sync=lambda *a: None)
    rec.start_step(0)
    rec.refresh_begin(st, None)
    st._l4_cache_pos_sets = [set(), {900}]
    rec.refresh_end(st)
    arr, steps, layers = rec.gold_array()
    assert arr.shape == (1, 1) and arr[0, 0] == pytest.approx((0.5 + 1.0) / 2)


# ----------------------------------------------------------------------------- maths


def test_kl_top1_identical_and_known_values():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(5, 11)).astype(np.float32)
    r = bench.kl_top1(ref, ref.copy())
    assert r["positions"] == 5 and r["kl_mean"] == pytest.approx(0.0, abs=1e-12) and r["top1_agree"] == 1.0

    p = np.array([[math.log(0.8), math.log(0.2)]])
    q = np.array([[math.log(0.5), math.log(0.5)]])
    expect = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
    r = bench.kl_top1(p + 3.0, q - 1.0)  # logit shifts must not matter
    assert r["kl_mean"] == pytest.approx(expect, rel=1e-9)
    assert r["top1_agree"] == 0.0 or r["top1_agree"] == 1.0
    r2 = bench.kl_top1(np.array([[2.0, 1.0], [0.0, 3.0]]), np.array([[1.0, 2.0], [0.0, 3.0]]))
    assert r2["top1_agree"] == 0.5 and r2["top1_per_pos"] == [False, True]
    # Different lengths compare the common prefix only
    assert bench.kl_top1(ref, ref[:3])["positions"] == 3
    with pytest.raises(ValueError):
        bench.kl_top1(ref, ref[:, :5])


def test_cache_verdict():
    assert bench.cache_verdict(100, None).startswith("unknown")
    assert bench.cache_verdict(0, 10) == "no cold reads"
    assert bench.cache_verdict(100, 90).startswith("ssd")
    assert bench.cache_verdict(100, 1).startswith("file cache")
    assert bench.cache_verdict(100, 30) == "mixed"


def test_needle_positions_with_char_encoder():
    text = "aaaa\nOne number is: 12345.\nbbbb\nOther is: 777.\n"
    enc = lambda s: list(s)  # one token per char  # noqa: E731
    pos = bench.needle_positions(text, ["12345", "777"], enc)
    l1 = text.index("One")
    l2 = text.index("Other")
    assert pos[0] == l1 and l1 + len("One number is: 12345.") - 1 in pos
    assert l2 in pos and text.index("bbbb") not in pos


# ----------------------------------------------------------------------------- files


def test_trace_files_roundtrip(tmp_path):
    p = tmp_path / "b.jsonl.gz"
    assert bench.write_block_ids(p, {(1, 0): [[3], []], (0, 2): [[1, 2], [9]]}) == 2
    lines = [json.loads(x) for x in gzip.open(p, "rt").read().splitlines()]
    assert lines[0] == {"step": 0, "layer": 2, "groups": [[1, 2], [9]]}
    q = tmp_path / "q.npz"
    bench.write_queries(q, np.zeros((2, 3, 8, 128), np.float16), np.array([0, 1]), np.array([0, 1, 2]))
    with np.load(q) as z:
        assert z["queries"].shape == (2, 3, 8, 128) and z["queries"].dtype == np.float16


@pytest.mark.parametrize("method", ["fadvise", "msync"])
def test_evict_file_cache_does_not_change_data(tmp_path, method):
    if method == "fadvise" and not hasattr(__import__("os"), "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    if method == "msync" and sys.platform == "win32":
        pytest.skip("msync is POSIX-only (the benchmark targets macOS)")
    f = tmp_path / "x.blk"
    data = bytes(range(256)) * 64
    f.write_bytes(data)
    (tmp_path / "empty").write_bytes(b"")
    assert bench.evict_file_cache([f, tmp_path / "empty", tmp_path / "missing"], method=method) == 1
    assert f.read_bytes() == data


# ----------------------------------------------------------------------------- sweep


def _cfg(**kw):
    ns = bench.parse_args(["--dry-run"])
    cfg = bench.smoke_config(ns)
    cfg.ris = (1, 8)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_full_and_smoke_defaults():
    full = bench.full_config(bench.parse_args([]))
    assert full.ris == (1, 8, 16, 32)
    assert full.model == bench.FULL_MODEL and full.target_tokens <= 131072 - 1024
    assert full.tasks == bench.NIAH_TASKS and full.stock_arm and full.time_budget_min == 175.0
    smoke = bench.smoke_config(bench.parse_args(["--smoke"]))
    assert smoke.ris == (1, 8) and smoke.model == bench.SMOKE_MODEL and smoke.target_tokens == 4096
    est_full = bench.estimate_runtime_s(full, bench.plan_samples(full))
    assert 30 * 60 < est_full < 175 * 60  # the default plan fits the 3 h target with margin
    assert bench.estimate_runtime_s(smoke, bench.plan_samples(smoke)) < 10 * 60
    assert bench.ordered_ris([32, 1, 8, 8]) == [1, 8, 32]


def test_sweep_outputs_schema_and_kl(tmp_path):
    cfg = _cfg()
    b = bench.FakeBackend(cfg, tmp_path)
    rep = bench.run_sweep(b, cfg, tmp_path, bench.Log(tmp_path / "bench.log"))
    assert rep["n_results"] == 4
    for r in rep["results"]:
        assert bench.validate_result(r) == []
        assert set(bench.RESULT_KEYS) <= set(r)
    r8 = [r for r in rep["results"] if r["refresh_interval"] == 8]
    assert all(r["kl"]["positions"] > 0 and r["kl"]["kl_mean"] > 0 for r in r8)
    assert all(0.0 <= r["kl"]["top1_agree"] <= 1.0 for r in r8)
    assert all(r["prefill_reused"] for r in r8)
    r1 = [r for r in rep["results"] if r["refresh_interval"] == 1]
    assert all(not r["prefill_reused"] for r in r1)
    assert all(r["trace"]["teacher_forced_matches_free_run"] == 1.0 for r in r1)
    assert all(r["gold_in_working_set"]["mean"] is not None for r in r1)
    with open(tmp_path / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert set(rows[0]) == set(bench.CSV_COLUMNS)
    assert sum(1 for x in rows if x["refresh_interval"] == "stock_full_kv") == 2
    with open(tmp_path / "summary_by_ri.csv", newline="") as f:
        by = list(csv.DictReader(f))
    assert [x["refresh_interval"] for x in by] == ["1", "8", "stock_full_kv"]
    # Sessions and reference logits are cleaned up once a sample is complete.
    assert sorted(b.released) == sorted({r["sample_id"] for r in rep["results"]})
    assert not list((tmp_path / "ref").glob("*.npz"))
    assert (tmp_path / "bench.log").read_text().count("Expected runtime") == 1


def test_resume_retries_only_failed_runs(tmp_path):
    cfg = _cfg()
    sids = [bench.sample_id(t, i, cfg.target_tokens) for t, i in bench.plan_samples(cfg)]
    b1 = bench.FakeBackend(cfg, tmp_path, fail_on={(sids[0], 8), (sids[1], "stock")})
    rep1 = bench.run_sweep(b1, cfg, tmp_path, lambda m: None)
    errors = [r for r in rep1["results"] if r["status"] != "ok"]
    assert [(r["sample_id"], r["refresh_interval"]) for r in errors] == [(sids[0], 8)]
    assert sids[0] not in b1.released and sids[1] not in b1.released  # incomplete -> session kept

    b2 = bench.FakeBackend(cfg, tmp_path)
    rep2 = bench.run_sweep(b2, cfg, tmp_path, lambda m: None)
    assert all(r["status"] == "ok" for r in rep2["results"])
    assert all(r["status"] == "ok" for r in rep2["stock_full_kv"])
    assert b2.prefills == []  # saved sessions reused, no second prefill
    redone = sorted((sid, ri) for sid, ri, tf in b2.decodes)
    # sample 0: RI=8 free run + teacher-forced; sample 1: only the stock arm
    assert redone == sorted([(sids[0], 8), (sids[0], 8), (sids[1], -1)])
    b3 = bench.FakeBackend(cfg, tmp_path)
    bench.run_sweep(b3, cfg, tmp_path, lambda m: None)
    assert b3.decodes == [] and b3.prefills == []


def test_reference_trace_failure_is_retried_without_redoing_timed_run(tmp_path):
    cfg = _cfg(samples_per_task=1, tasks=("niah_multikey_2",), stock_arm=False)
    sid = bench.sample_id("niah_multikey_2", 0, cfg.target_tokens)

    class TraceFails(bench.FakeBackend):
        def decode(self, *a, **kw):
            if kw.get("capture_traces"):
                raise RuntimeError("trace pass failed")
            return super().decode(*a, **kw)

    b1 = TraceFails(cfg, tmp_path)
    bench.run_sweep(b1, cfg, tmp_path, lambda m: None)
    rec1 = json.loads(bench.result_path(tmp_path, 1, sid).read_text())
    assert rec1["status"] == "ok" and rec1["trace"]["status"] == "pending"
    rec8 = json.loads(bench.result_path(tmp_path, 8, sid).read_text())
    assert rec8["status"] == "ok" and rec8["kl"].get("kl_mean") is None  # no reference, but timing/recall kept
    b2 = bench.FakeBackend(cfg, tmp_path)
    bench.run_sweep(b2, cfg, tmp_path, lambda m: None)
    assert [(s, ri, tf) for s, ri, tf in b2.decodes] == [(sid, 1, True)]
    assert json.loads(bench.result_path(tmp_path, 1, sid).read_text())["trace"]["status"] == "ok"


def test_time_budget_stops_between_samples(tmp_path):
    cfg = _cfg(time_budget_min=1.0)
    t = [0.0]

    class Slow(bench.FakeBackend):
        def prepare(self, sid, item):
            t[0] += 45.0
            return super().prepare(sid, item)

    rep = bench.run_sweep(Slow(cfg, tmp_path), cfg, tmp_path, lambda m: None, clock=lambda: t[0])
    assert rep["stopped_for_time_budget"] is True
    assert {r["sample_id"] for r in rep["results"]} == {bench.sample_id(*bench.plan_samples(cfg)[0], cfg.target_tokens)}


def test_dry_run_main(tmp_path, capsys):
    assert bench.main(["--dry-run", "--out", str(tmp_path / "dry")]) == 0
    printed = capsys.readouterr().out
    assert '"dry_run_ok": true' in printed
    rep = json.loads((tmp_path / "dry" / "needle" / "results.json").read_text())  # one subdirectory per suite
    assert rep["config"]["mode"] == "dry-run" and rep["config"]["suite"] == "needle"
    r1 = rep["results"][0]
    assert r1["refresh"]["refresh_read_total_s"] > 0 and r1["memory"]["mx_peak_over_base_gib"] == pytest.approx(0.5)


# ----------------------------------------------------------------------------- review round 1


def test_timed_recorder_skips_block_id_conversion(monkeypatch):
    """Timed runs (no block ids, nothing watched) must not convert position sets inside the step."""

    def boom(*a, **kw):
        raise AssertionError("block-id conversion ran in a timed run")

    monkeypatch.setattr(prefetch_probe, "_block_size", boom)
    monkeypatch.setattr(prefetch_probe, "_to_numpy", boom)
    rec = RefreshRecorder(sync=lambda *a: None)
    st = _State()
    rec.start_step(0)
    rec.refresh_begin(st, None)
    st._l4_cache_pos_sets = [{0, 5, 16, 17, 40}, {3}]
    rec.refresh_end(st)
    rec.start_step(1)
    rec.refresh_begin(st, None, path="generic")
    rec.refresh_end(st, positions=[np.array([1, 2, 3]), None])
    e0, e1 = rec.events
    assert (e0["n_tokens"], e0["n_blocks"]) == (6, None)
    assert (e1["n_tokens"], e1["n_blocks"]) == (3, None)
    assert rec.block_ids == {} and rec.gold_in_ws == {}
    s = rec.summary(2)
    assert s["mean_blocks_per_refresh"] is None and s["mean_cold_tokens_per_refresh"] == pytest.approx(4.5)


def test_trace_recorder_still_builds_block_ids_when_watching_only():
    rec = RefreshRecorder(watch_positions=[16], sync=lambda *a: None)
    st = _State()
    rec.start_step(0)
    rec.refresh_begin(st, None)
    st._l4_cache_pos_sets = [{16, 17, 40}, set()]
    rec.refresh_end(st)
    assert rec.events[0]["n_blocks"] == 2 and rec.block_ids == {}  # counted, not stored
    assert (0, rec.events[0]["layer"]) in rec.gold_in_ws


def test_recorder_splits_read_time_from_wait():
    t, clock = _fake_clock()
    rec = RefreshRecorder(sync=lambda *a: None, clock=clock)
    st = _State()
    st.l4_archives[0].total_read_ms = 100.0  # reads before the step are not counted
    rec.start_step(0)
    rec.refresh_begin(st, None)
    t[0] += 0.5
    st.l4_archives[0].total_read_ms += 300.0
    rec.refresh_end(st)
    rec.start_step(1)
    rec.refresh_begin(st, None)
    t[0] += 0.25
    st.l4_archives[0].total_read_ms += 50.0
    rec.refresh_end(st)
    assert [e["read_ms"] for e in rec.events] == pytest.approx([300.0, 50.0])
    s = rec.summary(2)
    assert s["refresh_read_total_s"] == pytest.approx(0.35)
    assert s["refresh_other_total_s"] == pytest.approx(0.75 - 0.35)


class _FakeMx:
    """Just enough of mlx.core for MLXBackend.decode, on numpy."""

    int32 = np.int32
    float32 = np.float32

    def __init__(self, calls: list, active: int, peak: int) -> None:
        self.calls, self.active, self.peak = calls, active, peak

    def array(self, x, dtype=None):
        return np.asarray(x, dtype=dtype)

    def argmax(self, x):
        return np.argmax(x)

    def eval(self, *a):
        return None

    def clear_cache(self):
        self.calls.append("clear")

    def get_active_memory(self):
        self.calls.append("active")
        return self.active

    def reset_peak_memory(self):
        self.calls.append("reset")

    def get_peak_memory(self):
        return self.peak


def _mlx_backend(tmp_path, calls, active, peak):
    from types import SimpleNamespace

    b = object.__new__(bench.MLXBackend)
    b.mx = _FakeMx(calls, active, peak)
    b.hkv = SimpleNamespace(load_session=lambda sdir, refresh_interval: calls.append("load") or [],
                            close_cache=lambda c: None)
    b.cfg = _cfg(evict_cache=False)
    b.out = tmp_path
    b.log = lambda m: None
    b.eos = set()
    b.model = lambda x, cache=None: np.eye(8, dtype=np.float32)[(int(np.asarray(x).reshape(-1)[0]) + 1) % 8][None, None, :]
    b.tokenizer = SimpleNamespace(decode=lambda toks, skip_special_tokens=True: " ".join(map(str, toks)))
    return b


def test_mlx_decode_reports_peak_over_base(tmp_path):
    gib = 2**30
    item = {"task": "niah_multikey_2", "sample_idx": 0, "target_tokens": 4096, "gold": ["3"]}
    pre = {"prompt_tokens": 4096, "prefill_s": 1.0}
    out = []
    # Sample 1: only the attached model is resident. Sample 2: the stock model copy is kept too.
    for active, peak in ((5 * gib, int(5.75 * gib)), (int(9.5 * gib), int(10.25 * gib))):
        calls: list = []
        dec = _mlx_backend(tmp_path, calls, active, peak).decode("s", 8, first_token=1, max_new_tokens=4)
        assert calls.index("active") < calls.index("reset") < calls.index("load")  # base taken before the session opens
        assert dec.mx_base_bytes == active and dec.tokens == [1, 2, 3, 4]
        rec = bench.build_result(sid="s", item=item, ri=8, pre=pre, dec=dec, score=1.0, kl=None, kl_note="",
                                 prefill_reused=True)
        assert bench.validate_result(rec) == []
        out.append(rec["memory"])
    assert out[0]["mx_peak_gib"] == pytest.approx(5.75) and out[1]["mx_peak_gib"] == pytest.approx(10.25)
    assert out[0]["mx_peak_over_base_gib"] == pytest.approx(0.75) == out[1]["mx_peak_over_base_gib"]
    assert out[1]["mx_base_gib"] == pytest.approx(9.5) and "stock_full_kv" in out[1]["note"]
    row = bench.csv_row(rec)
    assert row["mx_peak_over_base_gib"] == pytest.approx(0.75) and row["mx_base_gib"] == pytest.approx(9.5)


def test_decode_rates_drop_warmup_step():
    r = bench.decode_rates([1.0, 0.1, 0.1, 0.2])
    assert r["decode_tps"] == pytest.approx(3 / 0.4)
    assert r["decode_tps_median"] == pytest.approx(10.0)
    assert r["decode_tps_all_steps"] == pytest.approx(4 / 1.4)
    assert r["decode_warmup_steps_excluded"] == 1
    assert bench.decode_rates([0.5])["decode_tps"] == pytest.approx(2.0)  # one step: nothing dropped
    assert bench.decode_rates([])["decode_tps"] == 0.0


def _dec(logical: int, phys):
    return bench.DecodeOut(tokens=[1, 2, 3], step_s=[1.0, 0.1], logits=None, text="1 2 3",
                           refresh={"logical_bytes_read": logical, "refresh_wait_total_s": 0.1,
                                    "refresh_read_total_s": 0.05, "refresh_wait_per_step_s": [0.1, 0.0]},
                           block_ids=None, queries=None, gold=None, mx_peak_bytes=None, rss_peak_bytes=0,
                           io={"sys_read_bytes": phys, "proc_read_ops": 0}, evicted_files=0)


def test_cache_warning_when_reads_were_not_from_ssd():
    item = {"task": "niah_multikey_2", "sample_idx": 0, "target_tokens": 4096, "gold": ["3"]}
    pre = {"prompt_tokens": 4096, "prefill_s": 1.0}
    big = 100 * 2**20

    def result(logical, phys):
        return bench.build_result(sid="s", item=item, ri=8, pre=pre, dec=_dec(logical, phys), score=1.0, kl=None,
                                  kl_note="", prefill_reused=True)

    cached = result(big, 0)
    assert cached["io"]["cache_verdict"].startswith("file cache")
    assert cached["io"]["cache_warning"].startswith("WARNING:")
    assert result(big, None)["io"]["cache_warning"] is not None  # no OS counter: cannot prove SSD
    assert result(big, big)["io"]["cache_warning"] is None  # ssd verdict
    assert result(bench.CACHE_WARN_BYTES, 0)["io"]["cache_warning"] is None  # small reads: no noise
    assert bench.csv_row(cached)["cache_warning"].startswith("WARNING:")
    lines: list = []
    bench._log_result(lines.append, cached)
    assert len(lines) == 2 and "WARNING: cache_verdict" in lines[1]
    assert cached["decode_tps"] == pytest.approx(10.0)  # step 0 left out
