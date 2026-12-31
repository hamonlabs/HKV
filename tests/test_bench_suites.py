"""Linux tests for the harness suites (needle / longgen / longbench), MLX mocked.

Covers suite selection and output layout, per-suite resume and hard stops, the longgen
document builder and graders (script 54), the LongBench v2 <=window filter and selection
(script 58 path), the smoke run covering all three suites, and the per-check summaries.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, file: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bench = _load("hkv_prefetch_bench", "hamon_prefetch_bench.py")
tasks = bench.tasks_mod()
b54 = tasks.bench54()


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _cfg(suite: str, **kw):
    cfg = bench.dry_config(suite)
    cfg.ris = (1, 8)
    cfg.drift_caps = ()  # dry_config adds a drift arm; these tests check the Phase 1 arms
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


# ----------------------------------------------------------------------------- suite selection


def test_suite_selection_and_layout(tmp_path):
    p = bench.parse_args
    assert bench.suites_to_run(p([])) == ["needle"]  # the existing full command is unchanged
    assert bench.suites_to_run(p(["--suite", "longgen"])) == ["longgen"]
    assert bench.suites_to_run(p(["--smoke"])) == ["needle", "longgen", "longbench"]
    assert bench.suites_to_run(p(["--smoke", "--suite", "longbench"])) == ["longbench"]
    assert bench.suite_out(tmp_path, "longgen", 1) == tmp_path
    assert bench.suite_out(tmp_path, "longgen", 3) == tmp_path / "longgen"
    assert bench.default_out("full", ["needle"]) == Path("bench_out/prefetch_full")
    assert bench.default_out("full", ["longbench"]) == Path("bench_out/prefetch_full_longbench")
    with pytest.raises(SystemExit):
        p(["--suite", "ruler"])


def test_needle_config_is_unchanged_by_suites():
    full = bench.full_config(bench.parse_args([]))
    assert full.suite == "needle" and full.n_items is None and full.max_new_tokens is None
    assert full.time_budget_min == 175.0 and full.tasks == bench.NIAH_TASKS and full.samples_per_task == 4
    assert bench.plan_samples(full) == [(t, i) for i in range(4) for t in bench.NIAH_TASKS]


def test_suite_defaults_eta_and_hard_stops():
    lg = bench.full_config(bench.parse_args(["--suite", "longgen"]), "longgen")
    assert (lg.n_items, lg.max_new_tokens, lg.time_budget_min) == (4, 512, 90.0)
    assert lg.tasks == ("code_gen", "multihop_correction") and lg.ris == (1, 8, 16, 32) and lg.stock_arm
    assert lg.target_tokens == bench.FULL_TARGET_TOKENS
    # odd/even convention: every task gets sample 0 (even) and sample 1 (odd)
    assert bench.plan_samples(lg) == [("code_gen", 0), ("multihop_correction", 0), ("code_gen", 1),
                                      ("multihop_correction", 1)]
    lb = bench.full_config(bench.parse_args(["--suite", "longbench"]), "longbench")
    assert (lb.n_items, lb.max_new_tokens, lb.time_budget_min, lb.longbench_min_tokens) == (8, 32, 60.0, 64000)
    assert lb.target_tokens == bench.FULL_TARGET_TOKENS  # the window filter: prompt <= 131072 - 2048

    est_lg = bench.estimate_runtime_s(lg, bench.plan_samples(lg)) / 60
    toks = {(tasks.LONGBENCH_TASK, i): 81000 for i in range(8)}  # mean of the real default selection
    est_lb = bench.estimate_runtime_s(lb, list(toks), toks) / 60
    assert 60 < est_lg < lg.time_budget_min and 30 < est_lb < lb.time_budget_min
    assert 100 < est_lg + est_lb < 125  # near the ~115 min sized for both new suites

    # Item counts and the hard stop are flags.
    a = bench.parse_args(["--suite", "longgen", "--longgen-items", "6", "--longgen-tasks", "cross_section_runbook",
                          "--time-budget-min", "30"])
    c = bench.full_config(a, "longgen")
    assert c.n_items == 6 and c.tasks == ("cross_section_runbook",) and c.time_budget_min == 30.0
    assert [i for _, i in bench.plan_samples(c)] == [0, 1, 2, 3, 4, 5]


def test_smoke_suite_configs_are_tiny():
    a = bench.parse_args(["--smoke"])
    lg, lb, nd = (bench.smoke_config(a, s) for s in ("longgen", "longbench", "needle"))
    assert lg.model == lb.model == nd.model == bench.SMOKE_MODEL
    assert (lg.n_items, lg.target_tokens, lg.max_new_tokens, lg.ris) == (1, 4096, 64, (1, 8))
    assert (lb.n_items, lb.target_tokens, lb.max_new_tokens, lb.longbench_min_tokens) == (1, 16384, 16, 0)
    assert nd.target_tokens == 4096 and nd.tasks == ("niah_multikey_2", "niah_multivalue")
    for cfg in (lg, lb):
        assert bench.estimate_runtime_s(cfg, [(cfg.tasks[0], 0)]) < 5 * 60


# ----------------------------------------------------------------------------- longgen builder + graders


def test_longgen_document_sample0_is_script54_and_others_shift():
    tok = bench.WordTokenizer()
    ref = b54.build_32k_document(tok, context_tokens=6000)
    d0 = tasks.build_longgen_document(tok, 6000, 0)
    assert d0["doc_ids"] == ref["doc_ids"] and d0["depth_shift"] == 0.0
    d1 = tasks.build_longgen_document(tok, 6000, 1)
    assert d1["doc_ids"] != d0["doc_ids"] and len(d1["doc_ids"]) == 6000
    assert d1["depth_shift"] == tasks.depth_shift(1) != 0.0
    for depth, tag, txt in b54.ANCHOR_SPECS:  # same planted facts, every anchor moved by the same shift
        pl = d1["placements"][tag]
        assert abs(pl["actual_depth"] - (depth + d1["depth_shift"])) < 0.02
        a = tok.encode(txt)
        assert d1["doc_ids"][pl["actual_start_token"]: pl["actual_end_token"]] == a
    assert all(abs(tasks.depth_shift(i)) <= 0.06 for i in range(50))
    with pytest.raises(ValueError):
        tasks.build_longgen_document(tok, 300, 0)


def test_longgen_item_exact_length_and_watch_positions():
    tok = bench.WordTokenizer()
    it = tasks.build_longgen_item(tok, "multihop_correction", 1, 5000, 512)
    assert len(it["prompt_ids"]) == 5000 and it["max_new_tokens"] == 512 and it["suite"] == "longgen"
    tail = tok.encode(f"\n\n{b54.TASK2_PROMPT}\n\nAnswer:\n")
    assert it["prompt_ids"][-len(tail):] == tail
    pl = it["placements"]
    want = set()
    for tag in ("policy_v1_18pct", "policy_dependent_rule_44pct", "policy_v2_erratum_76pct"):
        want |= set(range(pl[tag]["actual_start_token"], pl[tag]["actual_end_token"]))
    assert set(it["watch_positions"]) == want and len(it["depths"]) == 3
    with pytest.raises(ValueError):
        tasks.build_longgen_item(tok, "poetry", 0, 5000, 64)


def test_longgen_graders_gold_broken_and_names():
    for task, gold in (("code_gen", b54._GOLD_TASK1_OUTPUT), ("multihop_correction", b54._GOLD_TASK2_OUTPUT),
                       ("cross_section_runbook", b54._GOLD_TASK3_OUTPUT)):
        g = tasks.grade_longgen(task, gold, [1, 2, 3, 4, 5])
        assert g["score"] == 1.0 and all(g["checks"].values()) and len(g["checks"]) == 6
        assert set(g["health"]) == {"rep_4gram_ratio", "rep_8gram_ratio"}
    good = tasks.grade_longgen("code_gen", b54._GOLD_TASK1_OUTPUT)
    assert tuple(good["checks"]) == tasks.CODE_TESTS
    bad = tasks.grade_longgen("code_gen", "no code at all")
    assert tuple(bad["checks"]) == tasks.CODE_TESTS and not any(bad["checks"].values()) and bad["score"] == 0.0
    broken = tasks.grade_longgen("code_gen", b54._BROKEN_TASK1_OUTPUT)
    assert 0.0 <= broken["score"] < 1.0
    stale = tasks.grade_longgen("multihop_correction", b54._STALE_TASK2_OUTPUT)
    assert stale["checks"]["no_stale_as_active"] is False and stale["checks"]["active_retry_19"] is False
    assert stale["score"] < 1.0


def test_longbench_grader():
    assert tasks.grade_longbench("The correct answer is (B).", ["B"])["score"] == 1.0
    wrong = tasks.grade_longbench("The correct answer is (C)", ["B"])
    assert wrong["score"] == 0.0 and wrong["checks"] == {"correct": False, "answered": True}
    none = tasks.grade_longbench("I cannot tell", ["B"])
    assert none["checks"] == {"correct": False, "answered": False} and none["detail"]["extracted"] is None


# ----------------------------------------------------------------------------- LongBench filter + selection


def _raw(n_tok: dict[str, tuple[str, str, int]]):
    return [{"_id": k, "domain": d, "difficulty": diff, "context": "x" * (3 * t), "question": k,
             "choice_A": "a", "choice_B": "b", "choice_C": "c", "choice_D": "d", "answer": "A", "length": "short"}
            for k, (d, diff, t) in n_tok.items()]


def test_longbench_filter_keeps_only_prompts_that_fit():
    spec = {"in_max": ("D1", "easy", 129024), "over": ("D1", "hard", 129025), "short": ("D1", "hard", 10000),
            "mid": ("D2", "easy", 70000), "huge": ("D2", "hard", 400000)}
    raw = _raw(spec) + _raw({"dense": ("D2", "easy", 70000)})  # passes the char pre-filter ...
    real = {**{k: v[2] for k, v in spec.items()}, "dense": 63999}  # ... but has too few tokens
    seen: list = []
    count = lambda prompt: seen.append(k := prompt.split("question: ")[1].split("\n")[0]) or real[k]  # noqa: E731
    sel = tasks.select_longbench(raw, count, n_items=10, min_tokens=64000, max_tokens=129024)
    assert {s["_id"] for s in sel} == {"in_max", "mid"}  # 129025 / 63999 tokens dropped
    assert "huge" not in seen and "short" not in seen  # script 58's char pre-filter skips tokenizing them
    assert all(s["prompt_tokens"] <= 129024 for s in sel)
    assert [s["sample_idx"] for s in sel] == list(range(len(sel)))


def test_longbench_selection_stratifies_and_round_robins():
    spec = {f"{d}{k}": (d, diff, 70000 + i * 10 + k) for i, d in enumerate(("A", "B", "C"))
            for k, diff in enumerate(("easy", "hard", "easy", "hard"))}
    raw = _raw(spec)
    count = lambda prompt: spec[prompt.split("question: ")[1].split("\n")[0]][2]  # noqa: E731
    sel = tasks.select_longbench(raw, count, n_items=5, min_tokens=0, max_tokens=129024)
    assert [s["domain"] for s in sel] == ["A", "B", "C", "A", "B"]  # every domain before any repeats
    assert [s["difficulty"] for s in sel] == ["easy", "easy", "easy", "hard", "hard"]  # script 58's easy/hard interleave
    assert tasks.select_longbench(raw, count, n_items=0, min_tokens=0, max_tokens=129024) == []
    assert len(tasks.select_longbench(raw, count, n_items=99, min_tokens=0, max_tokens=129024)) == 12


def test_longbench_item_uses_script58_template():
    raw = _raw({"q1": ("D", "easy", 100)})[0] | {"answer": "c"}
    sel = {"_id": "q1", "domain": "D", "difficulty": "easy", "prompt_tokens": 100, "sample_idx": 3}
    it = tasks.longbench_item(raw, sel, target_tokens=129024, max_new_tokens=32)
    assert it["prompt"] == tasks.bench58().format_longbench_v2_prompt(raw) and it["gold"] == ["C"]
    assert it["sample_idx"] == 3 and it["suite"] == "longbench" and it["max_new_tokens"] == 32


def test_longbench_data_path_resolution_and_sha_warning(tmp_path):
    models = tmp_path / "models"
    (models / "llama").mkdir(parents=True)
    data = models / "longbench-v2" / "data.json"
    data.parent.mkdir()
    data.write_text(json.dumps(_raw({"q": ("D", "easy", 10)})))
    cfg = _cfg("longbench", model=str(models / "llama"), models_dir=None, longbench_data=None)
    assert bench.resolve_longbench_path(cfg) == data  # next to --model (what --fetch-models all writes)
    cfg2 = _cfg("longbench", model="org/remote", models_dir=str(models), longbench_data=None)
    assert bench.resolve_longbench_path(cfg2) == data
    cfg3 = _cfg("longbench", longbench_data=str(tmp_path / "x.json"))
    assert bench.resolve_longbench_path(cfg3) == tmp_path / "x.json"
    lines: list = []
    raw, src = bench.load_longbench(cfg, lines.append)
    assert raw[0]["_id"] == "q" and src["sha256_ok"] is False
    assert any(l.startswith("WARNING:") and "sha256" in l for l in lines)


# ----------------------------------------------------------------------------- sweeps per suite


def test_longgen_sweep_grades_per_item_and_check(tmp_path):
    cfg = _cfg("longgen")
    rep = bench.run_sweep(bench.FakeBackend(cfg, tmp_path), cfg, tmp_path, lambda m: None)
    assert rep["n_results"] == 4
    for r in rep["results"]:
        assert bench.validate_result(r) == [] and r["suite"] == "longgen"
        assert set(r["grade"]["checks"]) and 0.0 <= r["score"] <= 1.0
        assert r["refresh"]["refresh_steps"] > 0 and "decode_tps" in r and "cache_verdict" in r["io"]
    assert all(r["score"] == 1.0 and r["grade"]["checks"] for r in rep["stock_full_kv"])
    by = _rows(tmp_path / "summary_by_ri.csv")
    assert [x["refresh_interval"] for x in by] == ["1", "8", "stock_full_kv"]
    assert {"score_mean", "score_code_gen", "score_multihop_correction"} <= set(by[0]) and "recall_mean" not in by[0]
    assert float(by[-1]["score_mean"]) == 1.0
    chk = _rows(tmp_path / "summary_by_check.csv")
    assert {(x["arm"], x["task"], x["check"]) for x in chk} >= {("8", "code_gen", "t5_reconcile_integration"),
                                                                ("stock_full_kv", "multihop_correction", "multihop_backoff_cap_76"),
                                                                ("1", "code_gen", "score_mean")}
    s = _rows(tmp_path / "summary.csv")
    assert all(x["suite"] == "longgen" and x["grade_checks"] for x in s)
    assert {x["sample_idx"] for x in s} == {"0"}  # dry plan: one item per task at sample 0


def test_longbench_sweep_accuracy_and_selection_cache(tmp_path):
    cfg = _cfg("longbench")
    b1 = bench.FakeBackend(cfg, tmp_path)
    rep = bench.run_sweep(b1, cfg, tmp_path, lambda m: None)
    sel = json.loads((tmp_path / "longbench_selection.json").read_text())
    assert len(sel["items"]) == 4 and max(s["prompt_tokens"] for s in sel["items"]) <= cfg.target_tokens
    assert rep["n_results"] == 8 and all(r["longbench"]["domain"] for r in rep["results"])
    by = _rows(tmp_path / "summary_by_ri.csv")
    assert "accuracy" in by[0] and float(by[-1]["accuracy"]) == 1.0  # fake stock answers the gold letter
    assert all(x["refresh_interval"] != "stock_full_kv" or x["accuracy"] for x in by)
    # A rerun reuses the cached selection; other settings in the same --out are refused.
    b2 = bench.FakeBackend(cfg, tmp_path)
    bench.run_sweep(b2, cfg, tmp_path, lambda m: None)
    assert b2.prefills == [] and b2.decodes == []
    with pytest.raises(SystemExit, match="other settings"):
        bench.run_sweep(bench.FakeBackend(cfg, tmp_path), _cfg("longbench", n_items=2), tmp_path, lambda m: None)


def test_each_suite_resumes_in_its_own_dir(tmp_path):
    lg = _cfg("longgen")
    sids = [bench.sample_id(t, i, lg.target_tokens) for t, i in bench.plan_samples(lg)]
    b1 = bench.FakeBackend(lg, tmp_path / "lg", fail_on={(sids[1], 8)})
    rep1 = bench.run_sweep(b1, lg, tmp_path / "lg", lambda m: None)
    assert [(r["sample_id"], r["refresh_interval"]) for r in rep1["results"] if r["status"] != "ok"] == [(sids[1], 8)]
    assert bench.report_exit_code(rep1) == 2
    b2 = bench.FakeBackend(lg, tmp_path / "lg")
    rep2 = bench.run_sweep(b2, lg, tmp_path / "lg", lambda m: None)
    assert b2.prefills == [] and sorted({(s, ri) for s, ri, _ in b2.decodes}) == [(sids[1], 8)]
    assert bench.report_exit_code(rep2) == 0
    # A different suite never writes into another suite's directory.
    with pytest.raises(SystemExit, match="suite 'longgen'"):
        bench.run_sweep(bench.FakeBackend(_cfg("longbench"), tmp_path / "lg"), _cfg("longbench"), tmp_path / "lg",
                        lambda m: None)


def test_longgen_hard_stop_between_items(tmp_path):
    cfg = _cfg("longgen", time_budget_min=1.0)
    t = [0.0]

    class Slow(bench.FakeBackend):
        def prepare(self, sid, item):
            t[0] += 45.0
            return super().prepare(sid, item)

    rep = bench.run_sweep(Slow(cfg, tmp_path), cfg, tmp_path, lambda m: None, clock=lambda: t[0])
    assert rep["stopped_for_time_budget"] is True and bench.report_exit_code(rep) == 3
    assert len({r["sample_id"] for r in rep["results"]}) == 1


# ----------------------------------------------------------------------------- smoke: all three suites


def test_smoke_runs_all_three_suites_with_one_model_load(tmp_path, monkeypatch):
    made: list = []

    def factory(cfg, out, log):
        made.append(cfg.suite)
        return bench.FakeBackend(cfg, out)

    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **k: "abc123")
    args = bench.parse_args(["--smoke", "--out", str(tmp_path / "smoke")])
    assert bench.run_suites(args, [], factory) == 0
    assert made == ["needle"]  # later suites reuse the loaded backend
    for suite in bench.SUITES:
        d = tmp_path / "smoke" / suite
        by = _rows(d / "summary_by_ri.csv")
        assert [x["refresh_interval"] for x in by] == ["1", "8", "stock_full_kv"], suite
        assert json.loads((d / "manifest.json").read_text())["config"]["suite"] == suite
        assert "git abc123" in (d / "bench.log").read_text()
        assert (d / "summary_by_check.csv").exists() == (suite != "needle")
    lb = json.loads((tmp_path / "smoke" / "longbench" / "longbench_selection.json").read_text())
    assert len(lb["items"]) == 1 and lb["params"]["max_tokens"] == 16384
    lg = json.loads((tmp_path / "smoke" / "longgen" / "results.json").read_text())
    assert lg["results"][0]["prompt_tokens"] == 4096 and lg["results"][0]["task"] == "multihop_correction"


def test_smoke_failure_in_one_suite_does_not_stop_the_others(tmp_path, monkeypatch):
    class Broken(bench.FakeBackend):
        def plan(self, cfg, out, log):
            if cfg.suite == "longgen":
                raise RuntimeError("longgen builder broke")
            return super().plan(cfg, out, log)

    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **k: "abc123")
    args = bench.parse_args(["--smoke", "--out", str(tmp_path / "s")])
    assert bench.run_suites(args, [], lambda c, o, l: Broken(c, o)) == 2
    assert "suite FAILED" in (tmp_path / "s" / "longgen" / "bench.log").read_text()
    assert (tmp_path / "s" / "longbench" / "summary_by_ri.csv").exists()
    assert (tmp_path / "s" / "needle" / "summary_by_ri.csv").exists()


def test_single_suite_writes_to_out_directly(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **k: "abc123")
    args = bench.parse_args(["--smoke", "--suite", "longgen", "--out", str(tmp_path / "lg")])
    assert bench.run_suites(args, [], lambda c, o, l: bench.FakeBackend(c, o)) == 0
    assert (tmp_path / "lg" / "summary_by_check.csv").exists() and not (tmp_path / "lg" / "longgen").exists()


# ----------------------------------------------------------------------------- MLX backend prompt paths


def test_mlx_prompt_paths_without_mlx():
    calls: list = []
    b = object.__new__(bench.MLXBackend)
    b.tokenizer = SimpleNamespace(encode=lambda s, add_special_tokens=False: calls.append(s) or [5, 6, 7],
                                  chat_template=None)
    ids, watch, fmt = b._prompt({"suite": "longgen", "prompt_ids": [1, 2, 3], "watch_positions": [2]})
    assert (ids, watch, fmt) == ([1, 2, 3], [2], None) and calls == []  # pre-tokenized: no re-encode
    ids, watch, fmt = b._prompt({"suite": "longbench", "prompt": "Q?"})
    assert ids == [5, 6, 7] and watch == [] and "Q?" in fmt  # longbench: no needle positions
    ids, watch, fmt = b._prompt({"suite": "needle", "prompt": "N"})
    assert watch is None  # needle: positions found from the gold values, as before
    assert b.count_prompt_tokens("x") == 3


def test_mlx_use_refuses_different_attach_settings(tmp_path):
    b = object.__new__(bench.MLXBackend)
    b.cfg = bench.smoke_config(bench.parse_args(["--smoke"]), "needle")
    b.use(bench.smoke_config(bench.parse_args(["--smoke"]), "longgen"), tmp_path, print)
    assert b.cfg.suite == "longgen" and b.out == tmp_path
    with pytest.raises(ValueError):
        b.use(bench.smoke_config(bench.parse_args(["--smoke", "--hot-window", "64"]), "longbench"), tmp_path, print)


def test_dry_run_covers_every_suite(tmp_path):
    rep = bench.run_dry(tmp_path / "dry")
    assert rep["dry_run_ok"] is True and set(rep["suites"]) == set(bench.SUITES)
    assert rep["suites"]["longbench"]["longbench_fit"] and rep["suites"]["longgen"]["graded"]
