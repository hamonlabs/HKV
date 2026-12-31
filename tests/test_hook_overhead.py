"""Linux tests for scripts/hamon_hook_overhead.py (main vs branch decode speed, no MLX)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("hkv_hook_overhead", REPO_ROOT / "scripts" / "hamon_hook_overhead.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ov = _load()


def _has_main_ref() -> bool:
    if shutil.which("git") is None:
        return False
    r = subprocess.run(["git", "cat-file", "-e", f"{ov.MAIN_REF}^{{commit}}"], cwd=str(REPO_ROOT),
                       capture_output=True)
    return r.returncode == 0


def test_plan_alternates_arms_and_puts_warmups_first():
    p = ov.plan(repeats=2, warmup_runs=1)
    assert p == [("main", 0, False), ("branch", 0, False), ("main", 1, True), ("branch", 1, True),
                 ("main", 2, True), ("branch", 2, True)]


def test_verdict_uses_noise_band():
    same = ov.verdict(ov.stats([50.0, 50.4, 49.6]), ov.stats([49.9, 50.3, 49.7]))
    assert same["verdict"] == "no measurable difference"
    slower = ov.verdict(ov.stats([50.0, 50.1, 49.9]), ov.stats([45.0, 45.1, 44.9]))
    assert slower["verdict"] == "branch slower" and slower["diff_pct"] == pytest.approx(-10.0)
    assert ov.verdict(ov.stats([]), ov.stats([1.0]))["verdict"] == "incomplete"


def test_run_compare_resumes_and_reports(tmp_path):
    calls = []

    def runner(arm, tree, path):
        calls.append(path.name)
        return ov.fake_runner(arm, tree, path)

    trees = {"main": tmp_path / "m", "branch": tmp_path / "b"}
    rep = ov.run_compare(tmp_path, trees, runner, repeats=3, warmup_runs=1, log=lambda m: None)
    assert len(calls) == 8 and rep["decode_tps"]["main"]["n"] == 3 == rep["decode_tps"]["branch"]["n"]
    assert rep["tokens_identical_across_runs"] and rep["verdict"] == "no measurable difference"
    assert (tmp_path / "overhead.csv").read_text().count("\n") == 7  # header + 6 counted runs
    calls.clear()
    ov.run_compare(tmp_path, trees, runner, repeats=3, warmup_runs=1, log=lambda m: None)
    assert calls == []  # finished runs are reused


@pytest.mark.skipif(not _has_main_ref(), reason="main commit not in this clone")
def test_dry_run_extracts_main_without_the_recorder(tmp_path, capsys):
    assert ov.main(["--dry-run", "--out", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run_ok"] is True
    tree = tmp_path / f"main-{ov.MAIN_REF}"
    assert (tree / "palimpsest" / "mlx_x0" / "engine.py").is_file()
    assert "_probe" not in (tree / "palimpsest" / "mlx_x0" / "engine.py").read_text(encoding="utf-8")
