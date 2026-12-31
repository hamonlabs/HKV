"""scripts/hamon_mac_run_all.sh in --dry-run mode (no MLX): skip/resume, stop on a failed smoke
test, retries, the --no-stock fallback, the refusal of the founder's checkout and the tarball.

Most tests use HKV_DRY_STUB=1 (each step writes fake output instead of running the bench
scripts' own --dry-run) and HKV_DRY_FAIL to inject exit codes; one test runs the real dry-runs.
The script runs under /bin/bash, which is bash 3.2 on macOS.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "hamon_mac_run_all.sh"


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True).stdout.strip()


HEAD = _git("rev-parse", "HEAD") if shutil.which("git") else ""

pytestmark = [
    pytest.mark.skipif(sys.platform == "win32" or not Path("/bin/bash").exists(), reason="needs /bin/bash"),
    pytest.mark.skipif(len(HEAD) != 40, reason="needs a git checkout with a 40-hex HEAD"),
]

SUITE_STEPS = ["baseline-needle", "baseline-longgen", "baseline-longbench", "stage1-needle", "stage1-longgen",
               "stage1-longbench"]
ALL_STEPS = ["venv-baseline", "venv-stage1", "models", "baseline-smoke", "baseline-overhead", *SUITE_STEPS[:3],
             "stage1-smoke", "stage1-overhead-control", "stage1-tau", *SUITE_STEPS[3:]]


def run(tmp: Path, *, fail: str = "", stub: bool = True, root: Path | None = None, extra: tuple[str, ...] = (),
        home: Path | None = None, args: tuple[str, ...] | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HKV_")}
    env.update({
        "HOME": str(home or tmp / "home"),
        "HKV_BENCH_ROOT": str(root or tmp / "bench"),
        "HKV_REPO_URL": str(REPO_ROOT),
        "HKV_DRY_PYTHON": sys.executable,
        "HKV_DRY_FAIL": fail,
        "HKV_DRY_STUB": "1" if stub else "0",
        "HKV_CAFFEINATED": "1",  # never re-exec under caffeinate in tests
    })
    (home or tmp / "home").mkdir(parents=True, exist_ok=True)
    argv = list(args) if args is not None else ["--dry-run", "--stage1-sha", HEAD, "--baseline-sha", HEAD, *extra]
    return subprocess.run(["/bin/bash", str(SCRIPT), *argv], cwd=str(tmp), env=env, capture_output=True, text=True,
                          timeout=600)


def started(p: subprocess.CompletedProcess) -> list[str]:
    return [line.split("START ", 1)[1].split(" ")[0] for line in p.stdout.splitlines() if "] START " in line]


def summary(p: subprocess.CompletedProcess) -> dict[str, str]:
    lines = p.stdout.split("=== Summary", 1)[1].splitlines()[1:]
    out = {}
    for line in lines:
        parts = line.split("] ", 1)[-1].split()
        if len(parts) >= 2 and parts[0] in ("PASS", "FAIL", "SKIP", "WARN"):
            out[parts[1]] = parts[0]
    return out


def test_full_dry_run_then_rerun_skips_every_finished_step(tmp_path):
    p = run(tmp_path, stub=False)  # the bench scripts' own --dry-run for every bench step
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-2000:]
    assert started(p) == ["setup", *ALL_STEPS]
    s = summary(p)
    assert all(s[step] == "PASS" for step in ALL_STEPS + ["tarball"]), s
    assert "per-layer tau from the baseline traces" in p.stdout
    log = (tmp_path / "bench" / "run_all.log").read_text()
    assert "--drift-caps 32 128 --no-stock --tau-file" in log and "--tau 1e9" in log
    assert "Plan (minutes" in log and "total" in log

    again = run(tmp_path, stub=False)
    assert again.returncode == 0, again.stdout[-3000:]
    assert started(again) == ["setup"]  # setup (fetch, worktree check) always runs; every step skipped
    assert all(summary(again)[step] == "SKIP" for step in ALL_STEPS)


def test_tarball_has_every_out_dir_and_logs_but_no_scratch(tmp_path):
    p = run(tmp_path)
    assert p.returncode == 0, p.stdout[-3000:]
    tars = list((tmp_path / "bench").glob("hkv-results-*.tar.gz"))
    assert len(tars) == 1 and f"Results: {tars[0]}" in p.stdout
    with tarfile.open(tars[0]) as tf:
        names = tf.getnames()
    b, s = f"out/baseline-{HEAD[:12]}", f"out/stage1-{HEAD[:12]}"
    for d in ("smoke", "overhead", "needle", "longgen", "longbench"):
        assert f"{b}/{d}/results/ri001/s0.json" in names, d
    for d in ("smoke", "smoke-tau1e9", "needle", "longgen", "longbench"):
        assert f"{s}/{d}/results/ri001/s0.json" in names, d
    assert "run_all.log" in names and "logs/baseline-needle.log" in names
    bad = [n for n in names if any(f"/{x}/" in f"/{n}/" for x in ("sessions", "work", "ref", "models"))
           or "main-9e08461" in n or n.endswith(".tar.gz")]
    assert bad == []


def test_failed_baseline_smoke_stops_everything_and_a_rerun_resumes(tmp_path):
    p = run(tmp_path, fail="baseline-smoke:1")
    assert p.returncode == 1
    assert "STOPPED: the baseline smoke test failed" in p.stdout
    assert started(p)[-1] == "baseline-smoke"
    s = summary(p)
    assert s["baseline-smoke"] == "FAIL" and s["baseline-needle"] == "SKIP" and s["stage1-needle"] == "SKIP"
    assert list((tmp_path / "bench").glob("hkv-results-*.tar.gz"))  # the logs still come back

    again = run(tmp_path)
    assert again.returncode == 0, again.stdout[-3000:]
    assert started(again)[:2] == ["setup", "baseline-smoke"]  # venvs/models skipped, smoke redone
    assert "stage1-longbench" in started(again)


def test_failed_stage1_smoke_skips_only_stage1(tmp_path):
    p = run(tmp_path, fail="stage1-overhead-control:1")
    assert p.returncode == 2
    s = summary(p)
    assert all(s[x] == "PASS" for x in SUITE_STEPS[:3])
    assert s["stage1-smoke"] == "PASS" and s["stage1-overhead-control"] == "FAIL"
    assert all(s[x] == "SKIP" for x in ("stage1-tau", *SUITE_STEPS[3:]))
    assert "STOPPED stage 1" in p.stdout and s["tarball"] == "PASS"


def test_suite_exit_2_or_3_is_rerun_once_then_marked_fail(tmp_path):
    p = run(tmp_path, fail="baseline-longgen:3:1,baseline-needle:2")
    assert p.returncode == 2
    s = summary(p)
    assert s["baseline-longgen"] == "PASS"   # failed once (budget), the automatic rerun passed
    assert s["baseline-needle"] == "FAIL"    # failed twice: FAIL, and the script went on
    assert s["baseline-longbench"] == "PASS" and s["stage1-longbench"] == "PASS"
    assert p.stdout.count("[baseline-needle] attempt") == 2
    assert "[baseline-needle] attempt 3" not in p.stdout

    again = run(tmp_path)  # the failed suite has no done-marker: the next run reruns it
    assert started(again) == ["setup", "baseline-needle"]


def test_stock_oom_twice_retries_with_no_stock_and_flags_it(tmp_path):
    p = run(tmp_path, fail="baseline-needle:134:2,baseline-longgen:137:2")
    s = summary(p)
    assert s["baseline-needle"] == "PASS"
    assert "[baseline-needle] attempt 3:" in p.stdout
    line3 = next(x for x in p.stdout.splitlines() if "[baseline-needle] attempt 3:" in x)
    assert line3.rstrip(")").endswith("--no-stock")
    assert "NOTE: baseline-needle: stock_full_kv ran out of memory twice" in p.stdout
    assert s["baseline-longgen"] == "FAIL"  # a crash outside stock_full_kv gets no --no-stock retry
    assert "[baseline-longgen] attempt 3" not in p.stdout


@pytest.mark.parametrize("sub", ["Workspace/Projects/HKV/bench", "workspace/projects/hkv", "WORKSPACE/projects/HKV/x/y"])
def test_refuses_the_founders_checkout_case_insensitively(tmp_path, sub):
    home = tmp_path / "home"
    founder = home / "Workspace" / "Projects" / "HKV"
    founder.mkdir(parents=True)
    (founder / "stash.txt").write_text("x")
    p = run(tmp_path, home=home, root=home / sub)
    assert p.returncode == 1
    assert "refusing to run" in p.stderr and "founder" in p.stderr
    assert sorted(x.name for x in founder.iterdir()) == ["stash.txt"]  # nothing created inside


def test_refuses_a_root_that_resolves_into_the_checkout_through_a_symlink(tmp_path):
    home = tmp_path / "home"
    founder = home / "Workspace" / "Projects" / "HKV"
    founder.mkdir(parents=True)
    (home / "hamon-bench").symlink_to(founder)
    p = run(tmp_path, home=home, root=home / "hamon-bench")
    assert p.returncode == 1 and "refusing to run" in p.stderr
    assert list(founder.iterdir()) == []
    p2 = run(tmp_path, home=home, root=home / "hamon-bench" / ".." / "x")
    assert p2.returncode == 1 and "refusing to run" in p2.stderr


def test_arguments_are_checked(tmp_path):
    assert run(tmp_path, args=("--dry-run",)).returncode == 1
    assert run(tmp_path, args=("--dry-run", "--stage1-sha", "abc123")).returncode == 1
    p = run(tmp_path, args=("--help",))
    assert p.returncode == 0 and "--stage1-sha" in p.stdout
    assert not (tmp_path / "bench").exists()


def test_dirty_worktree_is_refused(tmp_path):
    assert run(tmp_path).returncode == 0
    wt = tmp_path / "bench" / "wt" / f"stage1-{HEAD[:12]}"
    (wt / "README.md").write_text("local edit\n")
    p = run(tmp_path)
    assert p.returncode == 1 and "has local changes" in p.stderr


def test_shellcheck_clean():
    sc = shutil.which("shellcheck")
    if sc is None:
        pytest.skip("shellcheck not installed")
    p = subprocess.run([sc, str(SCRIPT)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout
