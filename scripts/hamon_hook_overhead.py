#!/usr/bin/env python3
"""Speed check: does the opt-in refresh recorder cost anything when it is OFF?

Compares decode tokens/s of a pinned upstream `main` commit against this checkout
(recorder not installed), same model, prompt and settings. Each measurement is a
fresh process that imports HorizonKV from one source tree only; the two arms
alternate (main, branch, main, branch, ...) so slow drift on the machine hits both
equally. One warm-up process per arm (Metal kernel cache, native library build) is
not counted.

The main tree is extracted with `git archive <ref>` into `<out>/main-<ref>/`; this
checkout's virtualenv is reused (HorizonKV is imported from `--repo` first on
`sys.path`, and the child checks that it really came from there).

Outputs in `--out`: `runs/<arm>_<n>.json` (one per process, reused on rerun),
`overhead.json`, `overhead.csv`, `overhead.log`. Non-interactive; rerun the same
command to finish an interrupted check.

  python scripts/hamon_hook_overhead.py --model <path> --out <dir>      # Apple Silicon
  python scripts/hamon_hook_overhead.py --dry-run                       # Linux, no MLX
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REF = "9e08461"
ARMS = ("main", "branch")
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------------------
# Child: one measurement in a fresh process
# --------------------------------------------------------------------------------------


def child_measure(args: argparse.Namespace) -> dict[str, Any]:
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    import importlib.util

    import mlx.core as mx
    from mlx_lm import load

    import horizonkv

    src = Path(horizonkv.__file__).resolve()
    if repo not in src.parents:
        raise SystemExit(f"horizonkv was imported from {src}, not from {repo}")
    recorder = "absent (tree has no prefetch_probe)"
    if importlib.util.find_spec("palimpsest.mlx_x0.prefetch_probe") is not None:
        from palimpsest.mlx_x0 import prefetch_probe

        if prefetch_probe.active() is not None:
            raise SystemExit("a refresh recorder is installed; this check needs it off")
        recorder = "off (not installed)"

    model, tok = load(args.model)
    horizonkv.attach(model, nvme_dir=str(Path(args.work) / "attach"), hot_window=args.hot_window,
                     l2_slots=args.l2_slots, l4_frac=1.0, refresh_interval=args.ri,
                     cold_quant=args.cold_quant, value_residual=not args.no_value_residual)
    ids = prompt_ids(tok, args.target_tokens)
    caches = model.make_cache()
    try:
        t0 = time.perf_counter()
        logits = horizonkv.prefill(model, mx.array([ids], dtype=mx.int32), caches, mode="layerwise", q_chunk=args.q_chunk)
        mx.eval(logits)
        prefill_s = time.perf_counter() - t0
        token = int(mx.argmax(logits[0, -1, :]).item())
        tokens = [token]
        step_s: list[float] = []
        for _ in range(args.warmup_tokens + args.decode_tokens):
            t1 = time.perf_counter()
            out = model(mx.array([[tokens[-1]]], dtype=mx.int32), cache=caches)
            nxt = mx.argmax(out[0, -1, :])
            mx.eval(nxt)
            step_s.append(time.perf_counter() - t1)
            tokens.append(int(nxt.item()))  # greedy, EOS ignored: fixed step count per run
    finally:
        horizonkv.close_cache(caches)
    timed = step_s[args.warmup_tokens:]
    return {
        "schema_version": SCHEMA_VERSION,
        "horizonkv_file": str(src),
        "recorder": recorder,
        "prompt_tokens": len(ids),
        "prefill_s": prefill_s,
        "decode_tokens": len(timed),
        "decode_tps": len(timed) / sum(timed) if timed and sum(timed) > 0 else 0.0,
        "decode_step_s": timed,
        "tokens_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }


def prompt_ids(tok: Any, n: int) -> list[int]:
    """Deterministic filler text cut to exactly `n` tokens (same for both arms)."""
    unit = ("The archive lists shipments by date, port and weight. Each entry is checked twice before "
            "it is filed, and every correction is noted in the margin with the clerk's initials. ")
    text = unit
    while len(tok.encode(text)) < n:
        text += unit
    return list(tok.encode(text))[:n]


# --------------------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------------------


def extract_tree(ref: str, dest: Path, repo: Path = REPO_ROOT) -> Path:
    """`git archive <ref>` into `dest` (once). Returns `dest`."""
    marker = dest / ".hamon_tree_ref"
    if marker.is_file() and marker.read_text().strip() == ref:
        return dest
    data = subprocess.check_output(["git", "archive", "--format=tar", ref], cwd=str(repo))
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(dest, filter="data")
        else:  # pragma: no cover
            tf.extractall(dest)
    marker.write_text(ref + "\n")
    return dest


def plan(repeats: int, warmup_runs: int) -> list[tuple[str, int, bool]]:
    """Alternating order [(arm, index, counted)], warm-ups first."""
    out = []
    for i in range(warmup_runs):
        out += [(a, i, False) for a in ARMS]
    for i in range(warmup_runs, warmup_runs + repeats):
        out += [(a, i, True) for a in ARMS]
    return out


def stats(xs: Sequence[float]) -> dict[str, Any]:
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": None, "stdev": None, "min": None, "max": None}
    mean = sum(xs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "stdev": sd, "min": min(xs), "max": max(xs), "values": list(xs)}


def verdict(main: dict[str, Any], branch: dict[str, Any], min_pct: float = 1.0) -> dict[str, Any]:
    if not main["n"] or not branch["n"] or not main["mean"]:
        return {"diff_pct": None, "noise_pct": None, "verdict": "incomplete"}
    diff = (branch["mean"] - main["mean"]) / main["mean"] * 100.0
    se = math.sqrt(main["stdev"] ** 2 / main["n"] + branch["stdev"] ** 2 / branch["n"])
    noise = 2.0 * se / main["mean"] * 100.0  # ~95% band of the difference of means
    if abs(diff) <= max(noise, min_pct):
        v = "no measurable difference"
    else:
        v = "branch slower" if diff < 0 else "branch faster"
    return {"diff_pct": diff, "noise_pct": noise, "verdict": v,
            "rule": f"no measurable difference if |diff| <= max(2 x standard error, {min_pct}%)"}


Runner = Callable[[str, Path, Path], dict[str, Any]]


def run_compare(out: Path, trees: dict[str, Path], runner: Runner, *, repeats: int, warmup_runs: int,
                log: Callable[[str], None]) -> dict[str, Any]:
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    for arm, i, counted in plan(repeats, warmup_runs):
        path = runs_dir / f"{arm}_{i}.json"
        rec = None
        if path.is_file():
            try:
                rec = json.loads(path.read_text())
            except ValueError:
                rec = None
        if not (isinstance(rec, dict) and rec.get("schema_version") == SCHEMA_VERSION):
            log(f"{arm} run {i}{'' if counted else ' (warm-up)'} ...")
            rec = runner(arm, trees[arm], path)
            rec = {**rec, "arm": arm, "index": i, "counted": counted}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, indent=2))
            os.replace(tmp, path)
            log(f"{arm} run {i}: {rec['decode_tps']:.2f} tok/s, recorder {rec['recorder']}")
        if counted:
            results[arm].append(rec)
    s = {a: stats([r["decode_tps"] for r in results[a]]) for a in ARMS}
    shas = {r["tokens_sha256"] for a in ARMS for r in results[a]}
    report = {
        "benchmark": "hkv_hook_overhead",
        "schema_version": SCHEMA_VERSION,
        "trees": {a: str(p) for a, p in trees.items()},
        "decode_tps": s,
        **verdict(s["main"], s["branch"]),
        "tokens_identical_across_runs": len(shas) == 1,
        "recorder_branch": sorted({r["recorder"] for r in results["branch"]}),
    }
    (out / "overhead.json").write_text(json.dumps(report, indent=2))
    with open(out / "overhead.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "index", "decode_tps", "prefill_s", "prompt_tokens", "decode_tokens",
                                          "tokens_sha256", "recorder"])
        w.writeheader()
        for a in ARMS:
            for r in results[a]:
                w.writerow({k: r.get(k) for k in w.fieldnames})
    m, b = s["main"], s["branch"]
    log(f"main   {m['mean']:.3f} tok/s (sd {m['stdev']:.3f}, n {m['n']})" if m["n"] else "main: no runs")
    log(f"branch {b['mean']:.3f} tok/s (sd {b['stdev']:.3f}, n {b['n']})" if b["n"] else "branch: no runs")
    if report["diff_pct"] is not None:
        log(f"diff {report['diff_pct']:+.2f}% (noise band +/-{report['noise_pct']:.2f}%): {report['verdict']}; "
            f"tokens identical across runs: {report['tokens_identical_across_runs']}")
    return report


def subprocess_runner(args: argparse.Namespace, log: Callable[[str], None]) -> Runner:
    def run(arm: str, tree: Path, path: Path) -> dict[str, Any]:
        jout = path.with_suffix(".child.json")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--repo", str(tree), "--json-out", str(jout),
               "--model", args.model, "--work", str(Path(args.out) / "work" / arm),
               "--target-tokens", str(args.target_tokens), "--decode-tokens", str(args.decode_tokens),
               "--warmup-tokens", str(args.warmup_tokens), "--ri", str(args.ri), "--q-chunk", str(args.q_chunk),
               "--hot-window", str(args.hot_window), "--l2-slots", str(args.l2_slots), "--cold-quant", args.cold_quant]
        if args.no_value_residual:
            cmd.append("--no-value-residual")
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run(cmd, check=True, cwd=str(tree), env=env)
        rec = json.loads(jout.read_text())
        jout.unlink()
        return rec

    return run


def fake_runner(arm: str, tree: Path, path: Path) -> dict[str, Any]:
    """Dry-run stand-in: deterministic, slightly noisy numbers, identical tokens."""
    i = int(path.stem.split("_")[1])
    tps = 50.0 + (0.3 if i % 2 else -0.3)
    return {"schema_version": SCHEMA_VERSION, "horizonkv_file": str(tree / "horizonkv" / "__init__.py"),
            "recorder": "absent (tree has no prefetch_probe)" if arm == "main" else "off (not installed)",
            "prompt_tokens": 4096, "prefill_s": 1.0, "decode_tokens": 128, "decode_tps": tps,
            "decode_step_s": [1.0 / tps] * 4, "tokens_sha256": "same"}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Decode tokens/s: pinned main vs this checkout (recorder off).")
    ap.add_argument("--model", type=str, default=None, help="Model path (e.g. the smoke model).")
    ap.add_argument("--out", type=str, default=None, help="Output directory.")
    ap.add_argument("--main-ref", type=str, default=MAIN_REF, help=f"Commit to compare against (default {MAIN_REF}).")
    ap.add_argument("--repeats", type=int, default=5, help="Counted runs per arm (default 5).")
    ap.add_argument("--warmup-runs", type=int, default=1, help="Uncounted runs per arm first (default 1).")
    ap.add_argument("--target-tokens", type=int, default=4096, help="Prompt length (default 4096).")
    ap.add_argument("--decode-tokens", type=int, default=128, help="Timed decode steps per run (default 128).")
    ap.add_argument("--warmup-tokens", type=int, default=8, help="Untimed decode steps first (default 8).")
    ap.add_argument("--ri", type=int, default=1, help="refresh_interval (default 1: the hooked branch runs every step).")
    ap.add_argument("--q-chunk", type=int, default=512)
    ap.add_argument("--hot-window", type=int, default=512)
    ap.add_argument("--l2-slots", type=int, default=256)
    ap.add_argument("--cold-quant", choices=("int8", "wht4", "wht3"), default="wht4")
    ap.add_argument("--no-value-residual", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="No MLX: fake measurements, checks the pipeline.")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--repo", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--json-out", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--work", type=str, default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.child:
        rec = child_measure(args)
        Path(args.json_out).write_text(json.dumps(rec))
        return 0
    if args.dry_run:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="hkv_overhead_dry_") as tmp:
            out = Path(args.out) if args.out else Path(tmp)
            lines: list[str] = []
            trees = {"main": extract_tree(args.main_ref, out / f"main-{args.main_ref}"), "branch": REPO_ROOT}
            rep = run_compare(out, trees, fake_runner, repeats=args.repeats, warmup_runs=args.warmup_runs,
                              log=lines.append)
            ok = (rep["verdict"] == "no measurable difference" and rep["tokens_identical_across_runs"]
                  and (trees["main"] / "horizonkv" / "__init__.py").is_file()
                  and not (trees["main"] / "palimpsest" / "mlx_x0" / "prefetch_probe.py").exists())
            print(json.dumps({"dry_run_ok": ok, "verdict": rep["verdict"], "log": lines}, indent=2))
            return 0 if ok else 1
    if not args.model or not args.out:
        raise SystemExit("--model and --out are required (or use --dry-run)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "overhead.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    log(f"hook overhead check: main {args.main_ref} vs branch {head}; model {args.model}; "
        f"{args.target_tokens} prompt tokens, {args.decode_tokens} decode steps, RI {args.ri}, "
        f"{args.repeats} runs per arm (+{args.warmup_runs} warm-up)")
    trees = {"main": extract_tree(args.main_ref, out / f"main-{args.main_ref}"), "branch": REPO_ROOT}
    rep = run_compare(out, trees, subprocess_runner(args, log), repeats=args.repeats, warmup_runs=args.warmup_runs,
                      log=log)
    rep["branch_commit"] = head
    rep["main_ref"] = args.main_ref
    (out / "overhead.json").write_text(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
