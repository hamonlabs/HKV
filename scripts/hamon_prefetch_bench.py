#!/usr/bin/env python3
"""Prefetch baseline harness: HorizonKV MLX decode at several `refresh_interval` values.

For each RULER needle-in-a-haystack sample (default 128K-class context) this script
prefills ONCE, saves the HorizonKV session, and then re-opens that session for every
refresh interval in `--ri` (default 1 8 16 32). Per (refresh_interval, sample) it
records:

  - decode tokens/s, per-step decode time, prefill time (shared by all intervals);
  - refresh wait (wall time blocked on cold-tier refresh / SSD reads), total and per step,
    via the opt-in `palimpsest.mlx_x0.prefetch_probe` recorder;
  - needle recall (RULER grader from scripts/58_bench_ruler_longbench_v2.py);
  - KL divergence and top-1 agreement vs the refresh_interval=1 run, teacher-forced on
    the RI=1 token stream so every position is compared on the same prefix;
  - peak MLX memory and peak process RSS;
  - cold-tier bytes: HorizonKV's logical counter plus OS physical read counters, with a
    verdict on whether reads bypassed the OS file cache.

At RI=1 it also writes the per-step, per-layer selected cold block ids (JSONL.gz) and
the mean pre-RoPE query per KV group (npz, fp16).

Unattended and resumable: one result file per (refresh_interval, sample) under
`<out>/results/`; finished ones are skipped on rerun. Outputs: `results.json`,
`summary.csv`, `summary_by_ri.csv`, `bench.log` in `--out`.

Modes:
  --smoke     tiny model, ~4K tokens, RI 1 and 8 (a few minutes): proves the setup.
  --dry-run   no MLX: runs the full pipeline against a fake backend (CI / Linux).
  --fetch-models  download the pinned model snapshots into --models-dir.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gzip
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zlib
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = 1

FULL_MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
FULL_MODEL_REVISION = "241a666dad6cb93c8ff213d39a7f34a36bf26db4"
SMOKE_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
SMOKE_MODEL_REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
MODEL_DIRS = {FULL_MODEL: "llama-3.1-8b-instruct-4bit", SMOKE_MODEL: "qwen2.5-0.5b-instruct-4bit"}

NIAH_TASKS = ("niah_multikey_2", "niah_multivalue", "niah_multiquery")
# Llama-3.1 native window is 131072 tokens; leave room for the chat template and the answer.
FULL_TARGET_TOKENS = 131072 - 2048

RESULT_KEYS = (
    "schema_version", "status", "sample_id", "task", "sample_idx", "refresh_interval",
    "prompt_tokens", "prefill_s", "prefill_reused", "gen_tokens", "decode_steps",
    "decode_tps", "decode_step_s", "prediction", "gold", "score",
    "refresh", "kl", "memory", "io",
)
CSV_COLUMNS = (
    "refresh_interval", "arm", "policy", "cap", "tau", "sample_id", "task", "status", "prompt_tokens", "score", "gen_tokens",
    "decode_tps", "prefill_s", "prefill_reused", "refresh_steps", "refresh_wait_total_s",
    "refresh_wait_mean_per_step_s", "refresh_wait_max_step_s", "logical_bytes_read",
    "physical_bytes_read_system", "physical_read_ops_process", "cache_verdict",
    "kl_mean", "kl_max", "top1_agree", "kl_positions", "mx_peak_gib", "rss_peak_gib",
    "decode_paths",
)


# --------------------------------------------------------------------------------------
# Reuse of script 58 (RULER builders + grader)
# --------------------------------------------------------------------------------------

_B58: Any = None


def bench58() -> Any:
    """Import scripts/58_bench_ruler_longbench_v2.py (its file name is not a valid module name)."""
    global _B58
    if _B58 is None:
        path = REPO_ROOT / "scripts" / "58_bench_ruler_longbench_v2.py"
        spec = importlib.util.spec_from_file_location("hkv_bench58", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _B58 = mod
    return _B58


# --------------------------------------------------------------------------------------
# Maths
# --------------------------------------------------------------------------------------


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))


def kl_top1(ref_logits: np.ndarray, test_logits: np.ndarray) -> dict[str, Any]:
    """Per-position KL(ref || test) and top-1 agreement over aligned logit rows (N, V)."""
    ref = np.asarray(ref_logits)
    test = np.asarray(test_logits)
    if ref.ndim != 2 or test.ndim != 2 or ref.shape[1] != test.shape[1]:
        raise ValueError(f"logit shapes do not align: {ref.shape} vs {test.shape}")
    n = min(ref.shape[0], test.shape[0])
    if n == 0:
        return {"positions": 0, "kl_mean": None, "kl_median": None, "kl_max": None,
                "top1_agree": None, "kl_per_pos": [], "top1_per_pos": []}
    lp = log_softmax(ref[:n])
    lq = log_softmax(test[:n])
    kl = np.sum(np.exp(lp) * (lp - lq), axis=-1)
    kl = np.maximum(kl, 0.0)  # clamp tiny negative round-off
    agree = np.argmax(ref[:n], axis=-1) == np.argmax(test[:n], axis=-1)
    return {
        "positions": int(n),
        "kl_mean": float(np.mean(kl)),
        "kl_median": float(np.median(kl)),
        "kl_max": float(np.max(kl)),
        "top1_agree": float(np.mean(agree)),
        "kl_per_pos": [float(v) for v in kl],
        "top1_per_pos": [bool(v) for v in agree],
    }


def cache_verdict(logical_bytes: int, physical_bytes: Optional[int]) -> str:
    """Classify whether cold-tier reads reached the SSD or were served by the OS file cache."""
    if physical_bytes is None:
        return "unknown (no OS disk counter)"
    if logical_bytes <= 0:
        return "no cold reads"
    ratio = physical_bytes / float(logical_bytes)
    if ratio >= 0.5:
        return "ssd (file cache bypassed)"
    if ratio < 0.1:
        return "file cache (reads were cached)"
    return "mixed"


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=2, sort_keys=False).encode("utf-8"))


def read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sample_id(task: str, idx: int, target_tokens: int) -> str:
    return f"{task}-L{int(target_tokens)}-s{int(idx)}"


def result_path(out: Path, ri: int, sid: str) -> Path:
    return out / "results" / f"ri{int(ri):03d}" / f"{sid}.json"


def arm_path(out: Path, arm: "Arm", sid: str) -> Path:
    return out / "results" / arm.key / f"{sid}.json"


def is_done(path: Path) -> bool:
    rec = read_json(path)
    return isinstance(rec, dict) and rec.get("status") == "ok" and rec.get("schema_version") == SCHEMA_VERSION


def validate_result(rec: dict[str, Any]) -> list[str]:
    """Return a list of schema problems (empty = valid)."""
    missing = [k for k in RESULT_KEYS if k not in rec]
    problems = [f"missing key: {k}" for k in missing]
    if not missing and rec["status"] == "ok":
        for k in ("refresh_wait_total_s", "refresh_wait_per_step_s", "logical_bytes_read"):
            if k not in rec["refresh"]:
                problems.append(f"missing refresh.{k}")
        for k in ("mx_peak_gib", "rss_peak_gib"):
            if k not in rec["memory"]:
                problems.append(f"missing memory.{k}")
        for k in ("logical_bytes_read", "physical_bytes_read_system", "cache_verdict"):
            if k not in rec["io"]:
                problems.append(f"missing io.{k}")
        if len(rec["decode_step_s"]) != rec["decode_steps"]:
            problems.append("decode_step_s length != decode_steps")
    return problems


def write_block_ids(path: Path, block_ids: dict[tuple[int, int], list[list[int]]]) -> int:
    """JSONL.gz, one line per (step, layer): {"step", "layer", "groups": [[block ids], ...]}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for (step, layer) in sorted(block_ids):
            f.write(json.dumps({"step": step, "layer": layer, "groups": block_ids[(step, layer)]}, separators=(",", ":")))
            f.write("\n")
            n += 1
    os.replace(tmp, path)
    return n


def write_queries(path: Path, arr: np.ndarray, steps: np.ndarray, layers: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, queries=arr, steps=steps, layers=layers)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# OS counters
# --------------------------------------------------------------------------------------


def _psutil() -> Any:
    try:
        import psutil  # type: ignore

        return psutil
    except Exception:
        return None


def io_snapshot() -> dict[str, Optional[int]]:
    """System-wide disk read bytes (psutil) and this process's block-input operations."""
    snap: dict[str, Optional[int]] = {"sys_read_bytes": None, "proc_read_ops": None}
    ps = _psutil()
    if ps is not None:
        try:
            c = ps.disk_io_counters(perdisk=False)
            if c is not None:
                snap["sys_read_bytes"] = int(c.read_bytes)
        except Exception:
            pass
    try:
        import resource

        snap["proc_read_ops"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_inblock)
    except Exception:
        pass
    return snap


def io_delta(a: dict[str, Optional[int]], b: dict[str, Optional[int]]) -> dict[str, Optional[int]]:
    return {k: (None if a.get(k) is None or b.get(k) is None else max(0, int(b[k]) - int(a[k]))) for k in a}


class RssPeak:
    """Background sampler of peak process RSS during a block (psutil; ru_maxrss fallback)."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        ps = _psutil()
        self._proc = ps.Process() if ps is not None else None

    def _rss(self) -> int:
        if self._proc is not None:
            try:
                return int(self._proc.memory_info().rss)
            except Exception:
                return 0
        try:
            import resource

            r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(r if sys.platform == "darwin" else r * 1024)
        except Exception:
            return 0

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._rss())
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "RssPeak":
        self.peak = self._rss()
        self._thread = threading.Thread(target=self._run, name="rss-peak", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.peak = max(self.peak, self._rss())


_MS_INVALIDATE = 0x2  # same value on macOS and Linux


def evict_file_cache(paths: Sequence[Path], method: Optional[str] = None) -> int:
    """Best-effort: drop cached pages of `paths` from the OS file cache. Returns files evicted.

    Linux: posix_fadvise(DONTNEED). macOS: msync(MS_INVALIDATE) on a shared mapping (the
    method vmtouch uses; no sudo). Data is never modified. Any failure is skipped.
    """
    if method is None:
        method = "fadvise" if (sys.platform.startswith("linux") and hasattr(os, "posix_fadvise")) else "msync"
    done = 0
    for p in paths:
        try:
            size = p.stat().st_size
            if size <= 0:
                continue
            if method == "fadvise":
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
                done += 1
            else:
                import ctypes
                import mmap

                libc = ctypes.CDLL(None, use_errno=True)
                libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                libc.msync.restype = ctypes.c_int
                fd = os.open(p, os.O_RDWR)
                try:
                    mm = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                    try:
                        buf = (ctypes.c_char * size).from_buffer(mm)
                        rc = libc.msync(ctypes.addressof(buf), size, _MS_INVALIDATE)
                        del buf
                    finally:
                        mm.close()
                finally:
                    os.close(fd)
                if rc == 0:
                    done += 1
        except Exception:
            continue
    return done


def needle_positions(
    formatted: str, gold: Sequence[str], encode: Callable[[str], Sequence[int]], max_hits_per_gold: int = 4
) -> list[int]:
    """Token positions of every prompt line that holds a gold value (the needle lines).

    Uses prefix token counts, so a boundary token can be off by one; diagnostic use only.
    """
    pos: set[int] = set()
    for g in gold:
        start, hits = 0, 0
        while hits < max_hits_per_gold:
            c = formatted.find(str(g), start)
            if c < 0:
                break
            ls = formatted.rfind("\n", 0, c) + 1
            le = formatted.find("\n", c)
            le = len(formatted) if le < 0 else le
            t0 = len(encode(formatted[:ls]))
            t1 = len(encode(formatted[:le]))
            pos.update(range(t0, max(t1, t0 + 1)))
            start, hits = c + len(str(g)), hits + 1
    return sorted(pos)


def dir_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()] if root.exists() else []


def dir_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in dir_files(root))


# --------------------------------------------------------------------------------------
# Configuration, plan, estimate
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class SweepConfig:
    mode: str
    model: str
    target_tokens: int
    tasks: tuple[str, ...]
    samples_per_task: int
    ris: tuple[int, ...]
    hot_window: int = 512
    l2_slots: int = 256
    cold_quant: str = "wht4"
    value_residual: bool = True
    q_chunk: int = 1024
    kl_max_tokens: int = 128
    max_new_tokens: Optional[int] = None  # None = per-task default from script 58
    time_budget_min: Optional[float] = None
    keep_sessions: bool = False
    evict_cache: bool = True
    stock_arm: bool = True  # plain MLX KV cache on the same prompts: recall reference
    # Drift-adaptive refresh arms (refresh_policy.DriftPolicy), one per cap; empty = Phase 1 sweep only.
    drift_caps: tuple[int, ...] = ()
    tau: float = 0.2                 # global tau when no tau file is given (refresh_policy.DEFAULT_TAU)
    tau_file: Optional[str] = None   # per-layer tau JSON from scripts/hamon_tau_replay.py
    est_stock_prefill_tps: float = 900.0
    est_stock_decode_tps: float = 15.0
    # Runtime model used only for the printed estimate (refined after each sample)
    est_prefill_tps: float = 700.0
    est_save_s: float = 40.0
    est_load_s: float = 5.0
    est_decode_tps: tuple[tuple[int, float], ...] = ((1, 3.0), (8, 6.0), (16, 8.0), (32, 9.0))


def ordered_ris(ris: Sequence[int]) -> list[int]:
    """Unique refresh intervals, RI=1 first (it is the KL reference), then ascending."""
    uniq = sorted({max(1, int(r)) for r in ris})
    return uniq


@dataclasses.dataclass(frozen=True)
class Arm:
    """One decode configuration run on every sample's saved session.

    `fixed`: today's rule at refresh_interval `interval` (Phase 1 arms; Phase 3 arm A).
    `drift`: DriftPolicy with `interval` as the cap (Phase 3 arms B = cap 32, C = cap 128).
    """

    policy: str
    interval: int

    @property
    def key(self) -> str:
        """Result folder name: `ri008` (same as Phase 1) or `drift_c032`."""
        return f"ri{self.interval:03d}" if self.policy == "fixed" else f"drift_c{self.interval:03d}"

    @property
    def label(self) -> str:
        """Summary label: `8` for fixed arms (as in Phase 1), `drift_c32` for drift arms."""
        return str(self.interval) if self.policy == "fixed" else f"drift_c{self.interval}"


def plan_arms(cfg: "SweepConfig") -> list[Arm]:
    """Fixed RIs (RI=1 first: it is the KL reference), then drift caps ascending."""
    return ([Arm("fixed", ri) for ri in ordered_ris(cfg.ris)]
            + [Arm("drift", c) for c in sorted({max(1, int(c)) for c in cfg.drift_caps})])


def tau_config(cfg: "SweepConfig") -> Any:
    from palimpsest.mlx_x0.refresh_policy import TauConfig

    return TauConfig.load(cfg.tau_file) if cfg.tau_file else TauConfig(cfg.tau, source="--tau")


def arm_of(rec: dict[str, Any]) -> Arm:
    return Arm(str(rec.get("policy") or "fixed"), int(rec.get("refresh_interval", 0)))


def policy_layers(caches: Sequence[Any]) -> list[int]:
    """Model layer index of every cache that has a layer_state (same order as refresh_policy.install)."""
    return [int(getattr(c, "layer_idx", i)) for i, c in enumerate(caches) if getattr(c, "layer_state", None) is not None]


def drift_summary(rows: Sequence[Sequence[Optional[float]]], layers: Sequence[int],
                  taus: Sequence[Optional[float]]) -> dict[str, Any]:
    """Drift per decode step per layer, as read by the policy on that step (drift of the previous
    step's query, lagged by design). None = not measured (refresh or seed on the previous step)."""
    per_step = [[None if v is None else round(float(v), 5) for v in r] for r in rows]
    cols = list(zip(*per_step)) if per_step else [() for _ in layers]
    per_layer_max = {}
    for li, col in zip(layers, cols):
        vals = [v for v in col if v is not None]
        per_layer_max[str(li)] = max(vals) if vals else None
    return {
        "layers": [int(li) for li in layers],
        "tau_per_layer": [None if t is None else float(t) for t in taus],
        "per_step": per_step,
        "max_per_layer": per_layer_max,
        "definition": "drift = max over KV groups of 1 - cosine(mean pre-RoPE query, value at the last refresh); "
                      "row t is the value the policy read at decode step t (computed on step t-1)",
    }


def plan_samples(cfg: SweepConfig) -> list[tuple[str, int]]:
    """Interleave tasks so a partial run still covers every task."""
    return [(t, i) for i in range(cfg.samples_per_task) for t in cfg.tasks]


def task_max_new_tokens(task: str, cfg: SweepConfig) -> int:
    if cfg.max_new_tokens is not None:
        return int(cfg.max_new_tokens)
    return int(bench58().build_ruler_item(task, target_tokens=512, sample_idx=0, tokenizer=None)["max_new_tokens"])


def _decode_tps_for(cfg: SweepConfig, ri: int) -> float:
    table = sorted(cfg.est_decode_tps)
    best = table[0][1]
    for r, tps in table:
        if r <= ri:
            best = tps
    return best


def estimate_sample_s(cfg: SweepConfig, task: str) -> float:
    """Pessimistic seconds for one sample: prefill + save + every RI (full answer length)."""
    gen = task_max_new_tokens(task, cfg)
    kl_n = min(gen, cfg.kl_max_tokens)
    total = cfg.target_tokens / cfg.est_prefill_tps + cfg.est_save_s
    for ri in ordered_ris(cfg.ris):
        total += cfg.est_load_s + gen / _decode_tps_for(cfg, ri)
        if ri == 1:  # untimed trace pass (teacher-forced, with capture)
            total += cfg.est_load_s + 1.3 * gen / _decode_tps_for(cfg, 1)
        elif 1 in cfg.ris:
            total += cfg.est_load_s + kl_n / _decode_tps_for(cfg, ri)
    for cap in cfg.drift_caps:  # drift arms refresh at least as often as fixed RI=cap
        total += cfg.est_load_s + gen / _decode_tps_for(cfg, cap)
        if 1 in cfg.ris:
            total += cfg.est_load_s + kl_n / _decode_tps_for(cfg, cap)
    if cfg.stock_arm:
        total += cfg.target_tokens / cfg.est_stock_prefill_tps + gen / cfg.est_stock_decode_tps
    return total


def estimate_runtime_s(cfg: SweepConfig, todo: Sequence[tuple[str, int]]) -> float:
    return float(sum(estimate_sample_s(cfg, t) for t, _ in todo)) + 60.0  # + model load


def full_config(args: argparse.Namespace) -> SweepConfig:
    return SweepConfig(
        mode="full",
        model=args.model or FULL_MODEL,
        target_tokens=args.target_tokens or FULL_TARGET_TOKENS,
        tasks=tuple(args.tasks or NIAH_TASKS),
        samples_per_task=args.samples_per_task if args.samples_per_task is not None else 4,
        ris=tuple(ordered_ris(args.ri or (1, 8, 16, 32))),
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        cold_quant=args.cold_quant,
        value_residual=not args.no_value_residual,
        kl_max_tokens=args.kl_max_tokens,
        max_new_tokens=args.max_new_tokens,
        time_budget_min=args.time_budget_min if args.time_budget_min is not None else 175.0,
        keep_sessions=args.keep_sessions,
        evict_cache=not args.no_evict,
        stock_arm=not args.no_stock,
        drift_caps=tuple(args.drift_caps or ()),
        tau=args.tau,
        tau_file=args.tau_file,
    )


def smoke_config(args: argparse.Namespace) -> SweepConfig:
    return SweepConfig(
        mode="smoke",
        model=args.model or SMOKE_MODEL,
        target_tokens=args.target_tokens or 4096,
        tasks=tuple(args.tasks or ("niah_multikey_2", "niah_multivalue")),
        samples_per_task=args.samples_per_task if args.samples_per_task is not None else 1,
        ris=tuple(ordered_ris(args.ri or (1, 8))),
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        cold_quant=args.cold_quant,
        value_residual=not args.no_value_residual,
        kl_max_tokens=min(args.kl_max_tokens, 32),
        max_new_tokens=args.max_new_tokens,
        time_budget_min=args.time_budget_min,
        keep_sessions=args.keep_sessions,
        evict_cache=not args.no_evict,
        stock_arm=not args.no_stock,
        drift_caps=tuple(args.drift_caps or ()),
        tau=args.tau,
        tau_file=args.tau_file,
        est_stock_prefill_tps=8000.0,
        est_stock_decode_tps=60.0,
        est_prefill_tps=4000.0,
        est_save_s=2.0,
        est_load_s=1.0,
        est_decode_tps=((1, 20.0), (8, 40.0)),
    )


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------


class Log:
    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


# --------------------------------------------------------------------------------------
# Backend interface
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class DecodeOut:
    tokens: list[int]                       # first token (from prefill) + generated tokens
    step_s: list[float]                     # wall time per decode forward
    logits: Optional[np.ndarray]            # (steps, V) float32 when captured
    text: str
    refresh: dict[str, Any]                 # RefreshRecorder.summary()
    block_ids: Optional[dict[tuple[int, int], list[list[int]]]]
    queries: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]
    gold: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]  # RefreshRecorder.gold_array()
    mx_peak_bytes: Optional[int]
    rss_peak_bytes: int
    io: dict[str, Optional[int]]            # io_delta()
    evicted_files: int
    # Drift arms: per decode step, per layer, the drift the policy read on that step
    # (drift of the previous step's query; None = not measured on that step).
    drift: Optional[dict[str, Any]] = None


class Backend:
    """What the sweep needs from a model runtime (real: MLXBackend; tests: FakeBackend)."""

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError

    def build_item(self, task: str, idx: int) -> dict[str, Any]:
        raise NotImplementedError

    def prepare(self, sid: str, item: dict[str, Any]) -> dict[str, Any]:
        """Prefill + save the session once (or reuse a saved one). Returns prefill info."""
        raise NotImplementedError

    def decode(
        self,
        sid: str,
        ri: int,
        *,
        first_token: int,
        max_new_tokens: int,
        teacher_tokens: Optional[Sequence[int]] = None,
        capture_logits: bool = False,
        record: bool = True,
        capture_traces: bool = False,
        watch_positions: Optional[Sequence[int]] = None,
        policy: str = "fixed",
        tau: Any = None,
    ) -> DecodeOut:
        """Re-open the saved session at `ri` and decode greedily (or teacher-forced).

        `policy="drift"` installs a DriftPolicy per layer (tau from the TauConfig `tau`) with
        `ri` as the cap; `"fixed"` leaves the engine's default FixedPolicy in place."""
        raise NotImplementedError

    def stock(self, sid: str, item: dict[str, Any], *, max_new_tokens: int) -> dict[str, Any]:
        """Plain MLX KV cache (no HKV offload) on the same prompt: recall reference."""
        raise NotImplementedError

    def release(self, sid: str) -> None:
        raise NotImplementedError


# --------------------------------------------------------------------------------------
# Sweep runner (backend-agnostic)
# --------------------------------------------------------------------------------------


def _ref_path(out: Path, sid: str) -> Path:
    return out / "ref" / f"{sid}.npz"


def _save_ref(out: Path, sid: str, tokens: Sequence[int], logits: np.ndarray, kl_max: int) -> None:
    p = _ref_path(out, sid)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}.npz")
    n = min(int(logits.shape[0]), int(kl_max))
    np.savez(tmp, tokens=np.asarray(list(tokens)[: n + 1], dtype=np.int64), logits=np.asarray(logits[:n], dtype=np.float32))
    os.replace(tmp, p)


def _load_ref(out: Path, sid: str) -> Optional[tuple[list[int], np.ndarray]]:
    p = _ref_path(out, sid)
    if not p.exists():
        return None
    try:
        with np.load(p) as z:
            return [int(t) for t in z["tokens"]], np.array(z["logits"], dtype=np.float32)
    except Exception:
        return None


def build_result(
    *,
    sid: str,
    item: dict[str, Any],
    ri: int,
    pre: dict[str, Any],
    dec: DecodeOut,
    score: float,
    kl: Optional[dict[str, Any]],
    kl_note: str,
    prefill_reused: bool,
    arm: Optional["Arm"] = None,
    tau: Any = None,
) -> dict[str, Any]:
    steps = len(dec.step_s)
    dec_time = float(sum(dec.step_s))
    logical = int(dec.refresh.get("logical_bytes_read", 0))
    phys = dec.io.get("sys_read_bytes")
    arm = arm or Arm("fixed", int(ri))
    drift_arm = arm.policy == "drift"
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "sample_id": sid,
        "task": item["task"],
        "sample_idx": int(item["sample_idx"]),
        "refresh_interval": int(ri),
        "arm": arm.label,
        "policy": arm.policy,
        "cap": int(ri),  # fixed: the interval itself; drift: the cap (refresh at least this often)
        "tau": (tau.label() if tau is not None else None) if drift_arm else None,
        "tau_config": (tau.to_json() | {"source": tau.source} if tau is not None else None) if drift_arm else None,
        "drift": dec.drift if drift_arm else None,
        "target_tokens": int(item["target_tokens"]),
        "depths": item.get("depths", []),
        "prompt_tokens": int(pre["prompt_tokens"]),
        "prefill_s": float(pre["prefill_s"]),
        "prefill_reused": bool(prefill_reused),
        "session_bytes": pre.get("session_bytes"),
        "gen_tokens": len(dec.tokens),
        "tokens": [int(t) for t in dec.tokens],
        "decode_steps": steps,
        "decode_tps": (steps / dec_time) if dec_time > 0 else 0.0,
        "decode_step_s": [float(s) for s in dec.step_s],
        "prediction": dec.text,
        "gold": list(item["gold"]),
        "score": float(score),
        "refresh": dec.refresh,
        "kl": {"vs_refresh_interval": 1, "note": kl_note, **(kl or {})},
        "memory": {
            "mx_peak_gib": None if dec.mx_peak_bytes is None else dec.mx_peak_bytes / 2**30,
            "rss_peak_gib": dec.rss_peak_bytes / 2**30,
            "prefill_mx_peak_gib": pre.get("mx_peak_gib"),
            "prefill_rss_peak_gib": pre.get("rss_peak_gib"),
        },
        "io": {
            "logical_bytes_read": logical,
            "physical_bytes_read_system": phys,
            "physical_read_ops_process": dec.io.get("proc_read_ops"),
            "cache_verdict": cache_verdict(logical, phys),
            "f_nocache": sys.platform == "darwin",
            "evicted_files_before_run": dec.evicted_files,
            "note": "physical_bytes_read_system is system-wide (psutil), so other disk activity adds to it; "
                    "physical_read_ops_process counts this process's block reads (ru_inblock).",
        },
    }


def csv_row(rec: dict[str, Any]) -> dict[str, Any]:
    ok = rec.get("status") == "ok"
    r = rec.get("refresh", {}) if ok else {}
    kl = rec.get("kl", {}) if ok else {}
    mem = rec.get("memory", {}) if ok else {}
    io = rec.get("io", {}) if ok else {}
    arm = arm_of(rec) if rec.get("refresh_interval") is not None else None
    return {
        "refresh_interval": rec.get("refresh_interval"),
        "arm": arm.label if arm else None,
        "policy": arm.policy if arm else None,
        "cap": rec.get("cap", rec.get("refresh_interval")),
        "tau": rec.get("tau"),
        "sample_id": rec.get("sample_id"),
        "task": rec.get("task"),
        "status": rec.get("status"),
        "prompt_tokens": rec.get("prompt_tokens"),
        "score": rec.get("score"),
        "gen_tokens": rec.get("gen_tokens"),
        "decode_tps": rec.get("decode_tps"),
        "prefill_s": rec.get("prefill_s"),
        "prefill_reused": rec.get("prefill_reused"),
        "refresh_steps": r.get("refresh_steps"),
        "refresh_wait_total_s": r.get("refresh_wait_total_s"),
        "refresh_wait_mean_per_step_s": r.get("refresh_wait_mean_per_step_s"),
        "refresh_wait_max_step_s": r.get("refresh_wait_max_step_s"),
        "logical_bytes_read": io.get("logical_bytes_read"),
        "physical_bytes_read_system": io.get("physical_bytes_read_system"),
        "physical_read_ops_process": io.get("physical_read_ops_process"),
        "cache_verdict": io.get("cache_verdict"),
        "kl_mean": kl.get("kl_mean"),
        "kl_max": kl.get("kl_max"),
        "top1_agree": kl.get("top1_agree"),
        "kl_positions": kl.get("positions"),
        "mx_peak_gib": mem.get("mx_peak_gib"),
        "rss_peak_gib": mem.get("rss_peak_gib"),
        "decode_paths": "|".join(r.get("decode_paths", [])),
    }


def _mean(xs: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(vals)) if vals else None


def summarize_by_ri(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per arm: fixed RIs first (as in Phase 1), then drift caps.

    `recall_mean_even` / `recall_mean_odd` split by sample_idx: tau is tuned on odd samples
    (scripts/hamon_tau_replay.py), so drift results are reported on even samples."""
    rows = []
    ok = [r for r in records if r.get("status") == "ok"]
    arms = sorted({arm_of(r) for r in ok}, key=lambda a: (a.policy != "fixed", a.interval))
    for arm in arms:
        sub = [r for r in ok if arm_of(r) == arm]
        rows.append(
            {
                "refresh_interval": arm.interval,
                "arm": arm.label,
                "policy": arm.policy,
                "cap": arm.interval,
                "tau": ";".join(sorted({str(r.get("tau")) for r in sub})) if arm.policy == "drift" else None,
                "n_samples": len(sub),
                "recall_mean": _mean([r["score"] for r in sub]),
                "recall_mean_even": _mean([r["score"] for r in sub if int(r.get("sample_idx", 0)) % 2 == 0]),
                "recall_mean_odd": _mean([r["score"] for r in sub if int(r.get("sample_idx", 0)) % 2 == 1]),
                "refresh_events_mean": _mean([r["refresh"].get("refresh_events") for r in sub]),
                "decode_tps_mean": _mean([r["decode_tps"] for r in sub]),
                "prefill_s_mean": _mean([r["prefill_s"] for r in sub]),
                "refresh_wait_total_s_mean": _mean([r["refresh"]["refresh_wait_total_s"] for r in sub]),
                "refresh_wait_mean_per_step_s": _mean([r["refresh"]["refresh_wait_mean_per_step_s"] for r in sub]),
                "refresh_share_of_decode": _mean(
                    [
                        (r["refresh"]["refresh_wait_total_s"] / sum(r["decode_step_s"])) if sum(r["decode_step_s"]) > 0 else None
                        for r in sub
                    ]
                ),
                "logical_bytes_read_mean": _mean([r["io"]["logical_bytes_read"] for r in sub]),
                "physical_bytes_read_system_mean": _mean([r["io"]["physical_bytes_read_system"] for r in sub]),
                "kl_mean": _mean([r["kl"].get("kl_mean") for r in sub]),
                "top1_agree_mean": _mean([r["kl"].get("top1_agree") for r in sub]),
                "mx_peak_gib_max": max((r["memory"]["mx_peak_gib"] or 0.0) for r in sub),
                "rss_peak_gib_max": max(r["memory"]["rss_peak_gib"] for r in sub),
                "cache_verdicts": sorted({r["io"]["cache_verdict"] for r in sub}),
            }
        )
    return rows


def write_outputs(out: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    records = []
    paths = sorted((out / "results").glob("ri*/*.json")) + sorted((out / "results").glob("drift_c*/*.json"))
    for p in paths:
        rec = read_json(p)
        if isinstance(rec, dict):
            records.append(rec)
    records.sort(key=lambda r: (str(r.get("sample_id")), str(r.get("policy") or "fixed") != "fixed",
                                int(r.get("refresh_interval", 0))))
    stock = [r for r in (read_json(p) for p in sorted((out / "results" / "stock_full_kv").glob("*.json")))
             if isinstance(r, dict)]
    by_ri = summarize_by_ri(records)
    stock_ok = [r for r in stock if r.get("status") == "ok"]
    if stock_ok:
        row = {k: None for k in (by_ri[0].keys() if by_ri else ("refresh_interval",))}
        row.update({
            "refresh_interval": "stock_full_kv",
            "arm": "stock_full_kv",
            "n_samples": len(stock_ok),
            "recall_mean": _mean([r["score"] for r in stock_ok]),
            "decode_tps_mean": _mean([r["decode_tps"] for r in stock_ok]),
            "prefill_s_mean": _mean([r["prefill_s"] for r in stock_ok]),
            "mx_peak_gib_max": max((r["memory"]["mx_peak_gib"] or 0.0) for r in stock_ok),
            "rss_peak_gib_max": max(r["memory"]["rss_peak_gib"] for r in stock_ok),
            "cache_verdicts": [],
        })
        by_ri.append(row)
    report = {**manifest, "n_results": len(records), "summary_by_ri": by_ri, "results": records,
              "stock_full_kv": stock}
    atomic_write_json(out / "results.json", report)
    stock_rows = [{"refresh_interval": "stock_full_kv", "sample_id": r.get("sample_id"), "task": r.get("task"),
                   "status": r.get("status"), "prompt_tokens": r.get("prompt_tokens"), "score": r.get("score"),
                   "gen_tokens": r.get("gen_tokens"), "decode_tps": r.get("decode_tps"), "prefill_s": r.get("prefill_s"),
                   "mx_peak_gib": (r.get("memory") or {}).get("mx_peak_gib"),
                   "rss_peak_gib": (r.get("memory") or {}).get("rss_peak_gib")} for r in stock]
    for name, rows, cols in (
        ("summary.csv", [csv_row(r) for r in records] + stock_rows, CSV_COLUMNS),
        ("summary_by_ri.csv", [{k: (";".join(v) if isinstance(v, list) else v) for k, v in row.items()} for row in by_ri],
         tuple(by_ri[0].keys()) if by_ri else ("refresh_interval",)),
    ):
        tmp = out / f".{name}.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(cols), restval="")
            w.writeheader()
            for row in rows:
                w.writerow(row)
        os.replace(tmp, out / name)
    return report


def stock_path(out: Path, sid: str) -> Path:
    return out / "results" / "stock_full_kv" / f"{sid}.json"


def sample_complete(out: Path, cfg: SweepConfig, sid: str) -> bool:
    ris = ordered_ris(cfg.ris)
    if not all(is_done(arm_path(out, arm, sid)) for arm in plan_arms(cfg)):
        return False
    if 1 in ris:
        rec1 = read_json(result_path(out, 1, sid)) or {}
        if (rec1.get("trace") or {}).get("status") != "ok":
            return False
    if cfg.stock_arm and not is_done(stock_path(out, sid)):
        return False
    return True


def gold_summary(gold: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]], n_watch: int) -> dict[str, Any]:
    if gold is None or gold[0].size == 0:
        return {"needle_positions": n_watch, "mean": None, "per_step_mean": [], "per_layer_mean": {}}
    arr, steps, layers = gold
    with np.errstate(all="ignore"):
        per_step = np.nanmean(arr, axis=1)
        per_layer = np.nanmean(arr, axis=0)
    return {
        "needle_positions": n_watch,
        "mean": float(np.nanmean(arr)),
        "min_step_mean": float(np.nanmin(per_step)),
        "steps": [int(s) for s in steps],
        "per_step_mean": [float(v) for v in per_step],
        "per_layer_mean": {str(int(l)): float(v) for l, v in zip(layers, per_layer)},
        "definition": "share of needle token positions held in sinks, hot ring, L1-med, L2 or the selected cold "
                      "blocks, per layer averaged over KV groups, sampled at each refresh (diagnostic only)",
    }


def _run_reference(
    backend: Backend,
    cfg: SweepConfig,
    out: Path,
    log: Callable[[str], None],
    sid: str,
    item: dict[str, Any],
    pre: dict[str, Any],
    max_new: int,
    watch: Sequence[int],
    prefill_reused: Callable[[], bool],
) -> None:
    """RI=1: a timed free run (the result) plus an untimed teacher-forced trace pass on the same
    token stream (reference logits for KL, block ids, pre-RoPE queries, gold-in-working-set), so
    trace capture never slows the RI=1 timing."""
    rp1 = result_path(out, 1, sid)
    rec1 = read_json(rp1) if is_done(rp1) else None
    if rec1 is None:
        dec1 = backend.decode(sid, 1, first_token=pre["first_token"], max_new_tokens=max_new,
                              capture_logits=False, record=True, capture_traces=False)
        sc = bench58().score_ruler_prediction(dec1.text, item["gold"])
        rec1 = build_result(sid=sid, item=item, ri=1, pre=pre, dec=dec1, score=sc,
                            kl={"positions": max(0, len(dec1.tokens) - 1), "kl_mean": 0.0, "kl_median": 0.0,
                                "kl_max": 0.0, "top1_agree": 1.0},
                            kl_note="reference run (KL 0 by definition)", prefill_reused=prefill_reused())
        rec1["trace"] = {"status": "pending"}
        atomic_write_json(rp1, rec1)
        _log_result(log, rec1)
    if (rec1.get("trace") or {}).get("status") == "ok" and _ref_path(out, sid).exists():
        return
    tokens = [int(t) for t in rec1["tokens"]]
    tr = backend.decode(sid, 1, first_token=tokens[0], max_new_tokens=len(tokens), teacher_tokens=tokens,
                        capture_logits=True, record=True, capture_traces=True, watch_positions=watch)
    assert tr.logits is not None
    _save_ref(out, sid, tokens, tr.logits, cfg.kl_max_tokens)
    tdir = out / "traces" / sid
    files = []
    if tr.block_ids is not None:
        write_block_ids(tdir / "ri001_block_ids.jsonl.gz", tr.block_ids)
        files.append("ri001_block_ids.jsonl.gz")
    if tr.queries is not None and tr.queries[0].size:
        write_queries(tdir / "ri001_queries.npz", *tr.queries)
        files.append("ri001_queries.npz")
    if tr.gold is not None and tr.gold[0].size:
        g_arr, g_steps, g_layers = tr.gold
        tmp = tdir / f".gold.tmp{os.getpid()}.npz"
        tdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tmp, share=g_arr, steps=g_steps, layers=g_layers,
                            needle_positions=np.asarray(list(watch), dtype=np.int64))
        os.replace(tmp, tdir / "ri001_gold_in_ws.npz")
        files.append("ri001_gold_in_ws.npz")
    n = min(int(tr.logits.shape[0]), len(tokens) - 1)
    match = float(np.mean(np.argmax(tr.logits[:n], axis=-1) == np.asarray(tokens[1 : n + 1]))) if n > 0 else None
    rec1["trace"] = {
        "status": "ok",
        "files": files,
        "teacher_forced_matches_free_run": match,
        "refresh_events": tr.refresh.get("refresh_events"),
        "refresh_causes": tr.refresh.get("refresh_causes"),
        "note": "untimed teacher-forced pass on the RI=1 token stream; a match below 1.0 means the "
                "re-opened session did not reproduce the free run exactly",
    }
    rec1["gold_in_working_set"] = gold_summary(tr.gold, len(watch))
    atomic_write_json(rp1, rec1)
    log(f"[{sid}] RI=1 traces: {files}; trace/free-run token match={_fmt(match)}; "
        f"gold-in-working-set mean={_fmt(rec1['gold_in_working_set']['mean'])}")


def run_sweep(
    backend: Backend,
    cfg: SweepConfig,
    out: Path,
    log: Callable[[str], None],
    *,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    t_start = clock()
    out.mkdir(parents=True, exist_ok=True)
    ris = ordered_ris(cfg.ris)
    arms = plan_arms(cfg)
    tau = tau_config(cfg) if cfg.drift_caps else None  # a bad --tau-file fails here, before any work
    samples = plan_samples(cfg)
    manifest = {
        "benchmark": "hkv_prefetch_baseline",
        "schema_version": SCHEMA_VERSION,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cfg).items()},
        "arms": [a.label for a in arms],
        "tau": None if tau is None else {"label": tau.label(), "source": tau.source, **tau.to_json()},
        "backend": backend.describe(),
    }
    atomic_write_json(out / "manifest.json", manifest)

    todo = [(t, i) for t, i in samples if not sample_complete(out, cfg, sample_id(t, i, cfg.target_tokens))]
    est = estimate_runtime_s(cfg, todo)
    if tau is not None:
        log(f"Drift arms {[a.label for a in arms if a.policy == 'drift']}: tau {tau.label()} (from {tau.source})")
    log(f"Plan: {len(samples)} samples x RI {ris} ({cfg.mode}, model {cfg.model}, ~{cfg.target_tokens} tokens); "
        f"{len(samples) - len(todo)} samples already finished, {len(todo)} to run.")
    log(f"Expected runtime: about {est / 60:.0f} min (pessimistic model: prefill {cfg.est_prefill_tps:.0f} tok/s, "
        f"decode tok/s by RI {dict(cfg.est_decode_tps)}); refined after each sample.")
    if cfg.time_budget_min:
        log(f"Time budget: {cfg.time_budget_min:.0f} min. If reached, the run stops cleanly; rerun the same command to continue.")

    sample_times: list[float] = []
    stopped_for_budget = False
    for n_done, (task, idx) in enumerate(todo):
        sid = sample_id(task, idx, cfg.target_tokens)
        elapsed = clock() - t_start
        if cfg.time_budget_min and n_done > 0:
            per_sample = float(np.mean(sample_times)) if sample_times else estimate_sample_s(cfg, task)
            if elapsed + per_sample > cfg.time_budget_min * 60.0:
                log(f"Stopping before {sid}: elapsed {elapsed / 60:.1f} min + ~{per_sample / 60:.1f} min/sample "
                    f"would pass the {cfg.time_budget_min:.0f} min budget. Rerun the same command to continue.")
                stopped_for_budget = True
                break
        t_sample = clock()
        item = backend.build_item(task, idx)
        log(f"[{sid}] prefill/session ...")
        try:
            pre = backend.prepare(sid, item)
        except Exception as exc:  # keep going: an unattended run should not die on one sample
            log(f"[{sid}] prefill FAILED: {exc!r}\n{traceback.format_exc()}")
            for arm in arms:
                if not is_done(arm_path(out, arm, sid)):
                    atomic_write_json(arm_path(out, arm, sid), {
                        "schema_version": SCHEMA_VERSION, "status": "error", "sample_id": sid, "task": task,
                        "refresh_interval": arm.interval, "policy": arm.policy, "arm": arm.label,
                        "error": f"prefill: {exc!r}"})
            continue
        log(f"[{sid}] prompt {pre['prompt_tokens']} tokens, prefill {pre['prefill_s']:.1f} s"
            f"{' (reused saved session)' if pre.get('reused') else ''}")
        fresh_prefill = [not pre.get("reused", False)]

        def prefill_reused() -> bool:
            # Only the first HKV decode after a fresh prefill "owns" it; every other run re-opens the session.
            if fresh_prefill[0]:
                fresh_prefill[0] = False
                return False
            return True

        max_new = task_max_new_tokens(task, cfg)
        watch = [int(p) for p in pre.get("needle_positions") or []]

        for arm in arms:
            ri = arm.interval
            rp = arm_path(out, arm, sid)
            arm_tau = tau if arm.policy == "drift" else None
            try:
                if arm == Arm("fixed", 1):
                    _run_reference(backend, cfg, out, log, sid, item, pre, max_new, watch, prefill_reused)
                    continue
                if is_done(rp):
                    continue
                dec = backend.decode(sid, ri, first_token=pre["first_token"], max_new_tokens=max_new,
                                     capture_logits=False, record=True, capture_traces=False,
                                     policy=arm.policy, tau=arm_tau)
                reused = prefill_reused()
                kl: Optional[dict[str, Any]] = None
                note = "RI=1 not in --ri; no KL"
                ref = _load_ref(out, sid) if 1 in ris else None
                if ref is not None:
                    ref_tokens, ref_logits = ref
                    tf = backend.decode(sid, ri, first_token=pre["first_token"], max_new_tokens=len(ref_tokens),
                                        teacher_tokens=ref_tokens, capture_logits=True, record=False,
                                        policy=arm.policy, tau=arm_tau)
                    assert tf.logits is not None
                    kl = kl_top1(ref_logits, tf.logits)
                    note = f"teacher-forced on the RI=1 token stream ({kl['positions']} positions)"
                elif 1 in ris:
                    note = "RI=1 reference unavailable (see RI=1 error); no KL"
                sc = bench58().score_ruler_prediction(dec.text, item["gold"])
                rec = build_result(sid=sid, item=item, ri=ri, pre=pre, dec=dec, score=sc, kl=kl, kl_note=note,
                                   prefill_reused=reused, arm=arm, tau=arm_tau)
                atomic_write_json(rp, rec)
                _log_result(log, rec)
            except Exception as exc:
                log(f"[{sid}] arm {arm.label} FAILED: {exc!r}\n{traceback.format_exc()}")
                if not is_done(rp):
                    atomic_write_json(rp, {"schema_version": SCHEMA_VERSION, "status": "error", "sample_id": sid,
                                           "task": task, "refresh_interval": ri, "policy": arm.policy,
                                           "arm": arm.label, "error": repr(exc)})

        if cfg.stock_arm and not is_done(stock_path(out, sid)):
            try:
                log(f"[{sid}] stock_full_kv (plain MLX cache) ...")
                st = backend.stock(sid, item, max_new_tokens=max_new)
                sc = bench58().score_ruler_prediction(st["prediction"], item["gold"])
                srec = {"schema_version": SCHEMA_VERSION, "status": "ok", "arm": "stock_full_kv", "sample_id": sid,
                        "task": task, "sample_idx": idx, "gold": list(item["gold"]), "score": float(sc), **st}
                atomic_write_json(stock_path(out, sid), srec)
                log(f"[{sid}] stock_full_kv: score={sc:.2f} prefill={st['prefill_s']:.1f}s "
                    f"tok/s={st['decode_tps']:.2f} pred={st['prediction'][:60]!r}")
            except Exception as exc:
                log(f"[{sid}] stock_full_kv FAILED: {exc!r}\n{traceback.format_exc()}")
                atomic_write_json(stock_path(out, sid), {"schema_version": SCHEMA_VERSION, "status": "error",
                                                         "arm": "stock_full_kv", "sample_id": sid, "task": task,
                                                         "error": repr(exc)})

        if sample_complete(out, cfg, sid):
            if not cfg.keep_sessions:
                backend.release(sid)
                _ref_path(out, sid).unlink(missing_ok=True)
        sample_times.append(clock() - t_sample)
        remaining = len(todo) - n_done - 1
        log(f"[{sid}] sample took {sample_times[-1] / 60:.1f} min; about {remaining * np.mean(sample_times) / 60:.0f} min "
            f"left for {remaining} samples")
        write_outputs(out, manifest)

    report = write_outputs(out, {**manifest, "stopped_for_time_budget": stopped_for_budget,
                                 "wall_s_this_invocation": clock() - t_start})
    n_err = sum(1 for r in report["results"] if r.get("status") != "ok")
    log(f"Done: {report['n_results']} result files ({n_err} errors). Summary: {out / 'summary_by_ri.csv'}")
    for row in report["summary_by_ri"]:
        log("  {arm:>13} n={n_samples} recall={r} tok/s={t} wait/step={w} KL={k} top1={a} verdict={v}".format(
            arm=(f"RI={row['refresh_interval']}" if row.get("policy") == "fixed" else str(row.get("arm"))),
            n_samples=row["n_samples"],
            r=_fmt(row["recall_mean"]), t=_fmt(row["decode_tps_mean"]), w=_fmt(row["refresh_wait_mean_per_step_s"]),
            k=_fmt(row["kl_mean"]), a=_fmt(row["top1_agree_mean"]), v=",".join(row["cache_verdicts"])))
    return report


def _fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4g}"


def _log_result(log: Callable[[str], None], rec: dict[str, Any]) -> None:
    arm = arm_of(rec)
    name = f"RI={arm.interval}" if arm.policy == "fixed" else f"{arm.label} (tau {rec.get('tau')})"
    log(f"[{rec['sample_id']}] {name}: score={rec['score']:.2f} refreshes={rec['refresh'].get('refresh_events')} "
        f"tok/s={rec['decode_tps']:.2f} wait={rec['refresh']['refresh_wait_total_s']:.2f}s "
        f"logical={rec['io']['logical_bytes_read'] / 2**20:.1f}MiB phys={rec['io']['physical_bytes_read_system']} "
        f"({rec['io']['cache_verdict']}) KL={_fmt(rec['kl'].get('kl_mean'))} top1={_fmt(rec['kl'].get('top1_agree'))} "
        f"pred={rec['prediction'][:60]!r}")


# --------------------------------------------------------------------------------------
# MLX backend (Apple Silicon only)
# --------------------------------------------------------------------------------------


class MLXBackend(Backend):
    def __init__(self, cfg: SweepConfig, out: Path, log: Callable[[str], None]) -> None:
        import mlx.core as mx
        from mlx_lm import load

        import horizonkv

        self.mx = mx
        self.hkv = horizonkv
        self.cfg = cfg
        self.out = out
        self.log = log
        self.work = out / "work"
        tmpdir = self.work / "tmp"
        tmpdir.mkdir(parents=True, exist_ok=True)
        tempfile.tempdir = str(tmpdir)  # HKV delta files for re-opened sessions land here
        log(f"Loading {cfg.model} ...")
        self.model, self.tokenizer = load(cfg.model)
        self._stock_model: Any = None
        self.family = horizonkv.detect_architecture(self.model)
        if self.family != "gqa":
            raise SystemExit(f"Model family {self.family!r} is not supported: the refresh recorder covers the GQA MLX path only.")
        horizonkv.attach(
            self.model,
            nvme_dir=str(self.work / "attach"),
            hot_window=cfg.hot_window,
            l2_slots=cfg.l2_slots,
            l4_frac=1.0,
            refresh_interval=ordered_ris(cfg.ris)[0],
            cold_quant=cfg.cold_quant,
            value_residual=cfg.value_residual,
        )
        self.eos: set[int] = set()
        et = getattr(self.tokenizer, "eos_token_id", None)
        if et is not None:
            self.eos.update(int(x) for x in (et if isinstance(et, (list, tuple, set)) else [et]))
        if getattr(self.tokenizer, "eos_token_ids", None):
            self.eos.update(int(x) for x in self.tokenizer.eos_token_ids)

    def describe(self) -> dict[str, Any]:
        import mlx.core as mx

        info: dict[str, Any] = {"name": "mlx", "family": self.family, "python": platform.python_version(),
                                "platform": platform.platform()}
        for mod in ("mlx", "mlx_lm", "transformers", "numpy"):
            try:
                from importlib.metadata import version

                info[f"{mod}_version"] = version(mod.replace("_", "-"))
            except Exception:
                pass
        try:
            info["chip"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["ram_gib"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / 2**30
        except Exception:
            pass
        try:
            info["metal_device"] = {k: v for k, v in mx.metal.device_info().items() if isinstance(v, (int, float, str))}
        except Exception:
            pass
        return info

    def build_item(self, task: str, idx: int) -> dict[str, Any]:
        return bench58().build_ruler_item(task, target_tokens=self.cfg.target_tokens, sample_idx=idx, tokenizer=self.tokenizer)

    def _sdir(self, sid: str) -> Path:
        return self.out / "sessions" / sid

    def prepare(self, sid: str, item: dict[str, Any]) -> dict[str, Any]:
        mx, hkv = self.mx, self.hkv
        sdir = self._sdir(sid)
        info = read_json(sdir / "prefill.json")
        if isinstance(info, dict) and (sdir / "session" / "meta.json").exists():
            return {**info, "reused": True}
        if sdir.exists():
            shutil.rmtree(sdir)
        formatted = bench58()._format_prompt_with_chat_template(self.tokenizer, item["prompt"])
        ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        caches = self.model.make_cache()
        try:
            mx.reset_peak_memory()
            with RssPeak() as rss:
                t0 = time.perf_counter()
                logits = hkv.prefill(self.model, mx.array([ids], dtype=mx.int32), caches,
                                     mode="layerwise", q_chunk=self.cfg.q_chunk)
                mx.eval(logits)
                prefill_s = time.perf_counter() - t0
                first_token = int(mx.argmax(logits[0, -1, :]).item())
                t1 = time.perf_counter()
                hkv.save_session(caches, sdir / "session")
                save_s = time.perf_counter() - t1
            peak = int(mx.get_peak_memory())
        finally:
            hkv.close_cache(caches)
            del caches
            mx.clear_cache()
        enc = lambda s: self.tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
        info = {
            "prompt_tokens": len(ids),
            "prefill_s": prefill_s,
            "save_s": save_s,
            "first_token": first_token,
            "needle_positions": needle_positions(formatted, item["gold"], enc),
            "mx_peak_gib": peak / 2**30,
            "rss_peak_gib": rss.peak / 2**30,
            "session_bytes": dir_bytes(sdir / "session"),
        }
        atomic_write_json(sdir / "prefill.json", info)
        return {**info, "reused": False}

    def decode(
        self,
        sid: str,
        ri: int,
        *,
        first_token: int,
        max_new_tokens: int,
        teacher_tokens: Optional[Sequence[int]] = None,
        capture_logits: bool = False,
        record: bool = True,
        capture_traces: bool = False,
        watch_positions: Optional[Sequence[int]] = None,
        policy: str = "fixed",
        tau: Any = None,
    ) -> DecodeOut:
        from palimpsest.mlx_x0 import prefetch_probe, refresh_policy

        mx, hkv = self.mx, self.hkv
        sdir = self._sdir(sid) / "session"
        evicted = evict_file_cache(dir_files(sdir)) if self.cfg.evict_cache else 0
        caches = hkv.load_session(sdir, refresh_interval=int(ri))  # drift arms: ri is the cap
        policies = refresh_policy.install(caches, "drift", tau) if policy == "drift" else []
        layer_ids = policy_layers(caches)
        drift_rows: list[list[Optional[float]]] = []
        rec = prefetch_probe.RefreshRecorder(
            capture_block_ids=capture_traces,
            capture_queries=capture_traces,
            watch_positions=watch_positions if capture_traces and watch_positions else None,
        )
        rec.bind(caches)
        tokens = [int(teacher_tokens[0]) if teacher_tokens else int(first_token)]
        n_forward = (len(teacher_tokens) - 1) if teacher_tokens else max(0, int(max_new_tokens) - 1)
        step_s: list[float] = []
        logit_rows: list[np.ndarray] = []
        try:
            mx.reset_peak_memory()
            io0 = io_snapshot()
            with RssPeak() as rss:
                ctx = prefetch_probe.recording(rec) if record else _nullcontext()
                with ctx:
                    for step in range(n_forward):
                        if teacher_tokens is None and tokens[-1] in self.eos:
                            break
                        rec.start_step(step)
                        t0 = time.perf_counter()
                        out = self.model(mx.array([[tokens[-1] if teacher_tokens is None else int(teacher_tokens[step])]],
                                                  dtype=mx.int32), cache=caches)
                        row = out[0, -1, :]
                        nxt = mx.argmax(row)
                        mx.eval(nxt, row)
                        step_s.append(time.perf_counter() - t0)
                        rec.stop()
                        if policies:  # plain Python floats the policies already read: no GPU sync
                            drift_rows.append([p.last_drift for p in policies])
                        if capture_logits:
                            logit_rows.append(np.array(row.astype(mx.float32)))
                        tokens.append(int(teacher_tokens[step + 1]) if teacher_tokens else int(nxt.item()))
            io1 = io_snapshot()
            peak = int(mx.get_peak_memory())
        finally:
            hkv.close_cache(caches)
            del caches
            mx.clear_cache()
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return DecodeOut(
            tokens=tokens,
            step_s=step_s,
            logits=np.stack(logit_rows) if capture_logits and logit_rows else (np.zeros((0, 0), np.float32) if capture_logits else None),
            text=text,
            refresh=rec.summary(len(step_s)),
            block_ids=rec.block_ids if capture_traces else None,
            queries=rec.query_array() if capture_traces else None,
            gold=rec.gold_array() if capture_traces else None,
            mx_peak_bytes=peak,
            rss_peak_bytes=rss.peak,
            io=io_delta(io0, io1),
            evicted_files=evicted,
            drift=drift_summary(drift_rows, layer_ids, [getattr(p, "tau", None) for p in policies]) if policies else None,
        )

    def stock(self, sid: str, item: dict[str, Any], *, max_new_tokens: int) -> dict[str, Any]:
        """Plain mlx_lm KV cache (fp16, no offload) on a second, unattached copy of the model."""
        mx = self.mx
        if self._stock_model is None:
            from mlx_lm import load

            self.log("Loading an unattached model copy for stock_full_kv ...")
            self._stock_model, _ = load(self.cfg.model)
        model = self._stock_model
        formatted = bench58()._format_prompt_with_chat_template(self.tokenizer, item["prompt"])
        ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(model)
        ids_mx = mx.array([ids], dtype=mx.int32)
        step_s: list[float] = []
        try:
            mx.reset_peak_memory()
            with RssPeak() as rss:
                t0 = time.perf_counter()
                logits = None
                for s0 in range(0, len(ids), self.cfg.q_chunk):
                    s1 = min(s0 + self.cfg.q_chunk, len(ids))
                    out = model(ids_mx[:, s0:s1], cache=cache)
                    logits = out[:, -1, :]
                    mx.eval(logits, *[c.state for c in cache])
                    mx.clear_cache()
                assert logits is not None
                prefill_s = time.perf_counter() - t0
                tokens = [int(mx.argmax(logits[0]).item())]
                for _ in range(max(0, max_new_tokens - 1)):
                    if tokens[-1] in self.eos:
                        break
                    t1 = time.perf_counter()
                    out = model(mx.array([[tokens[-1]]], dtype=mx.int32), cache=cache)
                    nxt = mx.argmax(out[0, -1, :])
                    mx.eval(nxt)
                    step_s.append(time.perf_counter() - t1)
                    tokens.append(int(nxt.item()))
            peak = int(mx.get_peak_memory())
        finally:
            del cache
            mx.clear_cache()
        dec_t = float(sum(step_s))
        return {
            "prompt_tokens": len(ids),
            "prefill_s": prefill_s,
            "gen_tokens": len(tokens),
            "decode_steps": len(step_s),
            "decode_tps": (len(step_s) / dec_t) if dec_t > 0 else 0.0,
            "prediction": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "tokens": tokens,
            "memory": {"mx_peak_gib": peak / 2**30, "rss_peak_gib": rss.peak / 2**30},
        }

    def release(self, sid: str) -> None:
        shutil.rmtree(self._sdir(sid), ignore_errors=True)


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None


# --------------------------------------------------------------------------------------
# Fake backend (dry-run / tests): deterministic numpy model, no MLX
# --------------------------------------------------------------------------------------


class FakeBackend(Backend):
    """Deterministic stand-in: RI>1 perturbs logits slightly, refresh steps follow `step % ri`."""

    VOCAB = 96

    def __init__(self, cfg: SweepConfig, out: Path, *, fail_on: Optional[set[tuple[str, Any]]] = None) -> None:
        self.cfg = cfg
        self.out = out
        self.fail_on = fail_on or set()
        self.prefills: list[str] = []
        self.decodes: list[tuple[str, int, bool]] = []
        self.released: list[str] = []
        self.n_layers = 4
        self.n_kv = 2

    def describe(self) -> dict[str, Any]:
        return {"name": "fake", "family": "gqa", "python": platform.python_version()}

    def build_item(self, task: str, idx: int) -> dict[str, Any]:
        return bench58().build_ruler_item(task, target_tokens=512, sample_idx=idx, tokenizer=None) | {
            "target_tokens": self.cfg.target_tokens}

    def prepare(self, sid: str, item: dict[str, Any]) -> dict[str, Any]:
        marker = self.out / "sessions" / sid / "prefill.json"
        info = read_json(marker)
        if isinstance(info, dict):
            return {**info, "reused": True}
        self.prefills.append(sid)
        info = {"prompt_tokens": self.cfg.target_tokens, "prefill_s": 1.5, "save_s": 0.1, "first_token": 7,
                "needle_positions": [16, 17, 18, 40], "mx_peak_gib": 1.0, "rss_peak_gib": 2.0, "session_bytes": 1234}
        atomic_write_json(marker, info)
        return {**info, "reused": False}

    def _logits(self, sid: str, ri: int, step: int, tok: int) -> np.ndarray:
        rng = np.random.default_rng((zlib.crc32(sid.encode()) & 0xFFFF) * 1000 + step * 7 + tok)
        base = rng.normal(0.0, 3.0, self.VOCAB)
        if ri > 1:
            base = base + np.random.default_rng(ri * 101 + step).normal(0.0, 0.05 * math.log2(ri), self.VOCAB)
        return base.astype(np.float32)

    def _query(self, step: int, li: int) -> np.ndarray:
        """Synthetic pre-RoPE query (H, 1, D): a topic direction that jumps every 6 steps, plus noise."""
        d, h = 8, self.n_kv * 2
        topic = np.zeros(d, np.float32)
        topic[(step // 6 + li) % d] = 1.0
        noise = np.random.default_rng(step * 31 + li).normal(0.0, 0.05, (h, d)).astype(np.float32)
        return (topic[None, :] + noise)[:, None, :]

    def decode(self, sid: str, ri: int, *, first_token: int, max_new_tokens: int,
               teacher_tokens: Optional[Sequence[int]] = None, capture_logits: bool = False,
               record: bool = True, capture_traces: bool = False,
               watch_positions: Optional[Sequence[int]] = None,
               policy: str = "fixed", tau: Any = None) -> DecodeOut:
        """Runs the real refresh policies (numpy arrays) on synthetic queries; the engine's age
        bookkeeping is mirrored, so fixed policy refreshes on `step % ri == 0`."""
        from palimpsest.mlx_x0 import refresh_policy
        from palimpsest.mlx_x0.prefetch_probe import RefreshRecorder

        run_key: Any = ri if policy == "fixed" else f"drift{ri}"
        if (sid, run_key) in self.fail_on:
            raise RuntimeError(f"injected failure {sid} {run_key}")
        self.decodes.append((sid, run_key, teacher_tokens is not None))
        clock = [0.0]
        rec = RefreshRecorder(capture_block_ids=capture_traces, capture_queries=capture_traces,
                              watch_positions=watch_positions if capture_traces else None,
                              sync=lambda *a: None, clock=lambda: clock[0])
        states = []
        for li in range(self.n_layers):
            st = type("State", (), {})()
            st.n_kv = self.n_kv
            st.n_sink = 4
            st.ring_pos = np.arange(1000, 1512)
            st.ep_pos = [np.array([40]), np.array([-1])]
            st.l4_archives = [type("Arch", (), {"total_bytes_read": 0, "box_block_size": 16})() for _ in range(self.n_kv)]
            st._l4_cache_pos_sets = [set(), set()]
            st._l4_cache = None
            st._l4_cache_age = 0
            st.refresh_policy = refresh_policy.FixedPolicy()
            states.append(type("Cache", (), {"layer_state": st, "layer_idx": li})())
        rec.bind(states)
        policies = (refresh_policy.install(states, "drift", tau, schedule=lambda x: None, float32=np.float32)
                    if policy == "drift" else [])
        drift_rows: list[list[Optional[float]]] = []
        tokens = [int(teacher_tokens[0]) if teacher_tokens else int(first_token)]
        n_forward = (len(teacher_tokens) - 1) if teacher_tokens else max(0, max_new_tokens - 1)
        rows, step_s = [], []
        for step in range(n_forward):
            if teacher_tokens is None and tokens[-1] == 0:
                break
            rec.start_step(step)
            n_ref = 0
            for li, c in enumerate(states):  # mirrors engine.forward_chunk's flash-branch bookkeeping
                st = c.layer_state
                q = self._query(step, li)
                if st.refresh_policy.should_refresh(st._l4_cache is None, st._l4_cache_age, max(1, int(ri)), q):
                    if record:
                        rec.refresh_begin(st, q, q)
                    clock[0] += 0.002
                    for a in st.l4_archives:
                        a.total_bytes_read += 4096
                    st._l4_cache_pos_sets = [{16 * (step + li), 16 * (step + li) + 3}, {32 * li}]
                    st._l4_cache = ("pack",)
                    st._l4_cache_age = 0
                    n_ref += 1
                    if record:
                        rec.refresh_end(st)
                st._l4_cache_age += 1
            rec.stop()
            if policies:
                drift_rows.append([p.last_drift for p in policies])
            row = self._logits(sid, ri if policy == "fixed" else ri + 1000, step, tokens[-1])
            step_s.append(0.01 + 0.002 * n_ref)
            rows.append(row)
            tokens.append(int(teacher_tokens[step + 1]) if teacher_tokens else int(np.argmax(row)))
        return DecodeOut(
            tokens=tokens, step_s=step_s,
            logits=(np.stack(rows) if rows else np.zeros((0, self.VOCAB), np.float32)) if capture_logits else None,
            text=" ".join(str(t) for t in tokens), refresh=rec.summary(len(step_s)),
            block_ids=rec.block_ids if capture_traces else None,
            queries=rec.query_array() if capture_traces else None,
            gold=rec.gold_array() if capture_traces else None,
            mx_peak_bytes=2**30, rss_peak_bytes=2 * 2**30,
            io={"sys_read_bytes": 0, "proc_read_ops": 0}, evicted_files=0,
            drift=drift_summary(drift_rows, policy_layers(states), [p.tau for p in policies]) if policies else None,
        )

    def stock(self, sid: str, item: dict[str, Any], *, max_new_tokens: int) -> dict[str, Any]:
        if (sid, "stock") in self.fail_on:
            raise RuntimeError(f"injected failure {sid} stock")
        self.decodes.append((sid, -1, False))
        return {"prompt_tokens": self.cfg.target_tokens, "prefill_s": 2.0, "gen_tokens": 3, "decode_steps": 2,
                "decode_tps": 50.0, "prediction": " ".join(item["gold"]), "tokens": [1, 2, 3],
                "memory": {"mx_peak_gib": 3.0, "rss_peak_gib": 4.0}}

    def release(self, sid: str) -> None:
        self.released.append(sid)
        shutil.rmtree(self.out / "sessions" / sid, ignore_errors=True)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def fetch_models(models_dir: Path, which: str, log: Callable[[str], None]) -> int:
    from huggingface_hub import snapshot_download

    pairs = []
    if which in ("smoke", "all"):
        pairs.append((SMOKE_MODEL, SMOKE_MODEL_REVISION))
    if which in ("full", "all"):
        pairs.append((FULL_MODEL, FULL_MODEL_REVISION))
    for repo, rev in pairs:
        dest = models_dir / MODEL_DIRS[repo]
        log(f"Downloading {repo}@{rev[:12]} -> {dest}")
        snapshot_download(repo_id=repo, revision=rev, local_dir=str(dest))
    log("Models ready.")
    return 0


def run_dry(out: Optional[Path]) -> dict[str, Any]:
    """Full pipeline against FakeBackend, then a rerun that must skip everything."""
    tmp_ctx = tempfile.TemporaryDirectory(prefix="hkv_prefetch_dry_") if out is None else None
    root = Path(tmp_ctx.name) if tmp_ctx is not None else out
    assert root is not None
    try:
        ns = parse_args(["--dry-run"])
        cfg = smoke_config(ns)
        cfg.mode = "dry-run"
        cfg.ris = (1, 8, 16)
        cfg.drift_caps = (16,)
        log = Log(root / "bench.log")
        b1 = FakeBackend(cfg, root)
        rep = run_sweep(b1, cfg, root, log)
        b2 = FakeBackend(cfg, root)
        rep2 = run_sweep(b2, cfg, root, log)
        problems = [p for r in rep["results"] for p in validate_result(r)]
        checks = {
            "results": rep["n_results"],
            "expected_results": len(plan_samples(cfg)) * len(plan_arms(cfg)),
            "drift_arm_ok": all(r.get("tau") is not None and r.get("drift") and r["drift"]["per_step"]
                                and r["refresh"]["refresh_causes"].get("drift", 0) > 0
                                for r in rep["results"] if r.get("policy") == "drift"),
            "drift_results": sum(1 for r in rep["results"] if r.get("policy") == "drift"),
            "schema_problems": problems,
            "rerun_skipped_everything": not b2.prefills and not b2.decodes,
            "prefill_once_per_sample": len(b1.prefills) == len(plan_samples(cfg)),
            "ri1_kl_zero": all(r["kl"]["kl_mean"] == 0.0 for r in rep["results"] if r["refresh_interval"] == 1),
            "ri1_traces_ok": all((r.get("trace") or {}).get("status") == "ok" and r["gold_in_working_set"]["mean"] is not None
                                 for r in rep["results"] if r["refresh_interval"] == 1),
            "stock_results": sum(1 for r in rep["stock_full_kv"] if r.get("status") == "ok"),
            "trace_files": sorted(str(p.relative_to(root)) for p in (root / "traces").rglob("*") if p.is_file()),
            "outputs": sorted(p.name for p in root.iterdir() if p.is_file()),
        }
        ok = (checks["results"] == checks["expected_results"] and not problems and checks["rerun_skipped_everything"]
              and checks["prefill_once_per_sample"] and checks["ri1_kl_zero"] and checks["ri1_traces_ok"]
              and checks["stock_results"] == len(plan_samples(cfg)) and rep2["n_results"] == rep["n_results"]
              and checks["drift_arm_ok"] and checks["drift_results"] == len(plan_samples(cfg)))
        return {"dry_run_ok": bool(ok), **checks}
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HorizonKV prefetch baseline: MLX decode sweep over refresh_interval.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Tiny model, ~4K tokens, RI 1 and 8 (setup check).")
    mode.add_argument("--dry-run", action="store_true", help="No MLX: run the pipeline on a fake backend and self-check.")
    mode.add_argument("--fetch-models", choices=("smoke", "full", "all"), help="Download pinned model snapshots and exit.")
    ap.add_argument("--out", type=str, default=None, help="Output directory (results, CSV, log, traces).")
    ap.add_argument("--models-dir", type=str, default="models", help="Where --fetch-models puts the snapshots.")
    ap.add_argument("--model", type=str, default=None, help="Model path or HF id (default: pinned Llama-3.1-8B / Qwen2.5-0.5B).")
    ap.add_argument("--ri", type=int, nargs="+", default=None, help="Refresh intervals (default 1 8 16 32; smoke 1 8).")
    ap.add_argument("--tasks", nargs="+", default=None, choices=NIAH_TASKS)
    ap.add_argument("--samples-per-task", type=int, default=None, help="Default 4 (full) / 1 (smoke).")
    ap.add_argument("--target-tokens", type=int, default=None, help=f"Prompt size (default {FULL_TARGET_TOKENS}; smoke 4096).")
    ap.add_argument("--hot-window", type=int, default=512)
    ap.add_argument("--l2-slots", type=int, default=256)
    ap.add_argument("--cold-quant", choices=("int8", "wht4", "wht3"), default="wht4")
    ap.add_argument("--no-value-residual", action="store_true", help="Disable the value moment residual (default on).")
    ap.add_argument("--kl-max-tokens", type=int, default=128, help="Teacher-forced positions compared per sample.")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Override the per-task answer length from script 58.")
    ap.add_argument("--time-budget-min", type=float, default=None, help="Stop starting new samples after this (full default 175).")
    ap.add_argument("--keep-sessions", action="store_true", help="Keep saved prefill sessions (several GB each at 128K).")
    ap.add_argument("--no-evict", action="store_true", help="Do not evict session files from the OS file cache before each run.")
    ap.add_argument("--no-stock", action="store_true", help="Skip the stock_full_kv (plain MLX cache) recall reference arm.")
    ap.add_argument("--drift-caps", type=int, nargs="+", default=None,
                    help="Add drift-adaptive refresh arms, one per cap (Phase 3: 32 128). Default: none.")
    ap.add_argument("--tau", type=float, default=0.2,
                    help="Global drift threshold when no --tau-file is given (default 0.2, uncalibrated placeholder).")
    ap.add_argument("--tau-file", type=str, default=None,
                    help="Per-layer tau JSON written by scripts/hamon_tau_replay.py (overrides --tau).")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        rep = run_dry(Path(args.out) if args.out else None)
        print(json.dumps(rep, indent=2))
        return 0 if rep["dry_run_ok"] else 1
    if args.fetch_models:
        return fetch_models(Path(args.models_dir), args.fetch_models, Log(None))
    cfg = smoke_config(args) if args.smoke else full_config(args)
    out = Path(args.out or f"bench_out/prefetch_{cfg.mode}")
    log = Log(out / "bench.log")
    log(f"hamon_prefetch_bench start: argv={list(argv) if argv is not None else sys.argv[1:]}")
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        git_sha = "unknown"
    log(f"git {git_sha}")
    backend = MLXBackend(cfg, out, log)
    report = run_sweep(backend, cfg, out, log)
    shutil.rmtree(out / "work", ignore_errors=True)
    errors = sum(1 for r in report["results"] if r.get("status") != "ok")
    return 0 if errors == 0 and not report.get("stopped_for_time_budget") else (3 if report.get("stopped_for_time_budget") else 2)


if __name__ == "__main__":
    raise SystemExit(main())
