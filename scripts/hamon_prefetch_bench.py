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

Suites (`--suite`, each into its own --out, each with its own time budget):
  needle      RULER needle-in-a-haystack (default; the description above).
  longgen     ~512-token free-running answers over a ~128K document (script 54's builder and
              graders): code with unit tests, active vs superseded values, multi-hop. Adds a
              per-item `grade` (checks) and `summary_by_check.csv`.
  longbench   LongBench v2 items whose prompt fits the window (script 58's template, extractor
              and stratified selection, pinned dataset); accuracy per arm.

Modes:
  --smoke     tiny model, short prompts, RI 1 and 8 (a few minutes): proves the setup, all
              three suites (one subdirectory each) unless --suite is given.
  --dry-run   no MLX: runs every suite against a fake backend (CI / Linux).
  --fetch-models  download the pinned model snapshots (and with `all`/`data` the pinned
              LongBench v2 data.json) into --models-dir.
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
import re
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

SCHEMA_VERSION = 2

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
    "refresh_interval", "arm", "policy", "cap", "tau", "sample_id", "task", "status", "prompt_tokens", "score",
    "gen_tokens", "decode_tps", "decode_tps_median", "prefill_s", "prefill_reused", "refresh_steps",
    "refresh_wait_total_s", "refresh_read_total_s", "refresh_other_total_s",
    "refresh_wait_mean_per_step_s", "refresh_wait_max_step_s", "logical_bytes_read",
    "physical_bytes_read_system", "physical_read_ops_process", "cache_verdict", "cache_warning",
    "kl_mean", "kl_max", "top1_agree", "kl_positions", "mx_peak_gib", "mx_base_gib", "mx_peak_over_base_gib",
    "rss_peak_gib", "decode_paths", "suite", "sample_idx", "grade_checks",
)
# Per-suite defaults (item counts, answer length, hard stop) for the full runs. The ETA model
# puts needle at ~115 min, longgen at ~75 min and longbench at ~40 min on an M5 Pro class Mac.
SUITE_DEFAULTS = {
    "needle": {"time_budget_min": 175.0},
    "longgen": {"items": 4, "max_new_tokens": 512, "time_budget_min": 90.0},
    "longbench": {"items": 8, "max_new_tokens": 32, "time_budget_min": 60.0, "min_tokens": 64000},
}
SMOKE_SUITE_DEFAULTS = {
    "longgen": {"items": 1, "max_new_tokens": 64, "target_tokens": 4096, "tasks": ("multihop_correction",)},
    "longbench": {"items": 1, "max_new_tokens": 16, "target_tokens": 16384, "min_tokens": 0},
}
# A run that read more than this from the cold tier without an `ssd` verdict gets a WARNING.
CACHE_WARN_BYTES = 64 * 2**20
MEMORY_NOTE = (
    "mx_peak_gib: MLX peak (all live MLX buffers, incl. model weights and, once loaded, the kept "
    "stock_full_kv model copy). mx_base_gib: MLX active memory just before the run (weights and any "
    "kept model copy). mx_peak_over_base_gib = peak - base: memory this run added; compare this one "
    "across samples. rss_peak_gib: host process RSS; on macOS it leaves out most Metal allocations."
)


# --------------------------------------------------------------------------------------
# Reuse of script 58 (RULER builders + grader)
# --------------------------------------------------------------------------------------

_TASKS: Any = None


def tasks_mod() -> Any:
    """scripts/hamon_bench_tasks.py: longgen + longbench builders and graders (no MLX)."""
    global _TASKS
    if _TASKS is None:
        name = "hkv_hamon_bench_tasks"
        if name in sys.modules:
            _TASKS = sys.modules[name]
        else:
            spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "hamon_bench_tasks.py")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            _TASKS = mod
    return _TASKS


def bench58() -> Any:
    """Import scripts/58_bench_ruler_longbench_v2.py (its file name is not a valid module name)."""
    return tasks_mod().bench58()


SUITES = ("needle", "longgen", "longbench")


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


def cache_warning(verdict: str, logical_bytes: int) -> Optional[str]:
    """A WARNING line when a run read a lot from the cold tier but not (provably) from the SSD."""
    if logical_bytes > CACHE_WARN_BYTES and not str(verdict).startswith("ssd"):
        return (f"WARNING: cache_verdict is {verdict!r} with {logical_bytes / 2**20:.0f} MiB of logical cold-tier "
                f"reads; refresh wait may not reflect SSD reads (eviction failed, --no-evict, or no OS counter)")
    return None


def decode_rates(step_s: Sequence[float]) -> dict[str, Any]:
    """Decode tok/s without step 0 (it carries the Metal kernel compile / first-touch cost).
    With a single step nothing is dropped. The all-steps rate is kept for reference."""
    steps = [float(s) for s in step_s]
    timed = steps[1:] if len(steps) > 1 else steps
    t = float(sum(timed))
    med = float(np.median(timed)) if timed else 0.0
    t_all = float(sum(steps))
    return {
        "decode_tps": (len(timed) / t) if t > 0 else 0.0,
        "decode_tps_median": (1.0 / med) if med > 0 else 0.0,
        "decode_tps_all_steps": (len(steps) / t_all) if t_all > 0 else 0.0,
        "decode_warmup_steps_excluded": len(steps) - len(timed),
    }


def _gib(nbytes: Optional[int]) -> Optional[float]:
    return None if nbytes is None else nbytes / 2**30


def memory_fields(peak: Optional[int], base: Optional[int], rss_peak: int) -> dict[str, Any]:
    over = None if peak is None or base is None else max(0, peak - base)
    return {"mx_peak_gib": _gib(peak), "mx_base_gib": _gib(base), "mx_peak_over_base_gib": _gib(over),
            "rss_peak_gib": rss_peak / 2**30, "note": MEMORY_NOTE}


def mx_active_bytes(mx: Any) -> Optional[int]:
    for fn in (getattr(mx, "get_active_memory", None), getattr(getattr(mx, "metal", None), "get_active_memory", None)):
        if fn is not None:
            try:
                return int(fn())
            except Exception:
                pass
    return None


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
        for k in ("refresh_wait_total_s", "refresh_read_total_s", "refresh_wait_per_step_s", "logical_bytes_read"):
            if k not in rec["refresh"]:
                problems.append(f"missing refresh.{k}")
        for k in ("mx_peak_gib", "mx_base_gib", "mx_peak_over_base_gib", "rss_peak_gib"):
            if k not in rec["memory"]:
                problems.append(f"missing memory.{k}")
        for k in ("logical_bytes_read", "physical_bytes_read_system", "cache_verdict", "cache_warning"):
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
    # Suites: needle (RULER NIAH, default), longgen (script 54 style), longbench (LongBench v2)
    suite: str = "needle"
    n_items: Optional[int] = None  # longgen / longbench item count
    longbench_min_tokens: int = 64000
    longbench_data: Optional[str] = None
    models_dir: Optional[str] = None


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
    """Interleave tasks so a partial run still covers every task (longgen: first `n_items`;
    longbench plans come from the backend's item selection)."""
    if cfg.suite == "longgen":
        n = int(cfg.n_items or 0)
        per = math.ceil(n / max(1, len(cfg.tasks)))
        return [(t, i) for i in range(per) for t in cfg.tasks][:n]
    return [(t, i) for i in range(cfg.samples_per_task) for t in cfg.tasks]


def grade_item(cfg: SweepConfig, item: dict[str, Any], text: str,
               tokens: Optional[Sequence[int]] = None) -> tuple[float, Optional[dict[str, Any]]]:
    """(score, grade). needle: RULER recall, no grade dict; longgen: script 54 graders;
    longbench: script 58 answer extractor vs the gold letter."""
    if cfg.suite == "longgen":
        g = tasks_mod().grade_longgen(item["task"], text, tokens)
        return float(g["score"]), g
    if cfg.suite == "longbench":
        g = tasks_mod().grade_longbench(text, item["gold"])
        return float(g["score"]), g
    return float(bench58().score_ruler_prediction(text, item["gold"])), None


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


def estimate_sample_s(cfg: SweepConfig, task: str, prompt_tokens: Optional[int] = None) -> float:
    """Pessimistic seconds for one sample: prefill + save + every RI (full answer length)."""
    gen = task_max_new_tokens(task, cfg)
    kl_n = min(gen, cfg.kl_max_tokens)
    n_prompt = int(prompt_tokens or cfg.target_tokens)
    total = n_prompt / cfg.est_prefill_tps + cfg.est_save_s * min(1.0, n_prompt / max(1, cfg.target_tokens))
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
        total += n_prompt / cfg.est_stock_prefill_tps + gen / cfg.est_stock_decode_tps
    return total


def estimate_runtime_s(cfg: SweepConfig, todo: Sequence[tuple[str, int]],
                       prompt_tokens: Optional[dict[tuple[str, int], int]] = None) -> float:
    toks = prompt_tokens or {}
    return float(sum(estimate_sample_s(cfg, t, toks.get((t, i))) for t, i in todo)) + 60.0  # + model load


def _suite_fields(args: argparse.Namespace, suite: str, smoke: bool) -> dict[str, Any]:
    """Config fields that differ per suite (needle keeps the pre-suite defaults exactly)."""
    if suite == "needle":
        return {}
    d = {**SUITE_DEFAULTS[suite], **(SMOKE_SUITE_DEFAULTS[suite] if smoke else {})}
    tm = tasks_mod()
    if suite == "longgen":
        tasks = tuple(args.longgen_tasks or d.get("tasks") or tm.LONGGEN_DEFAULT_TASKS)
        items = args.longgen_items
    else:
        tasks = (tm.LONGBENCH_TASK,)
        items = args.longbench_items
    fields: dict[str, Any] = {
        "suite": suite,
        "tasks": tasks,
        "n_items": int(items if items is not None else d["items"]),
        "max_new_tokens": args.max_new_tokens if args.max_new_tokens is not None else d["max_new_tokens"],
        "longbench_min_tokens": int(args.longbench_min_tokens if args.longbench_min_tokens is not None
                                    else d.get("min_tokens", 64000)),
        "longbench_data": args.longbench_data,
        "models_dir": args.models_dir,
    }
    if smoke:
        fields["target_tokens"] = args.target_tokens or d["target_tokens"]
    elif args.time_budget_min is None:
        fields["time_budget_min"] = d["time_budget_min"]
    return fields


def full_config(args: argparse.Namespace, suite: str = "needle") -> SweepConfig:
    cfg = SweepConfig(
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
    return dataclasses.replace(cfg, **_suite_fields(args, suite, smoke=False))


def smoke_config(args: argparse.Namespace, suite: str = "needle") -> SweepConfig:
    cfg = SweepConfig(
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
    return dataclasses.replace(cfg, **_suite_fields(args, suite, smoke=True))


def suites_to_run(args: argparse.Namespace) -> list[str]:
    """--suite picks one suite; without it a full run is needle only (unchanged command) and
    --smoke / --dry-run cover all three suites."""
    if args.suite:
        return [args.suite]
    return list(SUITES) if (args.smoke or args.dry_run) else ["needle"]


def suite_out(root: Path, suite: str, n_suites: int) -> Path:
    """One suite: --out as given. Several (smoke / dry-run): one subdirectory per suite."""
    return root if n_suites == 1 else root / suite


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
    mx_base_bytes: Optional[int] = None     # MLX active memory just before the session was opened
    # Drift arms: per decode step, per layer, the drift the policy read on that step
    # (drift of the previous step's query; None = not measured on that step).
    drift: Optional[dict[str, Any]] = None


class Backend:
    """What the sweep needs from a model runtime (real: MLXBackend; tests: FakeBackend)."""

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError

    def plan(self, cfg: SweepConfig, out: Path, log: Callable[[str], None]) -> list[tuple[str, int]]:
        """(task, sample_idx) pairs to run. longbench: the selected LongBench v2 items."""
        if cfg.suite == "longbench":
            return [(tasks_mod().LONGBENCH_TASK, int(s["sample_idx"])) for s in self.longbench_selection(cfg, out, log)]
        return plan_samples(cfg)

    def planned_tokens(self) -> dict[tuple[str, int], int]:
        """Known prompt sizes per planned item (for the ETA); empty = use target_tokens."""
        sel = getattr(self, "_lb_sel", None) or []
        return {(tasks_mod().LONGBENCH_TASK, int(s["sample_idx"])): int(s["prompt_tokens"]) for s in sel}

    def build_item(self, task: str, idx: int) -> dict[str, Any]:
        raise NotImplementedError

    # ---- longbench data (shared by the MLX and fake backends) ----

    def longbench_raw(self, cfg: SweepConfig, log: Callable[[str], None]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        raise NotImplementedError

    def count_prompt_tokens(self, prompt: str) -> int:
        raise NotImplementedError

    def longbench_selection(self, cfg: SweepConfig, out: Path, log: Callable[[str], None]) -> list[dict[str, Any]]:
        """Select once and cache in <out>/longbench_selection.json, so a rerun neither re-tokenizes
        the dataset nor picks different items. A cache made with other parameters is refused."""
        tm = tasks_mod()
        params = {"n_items": int(cfg.n_items or 0), "min_tokens": int(cfg.longbench_min_tokens),
                  "max_tokens": int(cfg.target_tokens), "max_new_tokens": int(task_max_new_tokens(tm.LONGBENCH_TASK, cfg)),
                  "model": cfg.model, "revision": tm.LONGBENCH_REVISION}
        raw, source = self.longbench_raw(cfg, log)
        by_id = {str(r["_id"]): r for r in raw}
        path = out / "longbench_selection.json"
        cached = read_json(path)
        if isinstance(cached, dict) and cached.get("items") is not None:
            if cached.get("params") != params:
                raise SystemExit(f"{path} was made with other settings ({cached.get('params')}); use a new --out "
                                 f"for these settings ({params}).")
            sel = list(cached["items"])
            log(f"LongBench v2: reusing the selection of {len(sel)} items from {path.name}.")
        else:
            window = params["max_tokens"]
            sel = tm.select_longbench(raw, self.count_prompt_tokens, n_items=params["n_items"],
                                      min_tokens=params["min_tokens"], max_tokens=window)
            atomic_write_json(path, {"params": params, "source": source, "items": sel})
            log(f"LongBench v2: selected {len(sel)} of {len(raw)} items with {params['min_tokens']}..{window} prompt "
                f"tokens (domains: {sorted({s['domain'] for s in sel})}).")
            if len(sel) < params["n_items"]:
                log(f"LongBench v2: only {len(sel)} items fit (asked for {params['n_items']}).")
        missing = [s["_id"] for s in sel if s["_id"] not in by_id]
        if missing:
            raise SystemExit(f"LongBench v2 items {missing} are not in the data file; use a new --out.")
        self._lb_sel = sel
        self._lb_items = {int(s["sample_idx"]): tm.longbench_item(by_id[s["_id"]], s, target_tokens=cfg.target_tokens,
                                                                  max_new_tokens=params["max_new_tokens"])
                          for s in sel}
        return sel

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
    grade: Optional[dict[str, Any]] = None,
    arm: Optional["Arm"] = None,
    tau: Any = None,
) -> dict[str, Any]:
    steps = len(dec.step_s)
    logical = int(dec.refresh.get("logical_bytes_read", 0))
    phys = dec.io.get("sys_read_bytes")
    arm = arm or Arm("fixed", int(ri))
    drift_arm = arm.policy == "drift"
    verdict = cache_verdict(logical, phys)
    extra = {"grade": grade} if grade is not None else {}
    if item.get("longbench_id"):
        extra["longbench"] = {k: item.get(k) for k in ("longbench_id", "domain", "sub_domain", "difficulty",
                                                        "length_bucket")}
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "suite": item.get("suite", "needle"),
        **extra,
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
        **decode_rates(dec.step_s),
        "decode_step_s": [float(s) for s in dec.step_s],
        "prediction": dec.text,
        "gold": list(item["gold"]),
        "score": float(score),
        "refresh": dec.refresh,
        "kl": {"vs_refresh_interval": 1, "note": kl_note, **(kl or {})},
        "memory": {
            **memory_fields(dec.mx_peak_bytes, dec.mx_base_bytes, dec.rss_peak_bytes),
            "prefill_mx_peak_gib": pre.get("mx_peak_gib"),
            "prefill_rss_peak_gib": pre.get("rss_peak_gib"),
        },
        "io": {
            "logical_bytes_read": logical,
            "physical_bytes_read_system": phys,
            "physical_read_ops_process": dec.io.get("proc_read_ops"),
            "cache_verdict": verdict,
            "cache_warning": cache_warning(verdict, logical),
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
        "decode_tps_median": rec.get("decode_tps_median"),
        "prefill_s": rec.get("prefill_s"),
        "prefill_reused": rec.get("prefill_reused"),
        "refresh_steps": r.get("refresh_steps"),
        "refresh_wait_total_s": r.get("refresh_wait_total_s"),
        "refresh_read_total_s": r.get("refresh_read_total_s"),
        "refresh_other_total_s": r.get("refresh_other_total_s"),
        "refresh_wait_mean_per_step_s": r.get("refresh_wait_mean_per_step_s"),
        "refresh_wait_max_step_s": r.get("refresh_wait_max_step_s"),
        "logical_bytes_read": io.get("logical_bytes_read"),
        "physical_bytes_read_system": io.get("physical_bytes_read_system"),
        "physical_read_ops_process": io.get("physical_read_ops_process"),
        "cache_verdict": io.get("cache_verdict"),
        "cache_warning": io.get("cache_warning"),
        "kl_mean": kl.get("kl_mean"),
        "kl_max": kl.get("kl_max"),
        "top1_agree": kl.get("top1_agree"),
        "kl_positions": kl.get("positions"),
        "mx_peak_gib": mem.get("mx_peak_gib"),
        "mx_base_gib": mem.get("mx_base_gib"),
        "mx_peak_over_base_gib": mem.get("mx_peak_over_base_gib"),
        "rss_peak_gib": mem.get("rss_peak_gib"),
        "decode_paths": "|".join(r.get("decode_paths", [])),
        "suite": rec.get("suite", "needle"),
        "sample_idx": rec.get("sample_idx"),
        "grade_checks": _checks_text(rec.get("grade")),
    }


def _checks_text(grade: Optional[dict[str, Any]]) -> str:
    if not grade:
        return ""
    return "|".join(f"{k}={int(bool(v))}" for k, v in (grade.get("checks") or {}).items())


def summarize_by_check(records: Sequence[dict[str, Any]], stock: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pass rate per (arm, task, check) over graded results: the grade per check type."""
    acc: dict[tuple[str, str, str], list[float]] = {}
    rows_in = [(arm_of(r).label, r) for r in records if r.get("status") == "ok"]  # "8", "drift_c32"
    rows_in += [("stock_full_kv", r) for r in stock if r.get("status") == "ok"]
    for arm, r in rows_in:
        g = r.get("grade") or {}
        if not g:
            continue
        task = str(r.get("task"))
        # "~score_mean" sorts after the named checks: mean item score (0..1) for this arm and task
        acc.setdefault((arm, task, "~score_mean"), []).append(float(r.get("score") or 0.0))
        for name, ok in (g.get("checks") or {}).items():
            acc.setdefault((arm, task, str(name)), []).append(1.0 if ok else 0.0)
    arms = {arm_of(r) for _, r in rows_in if r.get("arm") != "stock_full_kv"}
    labels = [a.label for a in sorted(arms, key=lambda a: (a.policy != "fixed", a.interval))]
    order = {a: i for i, a in enumerate(labels)}
    order["stock_full_kv"] = len(order)
    return [{"arm": arm, "task": task, "check": check.lstrip("~"), "n": len(v), "pass_rate": float(np.mean(v))}
            for (arm, task, check), v in sorted(acc.items(), key=lambda kv: (order[kv[0][0]], kv[0][1], kv[0][2]))]


def _mean(xs: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(vals)) if vals else None


def score_key(suite: str) -> str:
    """Name of the per-arm score column: needle recall, longgen grade (0..1), longbench accuracy."""
    return {"needle": "recall_mean", "longgen": "score_mean", "longbench": "accuracy"}.get(suite, "recall_mean")


def _task_scores(sub: Sequence[dict[str, Any]], suite: str) -> dict[str, Optional[float]]:
    if suite != "longgen":
        return {}
    return {f"score_{t}": _mean([r["score"] for r in sub if r.get("task") == t])
            for t in sorted({str(r.get("task")) for r in sub})}


def summarize_by_ri(records: Sequence[dict[str, Any]], suite: str = "needle") -> list[dict[str, Any]]:
    """One row per arm: fixed RIs first (as in Phase 1), then drift caps.

    `<score>_even` / `<score>_odd` split by sample_idx: tau is tuned on odd samples
    (scripts/hamon_tau_replay.py), so drift results are reported on even samples."""
    skey = score_key(suite)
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
                skey: _mean([r["score"] for r in sub]),
                f"{skey}_even": _mean([r["score"] for r in sub if int(r.get("sample_idx", 0)) % 2 == 0]),
                f"{skey}_odd": _mean([r["score"] for r in sub if int(r.get("sample_idx", 0)) % 2 == 1]),
                **_task_scores(sub, suite),
                "refresh_events_mean": _mean([r["refresh"].get("refresh_events") for r in sub]),
                "decode_tps_mean": _mean([r["decode_tps"] for r in sub]),
                "decode_tps_median_mean": _mean([r.get("decode_tps_median") for r in sub]),
                "prefill_s_mean": _mean([r["prefill_s"] for r in sub]),
                "refresh_wait_total_s_mean": _mean([r["refresh"]["refresh_wait_total_s"] for r in sub]),
                "refresh_read_total_s_mean": _mean([r["refresh"].get("refresh_read_total_s") for r in sub]),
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
                "mx_peak_over_base_gib_max": max((r["memory"].get("mx_peak_over_base_gib") or 0.0) for r in sub),
                "rss_peak_gib_max": max(r["memory"]["rss_peak_gib"] for r in sub),
                "cache_verdicts": sorted({r["io"]["cache_verdict"] for r in sub}),
                "cache_warnings": sum(1 for r in sub if r["io"].get("cache_warning")),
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
    suite = str((manifest.get("config") or {}).get("suite") or "needle")
    by_ri = summarize_by_ri(records, suite)
    stock_ok = [r for r in stock if r.get("status") == "ok"]
    if stock_ok:
        row = {k: None for k in (by_ri[0].keys() if by_ri else ("refresh_interval",))}
        row.update({
            "refresh_interval": "stock_full_kv",
            "arm": "stock_full_kv",
            "n_samples": len(stock_ok),
            score_key(suite): _mean([r["score"] for r in stock_ok]),
            **_task_scores(stock_ok, suite),
            "decode_tps_mean": _mean([r["decode_tps"] for r in stock_ok]),
            "prefill_s_mean": _mean([r["prefill_s"] for r in stock_ok]),
            "mx_peak_gib_max": max((r["memory"]["mx_peak_gib"] or 0.0) for r in stock_ok),
            "mx_peak_over_base_gib_max": max((r["memory"].get("mx_peak_over_base_gib") or 0.0) for r in stock_ok),
            "rss_peak_gib_max": max(r["memory"]["rss_peak_gib"] for r in stock_ok),
            "cache_verdicts": [],
        })
        by_ri.append(row)
    by_check = summarize_by_check(records, stock)
    report = {**manifest, "n_results": len(records), "summary_by_ri": by_ri, "results": records,
              "stock_full_kv": stock}
    if by_check:
        report["summary_by_check"] = by_check
    atomic_write_json(out / "results.json", report)
    stock_rows = [{"refresh_interval": "stock_full_kv", "sample_id": r.get("sample_id"), "task": r.get("task"),
                   "status": r.get("status"), "prompt_tokens": r.get("prompt_tokens"), "score": r.get("score"),
                   "gen_tokens": r.get("gen_tokens"), "decode_tps": r.get("decode_tps"),
                   "decode_tps_median": r.get("decode_tps_median"), "prefill_s": r.get("prefill_s"),
                   "mx_peak_gib": (r.get("memory") or {}).get("mx_peak_gib"),
                   "mx_base_gib": (r.get("memory") or {}).get("mx_base_gib"),
                   "mx_peak_over_base_gib": (r.get("memory") or {}).get("mx_peak_over_base_gib"),
                   "rss_peak_gib": (r.get("memory") or {}).get("rss_peak_gib"),
                   "suite": r.get("suite", suite), "sample_idx": r.get("sample_idx"),
                   "grade_checks": _checks_text(r.get("grade"))} for r in stock]
    tables: list[tuple[str, list[dict[str, Any]], Sequence[str]]] = [
        ("summary.csv", [csv_row(r) for r in records] + stock_rows, CSV_COLUMNS),
        ("summary_by_ri.csv", [{k: (";".join(v) if isinstance(v, list) else v) for k, v in row.items()} for row in by_ri],
         tuple(dict.fromkeys(k for row in by_ri for k in row)) if by_ri else ("refresh_interval",)),
    ]
    if by_check:
        tables.append(("summary_by_check.csv", by_check, ("arm", "task", "check", "n", "pass_rate")))
    for name, rows, cols in tables:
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
        sc, grade = grade_item(cfg, item, dec1.text, dec1.tokens)
        rec1 = build_result(sid=sid, item=item, ri=1, pre=pre, dec=dec1, score=sc,
                            kl={"positions": max(0, len(dec1.tokens) - 1), "kl_mean": 0.0, "kl_median": 0.0,
                                "kl_max": 0.0, "top1_agree": 1.0},
                            kl_note="reference run (KL 0 by definition)", prefill_reused=prefill_reused(),
                            grade=grade)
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
    prev = read_json(out / "manifest.json")
    if isinstance(prev, dict):
        prev_suite = (prev.get("config") or {}).get("suite") or "needle"
        if prev_suite != cfg.suite:
            raise SystemExit(f"{out} holds results of suite {prev_suite!r}; give suite {cfg.suite!r} its own --out "
                             f"directory (each suite resumes from its own directory).")
    ris = ordered_ris(cfg.ris)
    arms = plan_arms(cfg)
    tau = tau_config(cfg) if cfg.drift_caps else None  # a bad --tau-file fails here, before any work
    samples = backend.plan(cfg, out, log)
    manifest = {
        "benchmark": "hkv_prefetch_baseline",
        "schema_version": SCHEMA_VERSION,
        "suite": cfg.suite,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cfg).items()},
        "arms": [a.label for a in arms],
        "tau": None if tau is None else {"label": tau.label(), "source": tau.source, **tau.to_json()},
        "backend": backend.describe(),
    }
    atomic_write_json(out / "manifest.json", manifest)

    todo = [(t, i) for t, i in samples if not sample_complete(out, cfg, sample_id(t, i, cfg.target_tokens))]
    planned_tokens = backend.planned_tokens()
    est = estimate_runtime_s(cfg, todo, planned_tokens)
    if tau is not None:
        log(f"Drift arms {[a.label for a in arms if a.policy == 'drift']}: tau {tau.label()} (from {tau.source})")
    log(f"Plan [{cfg.suite}]: {len(samples)} samples x RI {ris}"
        f"{' + drift caps ' + str(sorted(set(cfg.drift_caps))) if cfg.drift_caps else ''}"
        f" + {'stock_full_kv' if cfg.stock_arm else 'no stock arm'} "
        f"({cfg.mode}, model {cfg.model}, ~{cfg.target_tokens} tokens, answers up to "
        f"{task_max_new_tokens(samples[0][0], cfg) if samples else 0} tokens); "
        f"{len(samples) - len(todo)} samples already finished, {len(todo)} to run.")
    log(f"Expected runtime ({cfg.suite}): about {est / 60:.0f} min (ETA {time.strftime('%H:%M', time.localtime(time.time() + est))}; "
        f"pessimistic model: prefill {cfg.est_prefill_tps:.0f} tok/s, "
        f"decode tok/s by RI {dict(cfg.est_decode_tps)}); refined after each sample.")
    if cfg.time_budget_min:
        log(f"Time budget: {cfg.time_budget_min:.0f} min. If reached, the run stops cleanly; rerun the same command to continue.")

    sample_times: list[float] = []
    stopped_for_budget = False
    for n_done, (task, idx) in enumerate(todo):
        sid = sample_id(task, idx, cfg.target_tokens)
        elapsed = clock() - t_start
        if cfg.time_budget_min and n_done > 0:
            per_sample = (float(np.mean(sample_times)) if sample_times
                          else estimate_sample_s(cfg, task, planned_tokens.get((task, idx))))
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
                sc, grade = grade_item(cfg, item, dec.text, dec.tokens)
                rec = build_result(sid=sid, item=item, ri=ri, pre=pre, dec=dec, score=sc, kl=kl, kl_note=note,
                                   prefill_reused=reused, grade=grade, arm=arm, tau=arm_tau)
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
                sc, grade = grade_item(cfg, item, st["prediction"], st.get("tokens"))
                srec = {"schema_version": SCHEMA_VERSION, "status": "ok", "arm": "stock_full_kv", "suite": cfg.suite,
                        "sample_id": sid, "task": task, "sample_idx": idx, "gold": list(item["gold"]),
                        "score": float(sc), **({"grade": grade} if grade is not None else {}), **st}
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
    n_warn = sum(1 for r in report["results"] if r.get("status") == "ok" and (r.get("io") or {}).get("cache_warning"))
    if n_warn:
        log(f"WARNING: {n_warn} run(s) read over {CACHE_WARN_BYTES // 2**20} MiB without an `ssd` cache verdict; "
            f"their refresh wait may be file-cache time, not SSD time (see cache_warning in summary.csv).")
    skey = score_key(cfg.suite)
    for row in report["summary_by_ri"]:
        log("  {arm:>13} n={n_samples} {sk}={r} tok/s={t} wait/step={w} KL={k} top1={a} verdict={v}".format(
            arm=(f"RI={row['refresh_interval']}" if row.get("policy") == "fixed" else str(row.get("arm"))),
            n_samples=row["n_samples"], sk=skey.replace("_mean", ""),
            r=_fmt(row.get(skey)), t=_fmt(row["decode_tps_mean"]), w=_fmt(row["refresh_wait_mean_per_step_s"]),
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
    if rec["io"].get("cache_warning"):
        log(f"[{rec['sample_id']}] RI={rec['refresh_interval']}: {rec['io']['cache_warning']}")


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

    def use(self, cfg: SweepConfig, out: Path, log: Callable[[str], None]) -> None:
        """Point the loaded model at another suite (smoke runs all suites with one model load).
        Only the suite fields may differ; the HKV attach settings must match."""
        for k in ("model", "hot_window", "l2_slots", "cold_quant", "value_residual"):
            if getattr(cfg, k) != getattr(self.cfg, k):
                raise ValueError(f"cannot switch suites with a different {k}")
        self.cfg, self.out, self.log = cfg, out, log

    def build_item(self, task: str, idx: int) -> dict[str, Any]:
        tm = tasks_mod()
        if self.cfg.suite == "longgen":
            return tm.build_longgen_item(self.tokenizer, task, idx, self.cfg.target_tokens,
                                         task_max_new_tokens(task, self.cfg))
        if self.cfg.suite == "longbench":
            return self._lb_items[int(idx)]
        return bench58().build_ruler_item(task, target_tokens=self.cfg.target_tokens, sample_idx=idx, tokenizer=self.tokenizer)

    def count_prompt_tokens(self, prompt: str) -> int:
        formatted = bench58()._format_prompt_with_chat_template(self.tokenizer, prompt)
        return len(self.tokenizer.encode(formatted, add_special_tokens=False))

    def longbench_raw(self, cfg: SweepConfig, log: Callable[[str], None]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return load_longbench(cfg, log)

    def _prompt(self, item: dict[str, Any]) -> tuple[list[int], Optional[list[int]], Optional[str]]:
        """(prompt ids, watched gold positions or None, chat-formatted text or None)."""
        if item.get("prompt_ids") is not None:  # longgen: built token by token (script 54)
            return [int(t) for t in item["prompt_ids"]], [int(p) for p in item.get("watch_positions") or []], None
        formatted = bench58()._format_prompt_with_chat_template(self.tokenizer, item["prompt"])
        ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        return ids, ([] if item.get("suite") == "longbench" else None), formatted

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
        ids, watch, formatted = self._prompt(item)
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
            # needle: lines holding a gold value; longgen: the planted anchors the task needs;
            # longbench: none (gold is a choice letter)
            "needle_positions": watch if watch is not None else needle_positions(formatted or "", item["gold"], enc),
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
        # Base = what is resident before this run (weights, plus the stock model copy once it is
        # loaded); the peak is reset here too, so peak - base is what opening + decoding added.
        mx.clear_cache()
        base = mx_active_bytes(mx)
        mx.reset_peak_memory()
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
            mx_base_bytes=base,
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
        ids, _, _ = self._prompt(item)
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(model)
        ids_mx = mx.array([ids], dtype=mx.int32)
        step_s: list[float] = []
        try:
            mx.clear_cache()
            base = mx_active_bytes(mx)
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
        return {
            "prompt_tokens": len(ids),
            "prefill_s": prefill_s,
            "gen_tokens": len(tokens),
            "decode_steps": len(step_s),
            **decode_rates(step_s),
            "decode_step_s": step_s,
            "prediction": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "tokens": tokens,
            "memory": memory_fields(peak, base, rss.peak),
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
        self.items_prepared: list[dict[str, Any]] = []
        self.n_layers = 4
        self.n_kv = 2

    def describe(self) -> dict[str, Any]:
        return {"name": "fake", "family": "gqa", "python": platform.python_version()}

    def use(self, cfg: SweepConfig, out: Path, log: Callable[[str], None]) -> None:
        self.cfg, self.out = cfg, out

    def build_item(self, task: str, idx: int) -> dict[str, Any]:
        tm = tasks_mod()
        if self.cfg.suite == "longgen":
            return tm.build_longgen_item(WordTokenizer(), task, idx, self.cfg.target_tokens,
                                         task_max_new_tokens(task, self.cfg))
        if self.cfg.suite == "longbench":
            return self._lb_items[int(idx)]
        return bench58().build_ruler_item(task, target_tokens=512, sample_idx=idx, tokenizer=None) | {
            "target_tokens": self.cfg.target_tokens}

    def count_prompt_tokens(self, prompt: str) -> int:
        return len(WordTokenizer().encode(prompt))

    def longbench_raw(self, cfg: SweepConfig, log: Callable[[str], None]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if cfg.longbench_data:
            return tasks_mod().load_json_file(Path(cfg.longbench_data)), {"path": str(cfg.longbench_data), "fake": True}
        return fake_longbench_raw(), {"path": None, "fake": True}

    def prepare(self, sid: str, item: dict[str, Any]) -> dict[str, Any]:
        marker = self.out / "sessions" / sid / "prefill.json"
        info = read_json(marker)
        if isinstance(info, dict):
            return {**info, "reused": True}
        self.prefills.append(sid)
        self.items_prepared.append(item)
        watch = ([] if item.get("suite") == "longbench" else
                 list(item.get("watch_positions") or [16, 17, 18, 40]))
        n_prompt = len(item["prompt_ids"]) if item.get("prompt_ids") is not None else self.cfg.target_tokens
        info = {"prompt_tokens": n_prompt, "prefill_s": 1.5, "save_s": 0.1, "first_token": 7,
                "needle_positions": watch, "mx_peak_gib": 1.0, "rss_peak_gib": 2.0, "session_bytes": 1234}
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
            st.l4_archives = [type("Arch", (), {"total_bytes_read": 0, "total_read_ms": 0.0, "box_block_size": 16})()
                              for _ in range(self.n_kv)]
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
                        a.total_read_ms += 0.5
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
            io={"sys_read_bytes": 0, "proc_read_ops": 0}, evicted_files=0, mx_base_bytes=2**29,
            drift=drift_summary(drift_rows, policy_layers(states), [p.tau for p in policies]) if policies else None,
        )

    def stock(self, sid: str, item: dict[str, Any], *, max_new_tokens: int) -> dict[str, Any]:
        if (sid, "stock") in self.fail_on:
            raise RuntimeError(f"injected failure {sid} stock")
        self.decodes.append((sid, -1, False))
        if item.get("suite") == "longgen":  # the stock arm "answers" with script 54's gold outputs
            b54 = tasks_mod().bench54()
            pred = {"code_gen": b54._GOLD_TASK1_OUTPUT, "multihop_correction": b54._GOLD_TASK2_OUTPUT,
                    "cross_section_runbook": b54._GOLD_TASK3_OUTPUT}[item["task"]]
        elif item.get("suite") == "longbench":
            pred = f"The correct answer is ({item['gold'][0]})"
        else:
            pred = " ".join(item["gold"])
        return {"prompt_tokens": self.cfg.target_tokens, "prefill_s": 2.0, "gen_tokens": 3, "decode_steps": 2,
                **decode_rates([0.05, 0.02]), "prediction": pred, "tokens": [1, 2, 3],
                "memory": memory_fields(3 * 2**30, 2**30, 4 * 2**30)}

    def release(self, sid: str) -> None:
        self.released.append(sid)
        shutil.rmtree(self.out / "sessions" / sid, ignore_errors=True)


class WordTokenizer:
    """Deterministic stand-in tokenizer (one id per word / symbol, crc32-based); no chat template."""

    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + zlib.crc32(p.encode()) % 50000 for p in re.findall(r"\w+|[^\w\s]|\n", text)]


def fake_longbench_raw() -> list[dict[str, Any]]:
    """Small LongBench v2 lookalike for --dry-run: 3 domains, easy + hard, and two items that are too
    long for the dry-run budget (the length filter must drop them)."""
    raw = []
    for d, dom in enumerate(("Single-Document QA", "Multi-Document QA", "Code Repository Understanding")):
        for k, (diff, words) in enumerate((("easy", 600), ("hard", 900), ("hard", 50000))):
            raw.append({"_id": f"fake{d}{k}", "domain": dom, "sub_domain": "fake", "difficulty": diff,
                        "length": "short", "context": " ".join(f"w{(d * 7 + i) % 97}" for i in range(words)),
                        "question": f"Which option is right for item {d}{k}?", "choice_A": "alpha",
                        "choice_B": "bravo", "choice_C": "charlie", "choice_D": "delta", "answer": "ABCD"[(d + k) % 4]})
    return raw


def resolve_longbench_path(cfg: SweepConfig) -> Optional[Path]:
    """--longbench-data, else <models dir>/longbench-v2/data.json next to --model, else under --models-dir."""
    tm = tasks_mod()
    if cfg.longbench_data:
        return Path(cfg.longbench_data).expanduser()
    cands = []
    model_dir = Path(cfg.model).expanduser()
    if model_dir.is_dir():
        cands.append(model_dir.parent / "longbench-v2" / tm.LONGBENCH_FILE)
    if cfg.models_dir:
        cands.append(Path(cfg.models_dir).expanduser() / "longbench-v2" / tm.LONGBENCH_FILE)
    for c in cands:
        if c.is_file():
            return c
    return None


def load_longbench(cfg: SweepConfig, log: Callable[[str], None]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tm = tasks_mod()
    path = resolve_longbench_path(cfg)
    if path is None:
        from huggingface_hub import hf_hub_download

        log(f"LongBench v2 data not found locally; downloading {tm.LONGBENCH_REPO}@{tm.LONGBENCH_REVISION[:12]} "
            f"({tm.LONGBENCH_BYTES / 2**20:.0f} MiB) to the Hugging Face cache ...")
        path = Path(hf_hub_download(repo_id=tm.LONGBENCH_REPO, filename=tm.LONGBENCH_FILE, repo_type="dataset",
                                    revision=tm.LONGBENCH_REVISION))
    if not path.is_file():
        raise SystemExit(f"LongBench v2 data file not found: {path}")
    sha = tm.file_sha256(path)
    if sha != tm.LONGBENCH_SHA256:
        log(f"WARNING: {path} has sha256 {sha}, expected {tm.LONGBENCH_SHA256} (revision {tm.LONGBENCH_REVISION}); "
            f"results may not match other runs.")
    log(f"LongBench v2 data: {path} (sha256 {'ok' if sha == tm.LONGBENCH_SHA256 else 'MISMATCH'})")
    raw = tm.load_json_file(path)
    return raw, {"path": str(path), "sha256": sha, "sha256_ok": sha == tm.LONGBENCH_SHA256,
                 "repo": tm.LONGBENCH_REPO, "revision": tm.LONGBENCH_REVISION}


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
    if which in ("all", "data"):
        from huggingface_hub import hf_hub_download

        tm = tasks_mod()
        dest = models_dir / "longbench-v2"
        log(f"Downloading dataset {tm.LONGBENCH_REPO}@{tm.LONGBENCH_REVISION[:12]} ({tm.LONGBENCH_BYTES / 2**20:.0f} MiB) -> {dest}")
        p = Path(hf_hub_download(repo_id=tm.LONGBENCH_REPO, filename=tm.LONGBENCH_FILE, repo_type="dataset",
                                 revision=tm.LONGBENCH_REVISION, local_dir=str(dest)))
        sha = tm.file_sha256(p)
        if sha != tm.LONGBENCH_SHA256:
            log(f"ERROR: {p} sha256 {sha} != expected {tm.LONGBENCH_SHA256}")
            return 1
        log(f"LongBench v2 data ready: {p} (sha256 ok)")
    log("Models ready.")
    return 0


def dry_config(suite: str) -> SweepConfig:
    cfg = smoke_config(parse_args(["--dry-run"]), suite)
    cfg.mode = "dry-run"
    cfg.ris = (1, 8, 16)
    cfg.drift_caps = (16,)
    if suite == "longgen":
        cfg.n_items = 2  # one code_gen + one multihop_correction item
        cfg.tasks = tasks_mod().LONGGEN_DEFAULT_TASKS
    elif suite == "longbench":
        cfg.n_items = 4  # round-robin over the 3 fake domains
    return cfg


def _dry_suite(root: Path, suite: str) -> dict[str, Any]:
    """One suite against FakeBackend, then a rerun that must skip everything."""
    cfg = dry_config(suite)
    log = Log(root / "bench.log")
    b1 = FakeBackend(cfg, root)
    rep = run_sweep(b1, cfg, root, log)
    b2 = FakeBackend(cfg, root)
    rep2 = run_sweep(b2, cfg, root, log)
    n_plan = len(b1.plan(cfg, root, lambda m: None))
    problems = [p for r in rep["results"] for p in validate_result(r)]
    checks: dict[str, Any] = {
        "results": rep["n_results"],
        "expected_results": n_plan * len(plan_arms(cfg)),
        "drift_arm_ok": all(r.get("tau") is not None and r.get("drift") and r["drift"]["per_step"]
                            and r["refresh"]["refresh_causes"].get("drift", 0) > 0
                            for r in rep["results"] if r.get("policy") == "drift"),
        "drift_results": sum(1 for r in rep["results"] if r.get("policy") == "drift"),
        "schema_problems": problems,
        "rerun_skipped_everything": not b2.prefills and not b2.decodes,
        "prefill_once_per_sample": len(b1.prefills) == n_plan,
        "ri1_kl_zero": all(r["kl"]["kl_mean"] == 0.0 for r in rep["results"] if r["refresh_interval"] == 1),
        "ri1_traces_ok": all((r.get("trace") or {}).get("status") == "ok"
                             and (suite == "longbench" or r["gold_in_working_set"]["mean"] is not None)
                             for r in rep["results"] if r["refresh_interval"] == 1),
        "stock_results": sum(1 for r in rep["stock_full_kv"] if r.get("status") == "ok"),
        "trace_files": sorted(str(p.relative_to(root)) for p in (root / "traces").rglob("*") if p.is_file()),
        "outputs": sorted(p.name for p in root.iterdir() if p.is_file()),
    }
    ok = (n_plan > 0 and checks["results"] == checks["expected_results"] and not problems
          and checks["rerun_skipped_everything"] and checks["prefill_once_per_sample"] and checks["ri1_kl_zero"]
          and checks["ri1_traces_ok"] and checks["stock_results"] == n_plan and rep2["n_results"] == rep["n_results"]
          and checks["drift_arm_ok"] and checks["drift_results"] == n_plan * len(cfg.drift_caps))
    if suite != "needle":
        graded = all(isinstance(r.get("grade"), dict) and r["grade"].get("checks") for r in rep["results"])
        stock_full = all(r.get("score") == 1.0 for r in rep["stock_full_kv"])  # fake stock = gold answers
        checks.update({"graded": graded, "stock_gold_scores_1": stock_full,
                       "summary_by_check": "summary_by_check.csv" in checks["outputs"]})
        ok = ok and graded and stock_full and checks["summary_by_check"]
    if suite == "longbench":
        sel = read_json(root / "longbench_selection.json") or {}
        toks = [s["prompt_tokens"] for s in sel.get("items", [])]
        checks["longbench_fit"] = bool(toks) and max(toks) <= cfg.target_tokens
        ok = ok and checks["longbench_fit"]
    return {"ok": bool(ok), **checks}


def run_dry(out: Optional[Path]) -> dict[str, Any]:
    """Every suite through the full pipeline on the fake backend (one subdirectory per suite)."""
    tmp_ctx = tempfile.TemporaryDirectory(prefix="hkv_prefetch_dry_") if out is None else None
    root = Path(tmp_ctx.name) if tmp_ctx is not None else out
    assert root is not None
    try:
        suites = {s: _dry_suite(root / s, s) for s in SUITES}
        return {"dry_run_ok": all(v["ok"] for v in suites.values()), "suites": suites}
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HorizonKV prefetch baseline: MLX decode sweep over refresh_interval.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true",
                      help="Tiny model, short prompts, RI 1 and 8 (setup check); all three suites unless --suite.")
    mode.add_argument("--dry-run", action="store_true", help="No MLX: run every suite on a fake backend and self-check.")
    mode.add_argument("--fetch-models", choices=("smoke", "full", "all", "data"),
                      help="Download pinned model snapshots (all/data: also the pinned LongBench v2 data.json) and exit.")
    ap.add_argument("--suite", choices=SUITES, default=None,
                    help="needle (RULER NIAH, the default for a full run), longgen (~512-token graded answers over a "
                         "~128K document) or longbench (LongBench v2 items that fit the window). Each suite needs its "
                         "own --out. Default with --smoke: all three, one subdirectory each.")
    ap.add_argument("--longgen-items", type=int, default=None, help="longgen prompts (default 4: 2 tasks x sample 0,1; smoke 1).")
    ap.add_argument("--longgen-tasks", nargs="+", default=None, choices=("code_gen", "multihop_correction", "cross_section_runbook"),
                    help="longgen tasks (default code_gen multihop_correction; smoke multihop_correction).")
    ap.add_argument("--longbench-items", type=int, default=None, help="LongBench v2 items (default 8; smoke 1).")
    ap.add_argument("--longbench-min-tokens", type=int, default=None,
                    help="Shortest LongBench v2 prompt to use (default 64000; smoke 0). The longest is --target-tokens.")
    ap.add_argument("--longbench-data", type=str, default=None,
                    help="Path to LongBench v2 data.json (default: <models dir>/longbench-v2/data.json from --fetch-models).")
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
    return run_suites(args, argv, lambda cfg, out, log: MLXBackend(cfg, out, log))


def default_out(mode: str, suites: Sequence[str]) -> Path:
    if len(suites) == 1 and suites[0] != "needle":
        return Path(f"bench_out/prefetch_{mode}_{suites[0]}")
    return Path(f"bench_out/prefetch_{mode}")


def report_exit_code(report: dict[str, Any]) -> int:
    """0 all done; 2 some runs failed; 3 stopped at the time budget (rerun to continue)."""
    if report.get("stopped_for_time_budget"):
        return 3
    return 2 if any(r.get("status") != "ok" for r in report["results"]) else 0


def run_suites(args: argparse.Namespace, argv: Optional[Sequence[str]],
               make_backend: Callable[[SweepConfig, Path, Callable[[str], None]], Backend]) -> int:
    """Run the selected suites one after another with one model load. Each suite writes to its
    own directory, so a failed suite never touches the results of another."""
    suites = suites_to_run(args)
    mode = "smoke" if args.smoke else "full"
    root = Path(args.out).expanduser() if args.out else default_out(mode, suites)
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        git_sha = "unknown"
    backend: Optional[Backend] = None
    codes: dict[str, int] = {}
    outs: list[Path] = []
    for suite in suites:
        cfg = smoke_config(args, suite) if args.smoke else full_config(args, suite)
        out = suite_out(root, suite, len(suites))
        outs.append(out)
        log = Log(out / "bench.log")
        log(f"hamon_prefetch_bench start [{suite}]: argv={list(argv) if argv is not None else sys.argv[1:]}")
        log(f"git {git_sha}")
        try:
            if backend is None:
                backend = make_backend(cfg, out, log)
            else:
                backend.use(cfg, out, log)  # type: ignore[attr-defined]
            codes[suite] = report_exit_code(run_sweep(backend, cfg, out, log))
        except (Exception, SystemExit) as exc:
            if backend is None:
                raise
            log(f"[{suite}] suite FAILED: {exc!r}\n{traceback.format_exc()}")
            codes[suite] = 2
    for out in outs:
        shutil.rmtree(out / "work", ignore_errors=True)
    if len(suites) > 1:
        Log(None)(f"Suites finished: {codes} (0 = done, 2 = failed runs, 3 = time budget; see each <out>/<suite>/bench.log)")
    vals = set(codes.values())
    return 3 if 3 in vals else (2 if 2 in vals else 0)


if __name__ == "__main__":
    raise SystemExit(main())
