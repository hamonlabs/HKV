#!/usr/bin/env python3
"""Pick the drift threshold tau per layer, offline, from RI=1 traces of the prefetch benchmark.

Input: an output folder of `scripts/hamon_prefetch_bench.py` that ran RI=1. For every sample it
holds `traces/<sample>/ri001_queries.npz` (mean pre-RoPE query per KV group, per decode step and
layer) and `traces/<sample>/ri001_block_ids.jsonl.gz` (cold blocks RI=1 selected at every step).

At RI=1 the working set is rebuilt every step, so the block ids of step t are what the engine
would have wanted at step t. This script replays `DriftPolicy` per layer on those traces:

  - it walks the decode steps with the policy's exact rule (refresh if drift(t-1) > tau or
    age >= cap; drift = max over groups of 1 - cosine(query, query at the last refresh));
  - between refreshes the engine keeps the blocks of the last refresh, so at each step it
    measures overlap = |blocks(last refresh) & blocks(t)| / |blocks(t)| (mean over groups);
  - a step is "stale" when overlap < --min-overlap (default 0.8, i.e. the block set lost 20%).

For each layer it picks the LARGEST tau on the grid (fewest refreshes) whose stale-step share on
the tuning samples is at most --max-stale (default 0.05). With --target-interval N it instead
picks the tau whose mean refresh interval is closest to N (used to calibrate a default tau that
fires about as often as fixed refresh_interval N, e.g. on smoke traces).

Overfitting guard: tuning uses only odd sample_idx (`--split odd`, the default); the report also
shows even samples, which is where Phase 3 results are reported. `--split all` exists for smoke
runs that have a single sample.

Output: a tau JSON (`--out`) that `hamon_prefetch_bench.py --tau-file` reads, with the selection
criteria and per-layer stats. CPU only (numpy), no MLX needed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from palimpsest.mlx_x0.refresh_policy import TAU_FORMAT  # noqa: E402

# Drift lies in [0, 2]; 1.0 (a group's query turned 90 degrees) is the useful top end.
DEFAULT_GRID = tuple(round(float(x), 3) for x in np.linspace(0.01, 1.0, 100))


# ------------------------------------------------------------------------------ loading


class SampleTrace:
    """RI=1 traces of one sample: queries[step][layer] (G, D) and blocks[step][layer] list of sets."""

    def __init__(self, sid: str, sample_idx: int, steps: list[int], layers: list[int],
                 queries: np.ndarray, blocks: dict[tuple[int, int], list[set[int]]]) -> None:
        self.sid = sid
        self.sample_idx = int(sample_idx)
        self.steps = steps
        self.layers = layers
        self.queries = queries  # (S, L, G, D) float32, NaN where missing
        self.blocks = blocks


def _sample_idx(sid: str, result: Optional[dict[str, Any]]) -> int:
    if isinstance(result, dict) and "sample_idx" in result:
        return int(result["sample_idx"])
    m = re.search(r"-s(\d+)$", sid)
    if not m:
        raise ValueError(f"cannot tell the sample_idx of {sid!r}")
    return int(m.group(1))


def load_traces(root: Path) -> list[SampleTrace]:
    out: list[SampleTrace] = []
    for tdir in sorted((root / "traces").glob("*")):
        qf, bf = tdir / "ri001_queries.npz", tdir / "ri001_block_ids.jsonl.gz"
        if not (qf.exists() and bf.exists()):
            continue
        sid = tdir.name
        res_path = root / "results" / "ri001" / f"{sid}.json"
        result = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
        with np.load(qf) as z:
            q = np.asarray(z["queries"], dtype=np.float32)
            steps = [int(s) for s in z["steps"]]
            layers = [int(l) for l in z["layers"]]
        blocks: dict[tuple[int, int], list[set[int]]] = {}
        with gzip.open(bf, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    blocks[(int(row["step"]), int(row["layer"]))] = [set(int(b) for b in g) for g in row["groups"]]
        out.append(SampleTrace(sid, _sample_idx(sid, result), steps, layers, q, blocks))
    return out


# ------------------------------------------------------------------------------ replay


def drift(q: np.ndarray, ref: np.ndarray, eps: float = 1e-6) -> float:
    """Same maths as DriftPolicy.drift: max over groups of 1 - cosine."""
    dot = (q * ref).sum(axis=-1)
    cos = dot / (np.sqrt((q * q).sum(axis=-1)) * np.sqrt((ref * ref).sum(axis=-1)) + eps)
    return float((1.0 - cos).max())


def overlap(ref: Sequence[set[int]], cur: Sequence[set[int]]) -> float:
    vals = []
    for r, c in zip(ref, cur):
        vals.append(1.0 if not c else len(r & c) / len(c))
    return float(np.mean(vals)) if vals else 1.0


def replay_layer(tr: SampleTrace, li: int, tau: float, cap: int, min_overlap: float,
                 memo: Optional[dict[tuple[int, int], float]] = None) -> dict[str, Any]:
    """Run DriftPolicy's rule on one layer of one sample. Step 0 builds the working set (the engine
    refreshes on the first decode step after a session load)."""
    memo = {} if memo is None else memo
    layer = tr.layers[li]
    n = len(tr.steps)
    ref_i = 0
    age = 1
    pending: Optional[float] = None
    refreshes = 1
    causes = {"drift": 0, "cap": 0}
    stale = 0
    measured = 0
    for i in range(1, n):
        if pending is not None and pending > tau:
            cause: Optional[str] = "drift"
        elif age >= cap:
            cause = "cap"
        else:
            cause = None
        pending = None
        if cause is not None:
            ref_i, age = i, 0
            refreshes += 1
            causes[cause] += 1
        else:
            pending = drift(tr.queries[i, li], tr.queries[ref_i, li])
        age += 1
        key = (ref_i, i)
        if key not in memo:
            cur = tr.blocks.get((tr.steps[i], layer))
            ref = tr.blocks.get((tr.steps[ref_i], layer))
            memo[key] = np.nan if cur is None or ref is None else overlap(ref, cur)
        ov = memo[key]
        if not np.isnan(ov):
            measured += 1
            stale += int(ov < min_overlap)
    return {"steps": n, "refreshes": refreshes, "causes": causes, "stale_steps": stale, "measured_steps": measured}


def _aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    steps = sum(r["steps"] for r in rows)
    refs = sum(r["refreshes"] for r in rows)
    meas = sum(r["measured_steps"] for r in rows)
    return {
        "samples": len(rows),
        "steps": steps,
        "refreshes": refs,
        "drift_refreshes": sum(r["causes"]["drift"] for r in rows),
        "cap_refreshes": sum(r["causes"]["cap"] for r in rows),
        "mean_refresh_interval": (steps / refs) if refs else None,
        "stale_share": (sum(r["stale_steps"] for r in rows) / meas) if meas else None,
    }


def sweep(traces: Sequence[SampleTrace], layer: int, grid: Sequence[float], cap: int,
          min_overlap: float) -> dict[float, dict[str, Any]]:
    memos = {t.sid: {} for t in traces}
    out = {}
    for tau in grid:
        rows = [replay_layer(t, t.layers.index(layer), tau, cap, min_overlap, memos[t.sid])
                for t in traces if layer in t.layers]
        out[float(tau)] = _aggregate(rows)
    return out


def choose(stats: dict[float, dict[str, Any]], *, max_stale: float, target_interval: Optional[float]) -> tuple[float, str]:
    taus = sorted(stats)
    if target_interval is not None:
        def dist(t: float) -> float:
            m = stats[t]["mean_refresh_interval"]
            return abs(m - target_interval) if m is not None else float("inf")
        best = min(dist(t) for t in taus)
        return max(t for t in taus if dist(t) == best), f"mean refresh interval closest to {target_interval:g}"
    ok = [t for t in taus if stats[t]["stale_share"] is not None and stats[t]["stale_share"] <= max_stale]
    if ok:
        return max(ok), f"largest tau with stale share <= {max_stale:g}"
    return taus[0], f"no tau met stale share <= {max_stale:g}; smallest grid value"


# A drift arm whose layers refresh about this often or more is close to RI=1 in speed.
LOW_INTERVAL_WARN = 4.0


def runtime_warnings(per_layer: dict[str, Any]) -> list[str]:
    """Warn when the chosen tau makes the drift arms refresh almost every step: the benchmark's
    runtime estimate and time budget assume a drift arm runs about as fast as fixed RI = cap."""
    low = sorted((int(l) for l, st in per_layer.items()
                  if st["tune"]["mean_refresh_interval"] is not None
                  and st["tune"]["mean_refresh_interval"] < LOW_INTERVAL_WARN), key=int)
    if not low:
        return []
    return [f"low tau: layers {low} refresh about every {LOW_INTERVAL_WARN:g} steps or more often on the tuning "
            f"samples, so each drift arm can run close to RI=1 speed and a suite can pass its time budget. "
            f"The benchmark then stops cleanly (exit code 3); rerun the same command and it resumes."]


def split(traces: Sequence[SampleTrace], which: str) -> list[SampleTrace]:
    if which == "all":
        return list(traces)
    want = 1 if which == "odd" else 0
    return [t for t in traces if t.sample_idx % 2 == want]


def run(root: Path, *, cap: int, min_overlap: float, max_stale: float, target_interval: Optional[float],
        grid: Sequence[float], tune_split: str, global_tau: bool) -> dict[str, Any]:
    traces = load_traces(root)
    if not traces:
        raise SystemExit(f"no RI=1 traces (ri001_queries.npz + ri001_block_ids.jsonl.gz) under {root / 'traces'}")
    tune = split(traces, tune_split)
    if not tune:
        raise SystemExit(f"no samples in split {tune_split!r} (sample_idx: {sorted({t.sample_idx for t in traces})}); "
                         "use --split all for a single-sample run")
    held_out = [t for t in traces if t not in tune]
    layers = sorted({l for t in tune for l in t.layers})
    crit = dict(max_stale=max_stale, target_interval=target_interval)

    per_layer: dict[str, Any] = {}
    if global_tau:
        merged: dict[float, list[dict[str, Any]]] = {}
        for layer in layers:
            for tau, agg in sweep(tune, layer, grid, cap, min_overlap).items():
                merged.setdefault(tau, []).append(agg)
        combined = {}
        for tau, aggs in merged.items():
            steps = sum(a["steps"] for a in aggs)
            refs = sum(a["refreshes"] for a in aggs)
            stale = [a["stale_share"] for a in aggs if a["stale_share"] is not None]
            combined[tau] = {"mean_refresh_interval": steps / refs if refs else None,
                             "stale_share": max(stale) if stale else None}  # worst layer must pass
        default, rule = choose(combined, **crit)
        chosen = {layer: default for layer in layers}
    else:
        chosen = {}
        rule = ""
        for layer in layers:
            chosen[layer], rule = choose(sweep(tune, layer, grid, cap, min_overlap), **crit)
        default = float(np.median(list(chosen.values())))

    for layer in layers:
        tau = chosen[layer]
        per_layer[str(layer)] = {
            "tau": tau,
            "tune": _aggregate([replay_layer(t, t.layers.index(layer), tau, cap, min_overlap)
                                for t in tune if layer in t.layers]),
            "held_out": _aggregate([replay_layer(t, t.layers.index(layer), tau, cap, min_overlap)
                                    for t in held_out if layer in t.layers]) if held_out else None,
        }
    return {
        "format": TAU_FORMAT,
        "default": float(default),
        "warnings": runtime_warnings(per_layer),
        "per_layer": {} if global_tau else {str(l): float(chosen[l]) for l in layers},
        "selection": {
            "rule": rule,
            "mode": "global" if global_tau else "per_layer",
            "cap": int(cap),
            "min_overlap": float(min_overlap),
            "max_stale": float(max_stale),
            "target_interval": target_interval,
            "grid": [float(g) for g in grid],
            "split": tune_split,
            "tuned_on": sorted(t.sid for t in tune),
            "held_out": sorted(t.sid for t in held_out),
        },
        "stats": per_layer,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pick per-layer drift tau from RI=1 prefetch-benchmark traces.")
    ap.add_argument("--traces", required=True, help="Output folder of hamon_prefetch_bench.py with RI=1 traces.")
    ap.add_argument("--out", required=True, help="Where to write the tau JSON (for --tau-file).")
    ap.add_argument("--cap", type=int, default=128,
                    help="Cap used in the replay (default 128: the arm where tau does the most work).")
    ap.add_argument("--min-overlap", type=float, default=0.8, help="Block-set overlap below which a step is stale.")
    ap.add_argument("--max-stale", type=float, default=0.05, help="Allowed share of stale steps per layer.")
    ap.add_argument("--target-interval", type=float, default=None,
                    help="Instead: pick tau whose mean refresh interval is closest to this (e.g. 8).")
    ap.add_argument("--split", choices=("odd", "even", "all"), default="odd",
                    help="Samples to tune on (default odd sample_idx; report on even).")
    ap.add_argument("--global", dest="global_tau", action="store_true", help="One tau for all layers.")
    ap.add_argument("--grid", type=float, nargs="+", default=None, help="Candidate tau values.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = parse_args(argv)
    rep = run(Path(a.traces).expanduser(), cap=max(1, a.cap), min_overlap=a.min_overlap, max_stale=a.max_stale,
              target_interval=a.target_interval, grid=tuple(sorted(a.grid)) if a.grid else DEFAULT_GRID,
              tune_split=a.split, global_tau=a.global_tau)
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    tmp.replace(out)
    sel = rep["selection"]
    print(f"tau written to {out}: default {rep['default']:g}, {len(rep['per_layer']) or 'no'} per-layer values "
          f"({sel['rule']}; cap {sel['cap']}, tuned on {len(sel['tuned_on'])} samples, "
          f"{len(sel['held_out'])} held out)")
    for layer, st in rep["stats"].items():
        t, h = st["tune"], st["held_out"] or {}
        print(f"  layer {layer:>3}: tau {st['tau']:<6g} tune interval={_f(t['mean_refresh_interval'])} "
              f"stale={_f(t['stale_share'])} | held-out interval={_f(h.get('mean_refresh_interval'))} "
              f"stale={_f(h.get('stale_share'))}")
    for w in rep["warnings"]:
        print(f"WARNING: {w}")
    return 0


def _f(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.3g}"


if __name__ == "__main__":
    raise SystemExit(main())
