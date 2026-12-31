"""Opt-in recorder for decode-time cold-tier (L4) refreshes on the MLX GQA path.

OFF by default. `X0LayerState.forward_chunk` checks the module-level `_ACTIVE`
slot only on steps where it already refreshes its L4 working set, so with no
recorder installed the decode path is unchanged (one attribute read per
refreshing layer).

When a `RefreshRecorder` is installed (see `recording()`), every refresh during
a marked decode step records:

  - wall time blocked on the refresh (cold-block selection + NVMe/SSD reads +
    residual), measured after `mx.eval` of the step's query so earlier lazy GPU
    work is not counted as refresh time;
  - logical bytes read from the cold tier (sum of `GroupL4Archive.total_bytes_read`
    deltas) and the time spent in those reads (`GroupL4Archive.total_read_ms` deltas),
    so the wait splits into I/O and the rest (selection, host copies, residual);
  - the number of selected cold token positions (cheap: set sizes only);
  - optionally the selected cold block ids per KV group
    (`position // box_block_size`). Converting the position sets to block ids costs
    milliseconds per refreshing step, so it only runs when block ids are captured or
    positions are watched (the untimed trace pass), never in timed runs;
  - optionally the mean pre-RoPE query per KV group (`q_raw` as passed to
    `forward_chunk`, averaged over the query heads that share the group);
  - the refresh cause (`interval`, `hot_window`, `new_chunk`, `empty`, `drift` / `cap`
    under the drift policy, or `every_step` on the generic path that queries the cold
    tier every step);
  - optionally, for a diagnostic list of watched token positions (e.g. a needle),
    the share held in sinks / hot ring / L1-med / L2 / selected cold blocks.
    Watched positions are only read here; they never reach the selection logic.

This module does not import MLX at import time so it can be unit-tested on
hosts without Apple Silicon.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

_ACTIVE: Optional["RefreshRecorder"] = None


def active() -> Optional["RefreshRecorder"]:
    """Return the installed recorder, or None (the default)."""
    return _ACTIVE


def install(recorder: Optional["RefreshRecorder"]) -> None:
    global _ACTIVE
    _ACTIVE = recorder


def uninstall() -> None:
    install(None)


@contextlib.contextmanager
def recording(recorder: "RefreshRecorder") -> Iterator["RefreshRecorder"]:
    """Install `recorder` for the duration of the block, then restore the previous slot."""
    prev = _ACTIVE
    install(recorder)
    try:
        yield recorder
    finally:
        install(prev)


def _default_sync(*arrays: Any) -> None:
    items = [a for a in arrays if a is not None]
    if not items:
        return
    import mlx.core as mx  # deferred: only reached when a recorder is installed on MLX

    mx.eval(*items)


def _archive_bytes(state: Any) -> int:
    total = 0
    for a in getattr(state, "l4_archives", None) or ():
        if a is not None:
            total += int(getattr(a, "total_bytes_read", 0))
    return total


def _archive_read_ms(state: Any) -> float:
    total = 0.0
    for a in getattr(state, "l4_archives", None) or ():
        if a is not None:
            total += float(getattr(a, "total_read_ms", 0.0))
    return total


def _n_positions(p: Any) -> int:
    if p is None:
        return 0
    size = getattr(p, "size", None)
    if isinstance(size, (int, np.integer)):
        return int(size)
    try:
        return len(p)
    except TypeError:
        return 0


def _block_size(state: Any) -> int:
    for a in getattr(state, "l4_archives", None) or ():
        if a is not None:
            return max(1, int(getattr(a, "box_block_size", 16)))
    cfg = getattr(getattr(state, "cfg", None), "l4_cfg", None)
    return max(1, int(getattr(cfg, "box_block_size", 16) or 16))


def _to_numpy(x: Any) -> np.ndarray:
    return np.asarray(x)


def _pos_array(x: Any) -> np.ndarray:
    if x is None:
        return np.zeros(0, dtype=np.int64)
    try:
        return np.asarray(x).astype(np.int64).reshape(-1)
    except Exception:
        return np.zeros(0, dtype=np.int64)


def gold_share(state: Any, watch: np.ndarray, cold_groups: Sequence[Optional[np.ndarray]]) -> float:
    """Mean over KV groups of the share of `watch` positions held in sinks, hot ring, L1-med,
    L2 (episodic + heavy-hitter) or the selected cold blocks of that group."""
    n_kv = int(getattr(state, "n_kv", max(1, len(cold_groups))))
    shared = [np.arange(int(getattr(state, "n_sink", 0)), dtype=np.int64),
              _pos_array(getattr(state, "ring_pos", None)),
              _pos_array(getattr(state, "med_pos", None))]
    ep = getattr(state, "ep_pos", None) or []
    hh = getattr(state, "hh_pos", None) or []
    shares = []
    for g in range(n_kv):
        parts = list(shared)
        if g < len(ep):
            parts.append(_pos_array(ep[g]))
        if g < len(hh):
            parts.append(_pos_array(hh[g]))
        if g < len(cold_groups) and cold_groups[g] is not None:
            parts.append(_pos_array(cold_groups[g]))
        held = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        shares.append(float(np.isin(watch, held).mean()))
    return float(np.mean(shares)) if shares else 0.0


class RefreshRecorder:
    """Collects per-(decode step, layer) refresh records. Create one per decode run."""

    def __init__(
        self,
        *,
        capture_block_ids: bool = False,
        capture_queries: bool = False,
        watch_positions: Optional[Sequence[int]] = None,
        sync: Optional[Callable[..., None]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.capture_block_ids = bool(capture_block_ids)
        self.capture_queries = bool(capture_queries)
        self._sync = sync if sync is not None else _default_sync
        self._clock = clock
        self._layer_of: dict[int, int] = {}
        self._open: dict[int, tuple[float, int, float, Any, str, str]] = {}
        self.watch_positions: Optional[np.ndarray] = (
            None if watch_positions is None else np.unique(np.asarray(watch_positions, dtype=np.int64))
        )
        self.gold_in_ws: dict[tuple[int, int], float] = {}
        self.step: Optional[int] = None
        self.events: list[dict[str, Any]] = []
        self.block_ids: dict[tuple[int, int], list[list[int]]] = {}
        self.queries: dict[tuple[int, int], np.ndarray] = {}

    # --- wiring -----------------------------------------------------------

    def bind(self, caches: Sequence[Any]) -> int:
        """Map each cache's `layer_state` to its model layer index. Returns layers bound."""
        n = 0
        for i, c in enumerate(caches):
            st = getattr(c, "layer_state", None)
            if st is None:
                continue
            self._layer_of[id(st)] = int(getattr(c, "layer_idx", i))
            n += 1
        return n

    def start_step(self, step: int) -> None:
        """Mark the start of decode step `step`; refreshes outside marked steps are ignored."""
        self.step = int(step)

    def stop(self) -> None:
        self.step = None
        self._open.clear()

    def _layer(self, state: Any) -> int:
        key = id(state)
        if key not in self._layer_of:
            self._layer_of[key] = 10_000 + len(self._layer_of)  # unbound state: stable synthetic id
        return self._layer_of[key]

    # --- engine hooks -----------------------------------------------------

    def refresh_begin(self, state: Any, q_rot: Any, q_raw: Any = None, path: str = "flash") -> None:
        if self.step is None:
            return
        # Cause: the working set aged out ("interval"), or it was empty because the engine
        # cleared it ("hot_window" promotion overlap, "new_chunk" multi-token chunk) or never
        # had one ("empty", e.g. right after a session load). The generic path queries every step.
        # With a working set present, the refresh policy decided: `interval` (FixedPolicy),
        # or `drift` / `cap` (DriftPolicy, see refresh_policy.py).
        if path == "generic":
            cause = "every_step"
        elif getattr(state, "_l4_cache", None) is not None:
            cause = getattr(getattr(state, "refresh_policy", None), "last_cause", None) or "interval"
        else:
            cause = getattr(state, "_l4_clear_cause", None) or "empty"
        try:
            state._l4_clear_cause = None
        except Exception:
            pass
        self._sync(q_rot, q_raw if self.capture_queries else None)
        q_keep = q_raw if self.capture_queries else None
        self._open[id(state)] = (self._clock(), _archive_bytes(state), _archive_read_ms(state), q_keep, str(path), cause)

    def refresh_end(self, state: Any, positions: Optional[Sequence[Any]] = None) -> None:
        if self.step is None:
            return
        opened = self._open.pop(id(state), None)
        if opened is None:
            return
        t0, b0, r0, q_raw, path, cause = opened
        wait_s = self._clock() - t0
        nbytes = max(0, _archive_bytes(state) - b0)
        read_ms = max(0.0, _archive_read_ms(state) - r0)
        layer = self._layer(state)
        step = int(self.step)
        raw = list(positions) if positions is not None else list(getattr(state, "_l4_cache_pos_sets", None) or ())
        n_tokens = int(sum(_n_positions(p) for p in raw))
        watching = self.watch_positions is not None and self.watch_positions.size > 0

        # Timed runs stop at the cheap counters above. The position -> block id conversion
        # below runs only for trace capture; otherwise it would land inside the timed decode
        # step on every refreshing step.
        n_blocks: Optional[int] = None
        pos_groups: list[Optional[np.ndarray]] = []
        groups: list[list[int]] = []
        if self.capture_block_ids or watching:
            if positions is not None:
                pos_groups = [None if p is None else _to_numpy(p).reshape(-1) for p in raw]
            else:
                pos_groups = [np.fromiter(s, dtype=np.int64, count=len(s)) if s else None for s in raw]
            bsz = _block_size(state)
            for p in pos_groups:
                if p is None or p.size == 0:
                    groups.append([])
                else:
                    groups.append(np.unique(p.astype(np.int64) // bsz).tolist())
            n_blocks = int(sum(len(g) for g in groups))

        self.events.append(
            {
                "step": step,
                "layer": layer,
                "wait_s": float(wait_s),
                "read_ms": float(read_ms),
                "bytes": int(nbytes),
                "n_tokens": n_tokens,
                "n_blocks": n_blocks,
                "path": str(path),
                "cause": str(cause),
            }
        )
        if watching:
            # Diagnostic only, computed after the wait clock stopped; never fed back to selection.
            self.gold_in_ws[(step, layer)] = gold_share(state, self.watch_positions, pos_groups)
        if self.capture_block_ids:
            self.block_ids[(step, layer)] = groups
        if self.capture_queries and q_raw is not None:
            q = _to_numpy(q_raw).astype(np.float32)
            n_kv = int(getattr(state, "n_kv", 1))
            if q.ndim == 3:  # (H, C, D): last query token of the chunk
                q = q[:, -1, :]
            h, d = int(q.shape[0]), int(q.shape[-1])
            n_kv = max(1, min(n_kv, h))
            self.queries[(step, layer)] = q.reshape(n_kv, h // n_kv, d).mean(axis=1).astype(np.float16)

    # --- results ------------------------------------------------------------

    def layers(self) -> list[int]:
        return sorted({e["layer"] for e in self.events})

    def steps(self) -> list[int]:
        return sorted({e["step"] for e in self.events})

    def per_step_wait(self, n_steps: int) -> list[float]:
        out = [0.0] * max(0, int(n_steps))
        for e in self.events:
            if 0 <= e["step"] < len(out):
                out[e["step"]] += e["wait_s"]
        return out

    def per_step_bytes(self, n_steps: int) -> list[int]:
        out = [0] * max(0, int(n_steps))
        for e in self.events:
            if 0 <= e["step"] < len(out):
                out[e["step"]] += e["bytes"]
        return out

    def summary(self, n_steps: int) -> dict[str, Any]:
        waits = self.per_step_wait(n_steps)
        paths = sorted({e["path"] for e in self.events})
        refresh_steps = sorted({e["step"] for e in self.events})
        wait_total = float(sum(e["wait_s"] for e in self.events))
        read_total = float(sum(e["read_ms"] for e in self.events)) / 1000.0
        blocks = [e["n_blocks"] for e in self.events if e["n_blocks"] is not None]
        return {
            "refresh_events": len(self.events),
            "refresh_steps": len(refresh_steps),
            "refresh_wait_total_s": wait_total,
            # I/O part of the wait (pread time inside GroupL4Archive); the rest is block
            # selection, host copies and the value residual.
            "refresh_read_total_s": read_total,
            "refresh_other_total_s": max(0.0, wait_total - read_total),
            "refresh_wait_per_step_s": waits,
            "refresh_wait_mean_per_step_s": float(np.mean(waits)) if waits else 0.0,
            "refresh_wait_max_step_s": float(max(waits)) if waits else 0.0,
            "logical_bytes_read": int(sum(e["bytes"] for e in self.events)),
            "logical_bytes_per_step": self.per_step_bytes(n_steps),
            "mean_cold_tokens_per_refresh": float(np.mean([e["n_tokens"] for e in self.events])) if self.events else 0.0,
            # Block counts exist only when block ids were captured (untimed trace pass).
            "mean_blocks_per_refresh": float(np.mean(blocks)) if blocks else None,
            "decode_paths": paths,
            "refreshes_per_layer": self.refreshes_per_layer(),
            "refresh_causes": self.refresh_causes(),
            # one [step, layer, cause] per refresh event, in event order
            "refresh_event_log": [[int(e["step"]), int(e["layer"]), str(e["cause"])] for e in self.events],
        }

    def refreshes_per_layer(self) -> dict[str, dict[str, int]]:
        """{layer: {"total": n, <cause>: n, ...}} (JSON-friendly string keys)."""
        out: dict[str, dict[str, int]] = {}
        for e in self.events:
            d = out.setdefault(str(e["layer"]), {"total": 0})
            d["total"] += 1
            d[e["cause"]] = d.get(e["cause"], 0) + 1
        return dict(sorted(out.items(), key=lambda kv: int(kv[0])))

    def refresh_causes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            out[e["cause"]] = out.get(e["cause"], 0) + 1
        return out

    def gold_array(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (share[steps, layers] float32 with NaN gaps, steps, layers)."""
        if not self.gold_in_ws:
            return np.zeros((0, 0), dtype=np.float32), np.zeros(0, np.int32), np.zeros(0, np.int32)
        steps = sorted({k[0] for k in self.gold_in_ws})
        layers = sorted({k[1] for k in self.gold_in_ws})
        arr = np.full((len(steps), len(layers)), np.nan, dtype=np.float32)
        si = {s: i for i, s in enumerate(steps)}
        li = {l: i for i, l in enumerate(layers)}
        for (s, l), v in self.gold_in_ws.items():
            arr[si[s], li[l]] = v
        return arr, np.asarray(steps, np.int32), np.asarray(layers, np.int32)

    def query_array(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (queries[steps, layers, G, D] fp16 with NaN gaps, steps, layers)."""
        if not self.queries:
            return np.zeros((0, 0, 0, 0), dtype=np.float16), np.zeros(0, np.int32), np.zeros(0, np.int32)
        steps = sorted({k[0] for k in self.queries})
        layers = sorted({k[1] for k in self.queries})
        sample = next(iter(self.queries.values()))
        arr = np.full((len(steps), len(layers)) + sample.shape, np.nan, dtype=np.float16)
        si = {s: i for i, s in enumerate(steps)}
        li = {l: i for i, l in enumerate(layers)}
        for (s, l), q in self.queries.items():
            arr[si[s], li[l]] = q
        return arr, np.asarray(steps, np.int32), np.asarray(layers, np.int32)


__all__ = ["RefreshRecorder", "active", "install", "uninstall", "recording"]
