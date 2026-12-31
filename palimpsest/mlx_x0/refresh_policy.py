"""Decode-time cold-tier (L4) refresh policies for the MLX GQA path.

`X0LayerState.forward_chunk` (flash-decode branch) asks its layer's policy, once per
single-token decode step, whether to rebuild the L4 working set:

    policy.should_refresh(cache_missing, age, cap, q_raw) -> bool

- `cache_missing`: the working set is empty (never built, or cleared by the hot-window
  promotion rule or a multi-token chunk). Every policy refreshes then.
- `age`: decode steps since the working set was built (0 right after a prefill chunk
  seeded it).
- `cap`: `L4Config.refresh_interval` (at least 1).
- `q_raw`: the step's pre-RoPE query, shape (H, C, D).

Policies:

- `FixedPolicy` (the default): refresh when the working set is missing or `age >= cap`.
  This is exactly the rule the engine used before policies existed, so default
  behaviour is unchanged.
- `DriftPolicy`: also refresh when the query has drifted away from the query the
  working set was built for. Per KV group it averages the pre-RoPE query over the
  group's query heads; drift = 1 - cosine(current, value at the last refresh); layer
  drift = max over groups. Pre-RoPE, because rotary rotation moves post-RoPE queries on
  every step even when the content does not change.

  Drift is never read on the step it is computed. Step t builds it as a lazy MLX scalar
  and schedules it with `mx.async_eval`; step t+1 reads it (`.item()` on an array that
  the GPU finished before step t's logits). So the policy adds no blocking GPU->CPU
  sync; the cost is that a jump is acted on one step late. Trigger at step t:

      cache_missing  OR  drift(t-1) > tau  OR  age >= cap

  `refresh_interval` therefore becomes the cap: the drift policy refreshes at least as
  often as fixed `refresh_interval`.

This module imports MLX only when a `DriftPolicy` runs without injected array helpers,
so it can be unit-tested on hosts without Apple Silicon.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

# Placeholder, not calibrated on real traces. Recalibrate per layer with
# scripts/hamon_tau_replay.py from the RI=1 traces of a prefetch benchmark run
# (see docs/hamon/drift-refresh.md) and pass the result with --tau-file.
DEFAULT_TAU = 0.2

TAU_FORMAT = "hkv-drift-tau/1"


class FixedPolicy:
    """Today's rule: refresh when the working set is missing or `age >= cap`."""

    name = "fixed"

    def __init__(self) -> None:
        # Cause of the last refresh that this policy (not a cleared cache) decided.
        self.last_cause: Optional[str] = None
        self.last_drift: Optional[float] = None  # fixed policy never measures drift

    def should_refresh(self, cache_missing: bool, age: int, cap: int, q_raw: Any = None) -> bool:
        if cache_missing:
            self.last_cause = None
            return True
        if age >= cap:
            self.last_cause = "interval"
            return True
        return False

    def clone(self) -> "FixedPolicy":
        """A fresh policy with the same settings and no state (for a cache's deep copy)."""
        return FixedPolicy()


def _mlx_helpers() -> tuple[Callable[[Any], None], Any]:
    import mlx.core as mx  # deferred: only reached when DriftPolicy runs on MLX

    return mx.async_eval, mx.float32


class DriftPolicy:
    """Refresh on pre-RoPE query drift (read one step late), the cap, or a missing working set.

    `schedule` and `float32` default to `mx.async_eval` and `mx.float32`. Tests inject
    numpy equivalents (`schedule=lambda x: None`, `float32=np.float32`); the maths only
    uses array methods and operators that numpy and MLX share.
    """

    name = "drift"

    def __init__(
        self,
        tau: float,
        n_kv: int,
        *,
        schedule: Optional[Callable[[Any], None]] = None,
        float32: Any = None,
        eps: float = 1e-6,
    ) -> None:
        if not (isinstance(tau, (int, float)) and math.isfinite(float(tau))):
            raise ValueError(f"tau must be a finite number, got {tau!r}")
        self.tau = float(tau)
        self.n_kv = max(1, int(n_kv))
        self.eps = float(eps)
        self._schedule = schedule
        self._f32 = float32
        self._ref: Any = None        # (G, D) mean pre-RoPE query at the last refresh (lazy)
        self._pending: Any = None    # lazy scalar: drift of the previous step
        self.last_drift: Optional[float] = None  # drift(t-1) as read at step t (None if not measured)
        self.last_cause: Optional[str] = None

    # --- maths (works on numpy and MLX arrays) -------------------------------

    def _helpers(self) -> tuple[Callable[[Any], None], Any]:
        if self._schedule is None or self._f32 is None:
            sch, f32 = _mlx_helpers()
            self._schedule = self._schedule or sch
            self._f32 = self._f32 if self._f32 is not None else f32
        return self._schedule, self._f32  # type: ignore[return-value]

    def group_mean(self, q_raw: Any) -> Any:
        """(H, C, D) or (H, D) pre-RoPE query -> (G, D) float32 mean over each group's heads (last token)."""
        _, f32 = self._helpers()
        q = q_raw[:, -1, :] if len(q_raw.shape) == 3 else q_raw
        h, d = int(q.shape[0]), int(q.shape[-1])
        g = max(1, min(self.n_kv, h))
        return q.astype(f32).reshape(g, h // g, d).mean(axis=1)

    def drift(self, q: Any, ref: Any) -> Any:
        """Lazy scalar: max over groups of 1 - cosine(q[g], ref[g])."""
        dot = (q * ref).sum(axis=-1)
        nq = (q * q).sum(axis=-1) ** 0.5
        nr = (ref * ref).sum(axis=-1) ** 0.5
        cos = dot / (nq * nr + self.eps)
        return (1.0 - cos).max()

    # --- decision --------------------------------------------------------------

    def should_refresh(self, cache_missing: bool, age: int, cap: int, q_raw: Any = None) -> bool:
        prev: Optional[float] = None
        if self._pending is not None:
            prev = float(self._pending.item())  # scheduled on the previous step: already computed
            self._pending = None
        self.last_drift = prev
        if q_raw is None:  # no query: behave like the fixed rule
            return FixedPolicy.should_refresh(self, cache_missing, age, cap)  # type: ignore[arg-type]
        q = self.group_mean(q_raw)
        if not cache_missing and (age == 0 or self._ref is None):
            # A prefill chunk with query_l4 (re)built the working set since the last decode
            # step: drop the old drift and track drift from this query on.
            self.last_drift = None
            self._ref = q
            return False
        if cache_missing:
            cause: Optional[str] = None
        elif prev is not None and prev > self.tau:
            cause = "drift"
        elif age >= cap:
            cause = "cap"
        else:
            schedule, _ = self._helpers()
            d = self.drift(q, self._ref)
            schedule(d)
            self._pending = d
            return False
        self._ref = q
        self.last_cause = cause
        return True

    def clone(self) -> "DriftPolicy":
        """A fresh policy with the same tau, groups and helpers, and no drift state.

        A cache's deep copy clears its L4 working set, so the clone must not share (or
        inherit) the reference query or the pending drift of the original."""
        return DriftPolicy(self.tau, self.n_kv, schedule=self._schedule, float32=self._f32, eps=self.eps)


Policy = Union[FixedPolicy, DriftPolicy]


# --- tau configuration ------------------------------------------------------------


class TauConfig:
    """One global tau, optionally overridden per layer (model layer index)."""

    def __init__(self, default: float = DEFAULT_TAU, per_layer: Optional[Mapping[int, float]] = None,
                 source: str = "default") -> None:
        self.default = float(default)
        self.per_layer = {int(k): float(v) for k, v in (per_layer or {}).items()}
        for v in [self.default, *self.per_layer.values()]:
            if not math.isfinite(v):
                raise ValueError(f"tau values must be finite, got {v!r}")
        self.source = source

    def tau_for(self, layer: int) -> float:
        return self.per_layer.get(int(layer), self.default)

    def to_json(self) -> dict[str, Any]:
        return {"format": TAU_FORMAT, "default": self.default,
                "per_layer": {str(k): v for k, v in sorted(self.per_layer.items())}}

    def label(self) -> str:
        """`0.2` for a global tau, `per-layer:<sha256 prefix>` otherwise (for result files)."""
        if not self.per_layer:
            return f"{self.default:g}"
        blob = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":")).encode()
        return "per-layer:" + hashlib.sha256(blob).hexdigest()[:12]

    @classmethod
    def from_json(cls, obj: Mapping[str, Any], source: str = "json") -> "TauConfig":
        if obj.get("format") not in (None, TAU_FORMAT):
            raise ValueError(f"unknown tau file format {obj.get('format')!r}")
        if "default" not in obj:
            raise ValueError("tau file needs a 'default' value")
        per = obj.get("per_layer") or {}
        if not isinstance(per, Mapping):
            raise ValueError("'per_layer' must map layer index -> tau")
        return cls(float(obj["default"]), {int(k): float(v) for k, v in per.items()}, source=source)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TauConfig":
        p = Path(path)
        return cls.from_json(json.loads(p.read_text(encoding="utf-8")), source=p.name)


def install(caches: Sequence[Any], policy: str, tau: Optional[TauConfig] = None, **drift_kwargs: Any) -> list[Policy]:
    """Give every cache's `layer_state` a fresh policy. Returns the policies (cache order).

    `policy` is "fixed" or "drift"; drift uses `tau.tau_for(layer_idx)` per layer.
    """
    if policy not in ("fixed", "drift"):
        raise ValueError(f"unknown refresh policy {policy!r}")
    tau = tau or TauConfig()
    out: list[Policy] = []
    for i, c in enumerate(caches):
        st = getattr(c, "layer_state", None)
        if st is None:
            continue
        layer = int(getattr(c, "layer_idx", i))
        pol: Policy = FixedPolicy() if policy == "fixed" else DriftPolicy(
            tau.tau_for(layer), int(getattr(st, "n_kv", 1)), **drift_kwargs)
        st.refresh_policy = pol
        out.append(pol)
    return out


__all__ = ["DEFAULT_TAU", "FixedPolicy", "DriftPolicy", "TauConfig", "install", "TAU_FORMAT"]
