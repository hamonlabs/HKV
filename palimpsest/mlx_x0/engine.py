"""Strictly O(1)-memory MLX + Metal PALIMPSEST-LM (X0/X2) inference engine.

Supports:
  - Any Qwen2 architecture (Qwen2.5-1.5B, Qwen2.5-7B, etc.) in bf16, fp32, or native int4.
  - Chunked O(1)-memory prefill (chunk_size=128/256/512) + single-token decode.
  - Fused Metal gated-delta recurrence (read + admission tracks).
  - Heterogeneous PER-KV-GROUP compiled L2 capacities K_ep[l][g] and K_hh[l][g]
    (plus backward-compatible per-layer list[int]), eliminating wasted slots on
    non-retrieval KV groups inside retrieval layers.
  - Optional learned strictly-causal L1->L2 admission gate (LayerAdmissionGate).
  - Optional int8 symmetric quantization of L2 K/V buffers (halving L2 memory or doubling
    capacity inside the same flat byte budget).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from palimpsest.mlx_x0.admission_gate import (
    LayerAdmissionGate,
    build_causal_gate_features,
    build_l1_exit_features,
)
from palimpsest.mlx_x0.flash_decode import flash_decode_int8_metal
from palimpsest.mlx_x0.kernels import gated_delta_adm_metal, gated_delta_scan_metal
from palimpsest.mlx_x0.l4_archive import GroupL4Archive, L4Config, select_l4_groups
from palimpsest.mlx_x0 import prefetch_probe as _probe
from palimpsest.mlx_x0 import refresh_policy as _refresh_policy

NovMode = Literal["kept", "sm_lev", "reservoir", "none"]
SlotSpec = Union[list[int], list[list[int]]]

_L4_RES_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_l4_res_executor() -> ThreadPoolExecutor:
    global _L4_RES_EXECUTOR
    if _L4_RES_EXECUTOR is None:
        _L4_RES_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="hkv_mbox")
    return _L4_RES_EXECUTOR


@dataclass
class X0LayerParams:
    """Fitter and sharp-read parameters for one Qwen2 layer (all float32)."""

    # Read gated-delta track
    r_wk: mx.array        # (G, d, d)
    r_wq: mx.array        # (H, d, d)
    r_bgamma: mx.array    # (G, d)
    r_wgamma: mx.array    # (G, d)
    r_bbeta: mx.array     # (G,)
    r_wbeta: mx.array     # (G, d)
    r_gain: mx.array      # (H, d)
    r_wv: Optional[mx.array] = None  # optional (G, d, d)
    r_beta_scale: float = 1.0

    # Admission gated-delta track
    a_wk: mx.array = None        # (G, d, d)
    a_bgamma: mx.array = None    # (G, d)
    a_wgamma: mx.array = None    # (G, d)
    a_bbeta: mx.array = None     # (G,)
    a_wbeta: mx.array = None     # (G, d)
    a_beta_scale: float = 1.0

    # Sharp subset-read parameters
    eta: Optional[mx.array] = None      # (H,)
    w_mass: Optional[mx.array] = None   # (H, d)
    b_mass: Optional[mx.array] = None   # (H,)
    b_sink: Optional[mx.array] = None   # (H,)
    b_store: Optional[mx.array] = None  # (H,)
    delta_scale: float = 1.0
    adm_gate: Optional[LayerAdmissionGate] = None


@dataclass
class X0Config:
    """Memory-budget and eviction configuration across all layers."""

    w_per_layer: list[int]
    k_ep_per_layer: SlotSpec
    k_hh_per_layer: SlotSpec
    sink: int = 4
    nov_mode: NovMode = "kept"
    bank_size: int = 128         # bounded bf16 raw-key novelty bank per KV group
    hh_decay: float = 0.95       # per-chunk (normalized to 128 tokens) EMA decay for L2_hh
    hh_agg: Literal["max", "mean"] = "max"
    sm_lam: float = 0.1
    sm_forget: float = 0.995
    state_dtype: mx.Dtype = mx.bfloat16
    delta_state_dtype: mx.Dtype = mx.bfloat16  # persistent storage for S between chunks (kernel runs fp32 in registers)
    use_delta: bool = True
    delta_gain_scale: float = 1.0
    delta_rel_cap: float = 0.0   # if > 0, cap ||delta_out|| <= delta_rel_cap * ||sub_out|| per token/head
    ep_score_mode: Literal["nov_inn", "nov_rel_inn", "inn_only", "nov_only", "gate"] = "nov_inn"
    ep_decay: float = 1.0
    dedup_thresh: float = 0.0
    span_pool_k: int = 1
    span_pool_alpha: float = 0.5
    rope_base: float = 1000000.0
    use_sharp: bool = True
    l2_int8: bool = False        # legacy alias for l2_bits=8
    l2_bits: int = 16            # 16 (sdtype/bf16), 8 (per-token int8), or 4 (real packed uint8 g32 int4)
    w_med: int = 0               # chronological int8 medium-range FIFO ring [t-W-W_med .. t-W-1] (0 = disabled)
    decode_slack: int = 0        # lazy C=1 decode promotion slack (buffers up to W + decode_slack before flushing)
    use_flash_decode: bool = True    # single-dispatch Metal int8 FlashDecoding on C==1
    fast_bf16_backbone: bool = True  # native compute_dtype residual/RMSNorm/MLP (matches mlx_lm teacher)
    l4_cfg: Optional[L4Config] = None  # optional L4 tomography-filtered demand-paged cold archive


def _t2mx(t: Any) -> mx.array:
    return mx.array(t.detach().float().cpu().numpy())


def load_stageH_layer_params(
    fits_dir: Path,
    n_layers: int,
    read_suffix: str = "recovered_H2",
    sharp_suffix: str = "sharp_H2",
    adm_suffix: str = "delta_localsink",
) -> list[X0LayerParams]:
    """Load PyTorch Stage-H fitter & SharpParams checkpoints directly into MLX."""
    import torch

    out: list[X0LayerParams] = []
    for li in range(n_layers):
        rf = torch.load(fits_dir / f"L{li:02d}_{read_suffix}.pt", weights_only=True, map_location="cpu")
        af = torch.load(fits_dir / f"L{li:02d}_{adm_suffix}.pt", weights_only=True, map_location="cpu")
        sp_path = fits_dir / f"L{li:02d}_{sharp_suffix}.pt"
        sp = torch.load(sp_path, weights_only=True, map_location="cpu") if sp_path.exists() else None
        n_q = rf["w_q"].shape[0]
        out.append(
            X0LayerParams(
                r_wk=_t2mx(rf["w_k"]),
                r_wq=_t2mx(rf["w_q"]),
                r_bgamma=_t2mx(rf["b_gamma"]),
                r_wgamma=_t2mx(rf["w_gamma"]),
                r_bbeta=_t2mx(rf["b_beta"]),
                r_wbeta=_t2mx(rf["w_beta"]),
                r_gain=_t2mx(rf["gain"]),
                r_wv=_t2mx(rf["w_v"]) if "w_v" in rf else None,
                r_beta_scale=float(rf.get("beta_scale", 1.0)),
                a_wk=_t2mx(af["w_k"]),
                a_bgamma=_t2mx(af["b_gamma"]),
                a_wgamma=_t2mx(af["w_gamma"]),
                a_bbeta=_t2mx(af["b_beta"]),
                a_wbeta=_t2mx(af["w_beta"]),
                a_beta_scale=float(af.get("beta_scale", 1.0)),
                eta=_t2mx(sp["eta"]) if sp is not None else None,
                w_mass=_t2mx(sp["w_mass"]) if sp is not None else None,
                b_mass=_t2mx(sp["b_mass"]) if sp is not None else None,
                b_sink=_t2mx(sp["b_sink"]) if (sp is not None and "b_sink" in sp) else mx.zeros((n_q,), dtype=mx.float32),
                b_store=_t2mx(sp["b_store"]) if (sp is not None and "b_store" in sp) else mx.zeros((n_q,), dtype=mx.float32),
            )
        )
    return out


def make_default_layer_params(n_layers: int, n_q: int, n_kv: int, d_h: int) -> list[X0LayerParams]:
    """Create identity/multi-timescale default X0LayerParams (for fresh models like Qwen2.5-7B before delta recovery)."""
    eye_g = mx.broadcast_to(mx.eye(d_h, dtype=mx.float32)[None], (n_kv, d_h, d_h))
    eye_h = mx.broadcast_to(mx.eye(d_h, dtype=mx.float32)[None], (n_q, d_h, d_h))
    half_lives = np.geomspace(8.0, 4096.0, d_h).astype(np.float32)
    b_g = np.log(np.expm1(np.log(2.0) / half_lives)).astype(np.float32)
    bg_mx = mx.broadcast_to(mx.array(b_g)[None, :], (n_kv, d_h))
    z_gd = mx.zeros((n_kv, d_h), dtype=mx.float32)
    z_g = mx.zeros((n_kv,), dtype=mx.float32)
    z_hd = mx.zeros((n_q, d_h), dtype=mx.float32)
    return [
        X0LayerParams(
            r_wk=eye_g, r_wq=eye_h, r_bgamma=bg_mx, r_wgamma=z_gd, r_bbeta=z_g, r_wbeta=z_gd,
            r_gain=z_hd, a_wk=eye_g, a_bgamma=bg_mx, a_wgamma=z_gd, a_bbeta=z_g, a_wbeta=z_gd,
        )
        for _ in range(n_layers)
    ]


def load_delta_x2_npz(
    path: Path,
    n_layers: int,
    adm_gates: Optional[list[LayerAdmissionGate]] = None,
    active_layers: Optional[set[int]] = None,
    min_rel_reduction: float = 0.0,
) -> list[X0LayerParams]:
    """Load upgraded Phase-5 L3 GatedDelta fitters (beta in (0,2) + w_v) from .npz.

    If `active_layers` is provided or `min_rel_reduction > 0` (with stored `init_rel`/`final_rel`),
    layers that do not benefit from L3 GatedDelta are compiled with `delta_scale = 0.0`
    so they allocate zero L3 state and skip the Metal scan.
    """
    out: list[X0LayerParams] = []
    with np.load(path) as data:
        for li in range(n_layers):
            p = f"L{li:02d}."
            b_scale = float(data[p + "beta_scale"][0]) if (p + "beta_scale") in data else 2.0
            w_k = mx.array(data[p + "w_k"])
            b_g = mx.array(data[p + "b_gamma"])
            w_g = mx.array(data[p + "w_gamma"])
            b_b = mx.array(data[p + "b_beta"])
            w_b = mx.array(data[p + "w_beta"])
            d_scale = 1.0
            if active_layers is not None and li not in active_layers:
                d_scale = 0.0
            elif min_rel_reduction > 0.0 and (p + "init_rel") in data and (p + "final_rel") in data:
                ir = float(data[p + "init_rel"][0])
                fr = float(data[p + "final_rel"][0])
                if ir <= 1e-6 or (ir - fr) / ir < min_rel_reduction:
                    d_scale = 0.0
            out.append(
                X0LayerParams(
                    r_wk=w_k,
                    r_wq=mx.array(data[p + "w_q"]),
                    r_wv=mx.array(data[p + "w_v"]) if (p + "w_v") in data else None,
                    r_bgamma=b_g,
                    r_wgamma=w_g,
                    r_bbeta=b_b,
                    r_wbeta=w_b,
                    r_gain=mx.array(data[p + "gain"]),
                    r_beta_scale=b_scale,
                    a_wk=w_k, a_bgamma=b_g, a_wgamma=w_g, a_bbeta=b_b, a_wbeta=w_b, a_beta_scale=b_scale,
                    delta_scale=d_scale,
                    adm_gate=adm_gates[li] if adm_gates is not None else None,
                )
            )
    return out


def apply_torch_backbone_patch_to_mlx(mlx_model: Any, patch_path: Path) -> None:
    """Fold a Stage-H PyTorch LoRA + RMSNorm backbone patch directly into an MLX Qwen2 model."""
    import torch

    payload = torch.load(patch_path, weights_only=True, map_location="cpu")
    alpha = float(payload["alpha"])
    r = int(payload["r"])
    scale = alpha / r
    lora_sd = payload["lora"]
    norm_sd = payload.get("norms", {})
    m = mlx_model.model

    attn_attrs = {"q_proj", "k_proj", "v_proj", "o_proj"}
    for key, ab in lora_sd.items():
        parts = key.split(".")
        li = int(parts[0][1:])
        attr = parts[-1]
        layer = m.layers[li]
        parent = layer.self_attn if attr in attn_attrs else layer.mlp
        lin = getattr(parent, attr)
        A = ab["A"].float()
        B = ab["B"].float()
        delta = (B @ A) * scale
        orig_dtype = lin.weight.dtype
        lin.weight = (lin.weight.astype(mx.float32) + mx.array(delta.numpy())).astype(orig_dtype)

    for li, layer in enumerate(m.layers):
        k1 = f"L{li:02d}.input_layernorm"
        k2 = f"L{li:02d}.post_attention_layernorm"
        if k1 in norm_sd:
            w = layer.input_layernorm.weight
            layer.input_layernorm.weight = mx.array(norm_sd[k1].float().numpy()).astype(w.dtype)
        if k2 in norm_sd:
            w = layer.post_attention_layernorm.weight
            layer.post_attention_layernorm.weight = mx.array(norm_sd[k2].float().numpy()).astype(w.dtype)
    if "model.norm" in norm_sd:
        w = m.norm.weight
        m.norm.weight = mx.array(norm_sd["model.norm"].float().numpy()).astype(w.dtype)
    mx.eval(mlx_model.parameters())


def _l2_norm(x: mx.array, eps: float = 1e-12) -> mx.array:
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


def extract_rope_inv_freq(rope_module: Any, d_h: int, fallback_base: float = 1000000.0) -> mx.array:
    """Extract exact inverse-RoPE angular frequencies (rope_dim/2,) from nn.RoPE, partial RoPE, or Llama3RoPE."""
    if hasattr(rope_module, "_freqs") and rope_module._freqs is not None:
        return (1.0 / rope_module._freqs.astype(mx.float32))
    r_dims = int(getattr(rope_module, "dims", d_h) or d_h)
    r_dims = max(2, min(r_dims, int(d_h)))
    base = float(getattr(rope_module, "base", fallback_base))
    return 1.0 / (base ** (mx.arange(0, r_dims, 2, dtype=mx.float32) / float(r_dims)))


def _inverse_rope(k_rot: mx.array, pos: mx.array, inv_freq: mx.array) -> mx.array:
    """Zero-memory exact inverse NeoX RoPE (full OR partial RoPE).

    Accepts `k_rot` of shape `(..., M, d)`, `pos` of shape `(M,)`, and `inv_freq` of shape `(rope_dim/2,)`.
    """
    d = int(k_rot.shape[-1])
    half = int(inv_freq.shape[0])
    rope_dim = half * 2
    p = mx.maximum(pos.astype(mx.float32), 0.0)
    angles = p[:, None] * inv_freq[None, :]  # (M, half)
    if k_rot.ndim == 3:
        angles = angles[None, :, :]
    cos = mx.cos(angles)
    sin = mx.sin(angles)
    y1, y2 = k_rot[..., :half], k_rot[..., half:rope_dim]
    rot_part = mx.concatenate([y1 * cos + y2 * sin, y2 * cos - y1 * sin], axis=-1)
    if rope_dim < d:
        return mx.concatenate([rot_part, k_rot[..., rope_dim:]], axis=-1)
    return rot_part


def _span_max_pool_1d(x: mx.array, k: int, right_decay: float = 0.05) -> mx.array:
    """Asymmetric right-looking causal-at-L1-exit max pool. x: (L,).

    For each exiting token t, takes max_{d in [0..k-1]} (x[t + d] - right_decay * d),
    lifting the preceding (k-1) key/context tokens before a high-scoring value/entity
    without polluting filler tokens to the right. Strictly causal inside L1 (k <= W).
    """
    if k <= 1 or x.shape[0] == 0:
        return x
    L = x.shape[0]
    xp = mx.pad(x, [(0, k - 1)], constant_values=-1e30)
    out = x
    for d in range(1, k):
        out = mx.maximum(out, xp[d : d + L] - (right_decay * d))
    return out


def _quant_int8_tok(x: mx.array) -> tuple[mx.array, mx.array]:
    """Per-token symmetric int8 quantization. x: (M, d) float32 -> (int8 (M, d), fp16 scale (M, 1))."""
    amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
    scale = mx.clip(amax / 127.0, 6e-8, 65504.0).astype(mx.float16)
    q = mx.clip(mx.round(x / scale.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
    return q, scale


def _dequant_int8_tok(q: mx.array, scale: mx.array) -> mx.array:
    return q.astype(mx.float32) * scale.astype(mx.float32)


_U8_0F = mx.array(0x0F, dtype=mx.uint8)
_U8_4 = mx.array(4, dtype=mx.uint8)


def _quant_int4_g32(x: mx.array) -> tuple[mx.array, mx.array]:
    """Real bit-packed symmetric int4 (group_size=32). x: (M, d) -> (uint8 (M, d//2), fp16 (M, d//32))."""
    M, d = x.shape
    xg = x.reshape(M, d // 32, 32)
    amax = mx.max(mx.abs(xg), axis=-1, keepdims=True)
    scale = mx.clip(amax / 7.0, 6e-8, 65504.0).astype(mx.float16)  # (M, d//32, 1)
    q = mx.clip(mx.round(xg / scale.astype(mx.float32)), -7.0, 7.0).astype(mx.int32) + 8  # in [1..15]
    q_flat = q.reshape(M, d // 2, 2).astype(mx.uint8)
    packed = q_flat[:, :, 0] | (q_flat[:, :, 1] << _U8_4)  # (M, d//2) uint8!
    return packed, scale[:, :, 0]


def _dequant_int4_g32(packed: mx.array, scale: mx.array) -> mx.array:
    """Unpack uint8 (M, d//2) + fp16 scale (M, d//32) -> float32 (M, d)."""
    M, half = packed.shape
    d = half * 2
    lo = (packed & _U8_0F).astype(mx.int32) - 8
    hi = (packed >> _U8_4).astype(mx.int32) - 8
    q = mx.stack([lo, hi], axis=-1).reshape(M, d // 32, 32).astype(mx.float32)
    return (q * scale.astype(mx.float32)[:, :, None]).reshape(M, d)


def _softplus(x: mx.array) -> mx.array:
    return mx.logaddexp(x, mx.zeros_like(x))


def _delta_gates(k_raw: mx.array, b_gamma: mx.array, w_gamma: mx.array,
                 b_beta: mx.array, w_beta: mx.array, beta_scale: float = 1.0):
    shift = mx.sum(k_raw * w_gamma[:, None, :], axis=-1)
    gamma = mx.exp(-_softplus(b_gamma[:, None, :] + shift[:, :, None]))
    b_logit = b_beta[:, None] + mx.sum(k_raw * w_beta[:, None, :], axis=-1)
    beta = beta_scale * mx.sigmoid(b_logit)
    return gamma, beta


def _delta_step_1(S: mx.array, pk: mx.array, pq: Optional[mx.array], v: mx.array,
                  gamma: mx.array, beta: mx.array):
    pred = mx.sum(pk[:, :, None] * S, axis=1)
    err = v - pred
    S_new = gamma[:, :, None] * S + (beta[:, None] * pk)[:, :, None] * err[:, None, :]
    if pq is None:
        return err, S_new
    out = mx.matmul(pq, S_new)
    return out, S_new


class X0LayerState:
    """Strictly O(1)-memory sequence state for one converted Qwen2 layer with per-KV-group L2."""

    def __init__(
        self,
        params: X0LayerParams,
        n_q: int,
        n_kv: int,
        d_h: int,
        W: int,
        K_ep: Union[int, Sequence[int]],
        K_hh: Union[int, Sequence[int]],
        cfg: X0Config,
        inv_freq: Optional[mx.array] = None,
        l4_mask: Optional[Sequence[bool]] = None,
        layer_idx: int = 0,
    ):
        self.params = params
        self.n_q = n_q
        self.n_kv = n_kv
        self.n_rep = n_q // n_kv
        self.d_h = d_h
        self.W = int(W)
        self.decode_slack = max(0, int(cfg.decode_slack))
        self.W_cap = self.W + self.decode_slack
        self.W_med = int(cfg.w_med)
        self.K_ep_g = [int(K_ep)] * n_kv if isinstance(K_ep, (int, np.integer)) else [int(x) for x in K_ep]
        self.K_hh_g = [int(K_hh)] * n_kv if isinstance(K_hh, (int, np.integer)) else [int(x) for x in K_hh]
        self.any_ep = any(k > 0 for k in self.K_ep_g)
        self.any_hh = any(k > 0 for k in self.K_hh_g)
        self.use_gate_v2 = bool(
            self.any_ep and cfg.ep_score_mode == "gate"
            and params.adm_gate is not None and params.adm_gate.version >= 2
        )
        self.SINK = int(cfg.sink)
        self.cfg = cfg
        self.sdtype = cfg.state_dtype
        self.l2_bits = 8 if (cfg.l2_int8 and cfg.l2_bits == 16) else int(cfg.l2_bits)
        assert self.l2_bits in (4, 8, 16), f"Unsupported l2_bits={self.l2_bits}"
        self.l2_quant = self.l2_bits < 16

        # Packed flat L2 cache (zero-copy view backing ep/hh for single-dispatch Metal FlashDecoding)
        l2_offs = [0]
        for g in range(n_kv):
            l2_offs.append(l2_offs[-1] + self.K_ep_g[g] + self.K_hh_g[g])
        self._l2_off = mx.array(l2_offs, dtype=mx.int32)
        self._l2_total = int(l2_offs[-1])
        self._l2_k: Optional[mx.array] = None
        self._l2_v: Optional[mx.array] = None
        self._l2_ks: Optional[mx.array] = None
        self._l2_vs: Optional[mx.array] = None
        self._l2_pos: Optional[mx.array] = None
        self._l2_dirty: bool = True

        # Optional L4 tomography-filtered demand-paged cold archive (Host RAM or NVMe Direct-I/O, 0 GPU VRAM)
        l4_enc_req = bool(
            cfg.l4_cfg is not None
            and (cfg.l4_cfg.encrypt_l4 or cfg.l4_cfg.encryption_key is not None)
        )
        l4_enabled = bool(cfg.l4_cfg is not None and cfg.l4_cfg.enabled and self.l2_bits == 8)
        if l4_enc_req and not l4_enabled:
            raise ValueError(
                "encrypt_l4 / encryption_key requested, but L4 archive is disabled "
                f"(l4_cfg.enabled={getattr(cfg.l4_cfg, 'enabled', False)}, l2_bits={self.l2_bits}; requires enabled=True and l2_bits=8)."
            )
        ps = int(cfg.l4_cfg.page_size) if l4_enabled else 32
        ddir = cfg.l4_cfg.disk_dir if l4_enabled else None
        bbsz = int(cfg.l4_cfg.box_block_size) if l4_enabled else 16
        btblks = int(cfg.l4_cfg.box_top_blocks) if l4_enabled else 48
        l4_enc = bool(l4_enabled and l4_enc_req)
        l4_sc: Optional[Any] = getattr(cfg.l4_cfg, "_shared_session_cipher", None) if l4_enc else None
        owns_l4_sc = False
        if l4_enc and l4_sc is None:
            from horizonkv.crypto import L4SessionCipher

            l4_sc = L4SessionCipher(master_key=cfg.l4_cfg.encryption_key)
            owns_l4_sc = True
        self.l4_archives: list[Optional[GroupL4Archive]] = []
        try:
            for g in range(n_kv):
                if l4_enabled and l4_mask is not None and l4_mask[g]:
                    cid = int(layer_idx) * 1024 + g
                    self.l4_archives.append(
                        GroupL4Archive(
                            d_h,
                            page_size=ps,
                            disk_path=(Path(ddir) / f"L{layer_idx:02d}_g{g:02d}") if ddir is not None else None,
                            box_block_size=bbsz,
                            box_top_blocks=btblks,
                            sector_align=bool(getattr(cfg.l4_cfg, "sector_align", False)),
                            enable_moment_residual=bool(getattr(cfg.l4_cfg, "value_residual", False)),
                            cold_quant=str(getattr(cfg.l4_cfg, "cold_quant", "int8")),
                            _session_cipher=l4_sc,
                            _layer_cipher=l4_sc.for_layer(cid) if l4_sc is not None else None,
                            cipher_layer_id=cid,
                        )
                    )
                else:
                    self.l4_archives.append(None)
        except Exception:
            for a in self.l4_archives:
                if a is not None:
                    a.close()
            raise
        finally:
            if owns_l4_sc and l4_sc is not None:
                l4_sc.release()
            # Drop raw key / shared cipher references from config so crypto-shredding is never shadowed in RAM
            if cfg.l4_cfg is not None:
                cfg.l4_cfg.encryption_key = None
                if hasattr(cfg.l4_cfg, "_shared_session_cipher"):
                    cfg.l4_cfg._shared_session_cipher = None  # type: ignore[attr-defined]
        self.has_l4 = any(a is not None for a in self.l4_archives)
        self._l4_cache = None
        self._l4_cache_pos_sets: list[set[int]] = [set() for _ in range(n_kv)]
        self._l4_cache_age: int = 0
        self.refresh_policy: _refresh_policy.Policy = _refresh_policy.FixedPolicy()  # decode-time L4 refresh rule
        # v0.8.0: GPU-resident Gibbs variational residual working set (O(H*D) = tiny registers, refreshed every ri steps)
        self._l4_res_k: Optional[mx.array] = None         # (H, D) float32
        self._l4_res_v: Optional[mx.array] = None         # (H, D) float32
        self._l4_res_log_neff: Optional[mx.array] = None  # (H,) float32

        # L3: recurrent delta states (stored in delta_state_dtype; Metal kernel computes fp32 in registers)
        self.use_delta = bool(cfg.use_delta and params.delta_scale > 0.0)
        self.dsdtype = cfg.delta_state_dtype
        self.S = mx.zeros((n_kv, d_h, d_h), dtype=self.dsdtype) if self.use_delta else mx.zeros((0,), dtype=self.dsdtype)
        self.S_adm = (
            mx.zeros((n_kv, d_h, d_h), dtype=self.dsdtype)
            if (self.any_ep and (not self.use_gate_v2) and cfg.ep_score_mode != "nov_only")
            else mx.zeros((0,), dtype=self.dsdtype)
        )

        # L0: attention sinks
        self.sink_k = mx.zeros((n_kv, self.SINK, d_h), dtype=self.sdtype)
        self.sink_v = mx.zeros((n_kv, self.SINK, d_h), dtype=self.sdtype)
        self.n_sink = 0

        # L1_hot: chronological local window buffer (up to W entries in sdtype)
        self.ring_k = mx.zeros((n_kv, 0, d_h), dtype=self.sdtype)
        self.ring_v = mx.zeros((n_kv, 0, d_h), dtype=self.sdtype)
        self.ring_pos = mx.zeros((0,), dtype=mx.int32)
        self.ring_ep = mx.zeros((n_kv, 0), dtype=mx.float32)
        self.ring_hh = mx.zeros((n_kv, 0), dtype=mx.float32)

        # L1_med: chronological medium-range FIFO buffer (up to W_med entries in l2_bits encoding)
        l2_dt = mx.uint8 if self.l2_bits == 4 else (mx.int8 if self.l2_bits == 8 else self.sdtype)
        l2_cols = d_h // 2 if self.l2_bits == 4 else d_h
        l2_sc_cols = d_h // 32 if self.l2_bits == 4 else 1
        self.med_k = mx.zeros((n_kv, 0, l2_cols), dtype=l2_dt)
        self.med_v = mx.zeros((n_kv, 0, l2_cols), dtype=l2_dt)
        self.med_ks: Optional[mx.array] = mx.zeros((n_kv, 0, l2_sc_cols), dtype=mx.float16) if self.l2_quant else None
        self.med_vs: Optional[mx.array] = mx.zeros((n_kv, 0, l2_sc_cols), dtype=mx.float16) if self.l2_quant else None
        self.med_pos = mx.zeros((0,), dtype=mx.int32)
        self.med_ep = mx.zeros((n_kv, 0), dtype=mx.float32)
        self.med_hh = mx.zeros((n_kv, 0), dtype=mx.float32)

        # L2: per-KV-group episodic & heavy-hitter stores!
        self.ep_k: list[mx.array] = [mx.zeros((k, l2_cols), dtype=l2_dt) for k in self.K_ep_g]
        self.ep_v: list[mx.array] = [mx.zeros((k, l2_cols), dtype=l2_dt) for k in self.K_ep_g]
        self.ep_ks: list[Optional[mx.array]] = [mx.ones((k, l2_sc_cols), dtype=mx.float16) if self.l2_quant else None for k in self.K_ep_g]
        self.ep_vs: list[Optional[mx.array]] = [mx.ones((k, l2_sc_cols), dtype=mx.float16) if self.l2_quant else None for k in self.K_ep_g]
        self.ep_pos: list[mx.array] = [mx.full((k,), -1, dtype=mx.int32) for k in self.K_ep_g]
        self.ep_score: list[mx.array] = [mx.full((k,), -1e30, dtype=mx.float32) for k in self.K_ep_g]

        self.hh_k: list[mx.array] = [mx.zeros((k, l2_cols), dtype=l2_dt) for k in self.K_hh_g]
        self.hh_v: list[mx.array] = [mx.zeros((k, l2_cols), dtype=l2_dt) for k in self.K_hh_g]
        self.hh_ks: list[Optional[mx.array]] = [mx.ones((k, l2_sc_cols), dtype=mx.float16) if self.l2_quant else None for k in self.K_hh_g]
        self.hh_vs: list[Optional[mx.array]] = [mx.ones((k, l2_sc_cols), dtype=mx.float16) if self.l2_quant else None for k in self.K_hh_g]
        self.hh_pos: list[mx.array] = [mx.full((k,), -1, dtype=mx.int32) for k in self.K_hh_g]
        self.hh_score: list[mx.array] = [mx.full((k,), -1e30, dtype=mx.float32) for k in self.K_hh_g]

        # Novelty helper state
        self.P_inv: Optional[mx.array] = None
        if cfg.nov_mode == "sm_lev":
            eye = mx.eye(d_h, dtype=mx.float32) / cfg.sm_lam
            self.P_inv = mx.broadcast_to(eye[None], (n_kv, d_h, d_h))
        self.res_k: Optional[mx.array] = None
        self.res_n = 0
        self._rng = np.random.default_rng(1234)
        if cfg.nov_mode == "reservoir":
            self.res_k = mx.zeros((n_kv, 512, d_h), dtype=mx.float32)

        self.prev_k_norm: Optional[mx.array] = None
        self.prev_nov: Optional[mx.array] = None
        self.prev_inn: Optional[mx.array] = None
        self.prev_exit_k: Optional[mx.array] = None  # (G, 1, d) float32 unrotated k just before L1 exit
        self._bank_raw_k = mx.zeros((n_kv, 0, d_h), dtype=mx.bfloat16)
        self._inv_freq = (
            inv_freq.astype(mx.float32)
            if inv_freq is not None
            else 1.0 / (cfg.rope_base ** (mx.arange(0, d_h, 2, dtype=mx.float32) / float(d_h)))
        )
        self.t = 0

    def working_set_bytes(self) -> int:
        """Exact GPU VRAM bytes currently held by the paged-in L4 decode working set (`_l4_cache` + Gibbs residual)."""
        total = 0
        if self._l4_cache is not None:
            total += sum(int(arr.nbytes) for arr in self._l4_cache if arr is not None)
        for arr in (self._l4_res_k, self._l4_res_v, self._l4_res_log_neff):
            if arr is not None:
                total += int(arr.nbytes)
        return int(total)

    def _clear_l4_cache(self, cause: str = "other") -> None:
        self._l4_clear_cause = cause  # read only by the opt-in prefetch_probe recorder
        self._l4_cache = None
        self._l4_cache_pos_sets = [set() for _ in range(self.n_kv)]
        self._l4_cache_age = 0
        self._l4_res_k = None
        self._l4_res_v = None
        self._l4_res_log_neff = None

    def base_state_bytes(self) -> int:
        """Exact honest byte count of every fixed persistent state tensor (excluding transient `_l4_cache`)."""
        total = 0
        if self.use_delta:
            total += self.S.size * self.S.dtype.size
        if self.any_ep and (not self.use_gate_v2) and self.cfg.ep_score_mode != "nov_only":
            total += self.S_adm.size * self.S_adm.dtype.size
        # L0 + L1_hot (always sdtype; honestly counts W + decode_slack capacity)
        el = self.sdtype.size
        total += 2 * self.n_kv * (self.SINK + self.W_cap) * self.d_h * el
        # L1_med (chronological FIFO ring in l2_bits encoding)
        if self.W_med > 0:
            med_slots = self.n_kv * self.W_med
            if self.l2_bits == 4:
                total += med_slots * (2 * (self.d_h // 2) + 2 * (self.d_h // 32) * 2)
            elif self.l2_bits == 8:
                total += med_slots * (2 * self.d_h * 1 + 4)
            else:
                total += med_slots * 2 * self.d_h * el
            total += self.W_med * (4 + (2 if self.any_hh else 1) * self.n_kv * 4)
        # L2 (per-group K_ep + K_hh, either sdtype, int8, or real packed int4 g32)
        sum_l2 = sum(self.K_ep_g) + sum(self.K_hh_g)
        if self.l2_bits == 4:
            total += sum_l2 * (2 * (self.d_h // 2) + 2 * (self.d_h // 32) * 2)  # K+V packed uint8 + fp16 g32 scales
        elif self.l2_bits == 8:
            total += sum_l2 * (2 * self.d_h * 1 + 4)  # K+V int8 + 2 fp16 scales
        else:
            total += sum_l2 * 2 * self.d_h * el
        # Metadata (scores + positions)
        total += sum_l2 * 8
        total += self.W_cap * (4 + (1 if self.use_gate_v2 else 2) * self.n_kv * 4)
        if self.P_inv is not None and not self.use_gate_v2:
            total += self.P_inv.size * self.P_inv.dtype.size
        if self.res_k is not None and not self.use_gate_v2:
            total += self.res_k.size * self.res_k.dtype.size
        if self.cfg.nov_mode == "kept" and self.any_ep and not self.use_gate_v2:
            total += self.n_kv * self.cfg.bank_size * self.d_h * 2
        if self.params.adm_gate is not None:
            total += self.n_kv * (self.d_h + 2) * 4
        return int(total)

    def state_bytes(self) -> int:
        """Exact honest byte count of every live GPU state tensor in this layer (including `_l4_cache`)."""
        return self.base_state_bytes() + self.working_set_bytes()

    def l4_host_bytes(self) -> int:
        """Exact honest byte count of L4 cold archive resident in host RAM."""
        return sum(a.host_bytes() for a in self.l4_archives if a is not None)

    def l4_disk_bytes(self) -> int:
        """Exact honest byte count of L4 cold archive stored on NVMe disk."""
        return sum(a.disk_bytes() for a in self.l4_archives if a is not None)

    def archived_kv_groups(self) -> int:
        """Number of KV groups in this layer backed by an L4 cold archive."""
        return sum(1 for a in self.l4_archives if a is not None)

    def unarchived_kv_groups(self) -> int:
        """Number of KV groups in this layer with no L4 cold archive (evictions drop permanently)."""
        return sum(1 for a in self.l4_archives if a is None)

    def dropped_kv_tokens_per_group(self) -> list[int]:
        """Non-sink KV entries permanently dropped due to missing L4 archives, per KV group.

        Derives the promoted boundary directly from live buffer shapes (zero hot-path state):
        `promoted_end = max(0, self.t - n_ring - n_med)`. Groups backed by an L4 archive
        always report 0 (this does not verify L4 archive integrity). Unarchived groups report
        `max(0, n_promoted - len(live_l2))` where `live_l2` is the set of distinct positions
        in `[SINK, promoted_end)` currently retained in L2 ep/hh.

        Note: reading this counter on unarchived groups with L2 banks evaluates pending GPU
        position arrays (batched in a single `mx.eval`).
        """
        n_ring = int(self.ring_pos.shape[0])
        n_med = int(self.med_pos.shape[0]) if self.W_med > 0 else 0
        promoted_end = max(0, int(self.t) - n_ring - n_med)
        n_prom = max(0, promoted_end - self.SINK)
        if n_prom <= 0:
            return [0] * self.n_kv

        to_eval: list[mx.array] = []
        for g in range(self.n_kv):
            if self.l4_archives[g] is not None:
                continue
            if self.K_ep_g[g] > 0:
                to_eval.append(self.ep_pos[g])
            if self.K_hh_g[g] > 0:
                to_eval.append(self.hh_pos[g])
        if to_eval:
            mx.eval(*to_eval)

        out: list[int] = []
        lo = self.SINK
        for g in range(self.n_kv):
            if self.l4_archives[g] is not None:
                out.append(0)
                continue
            live_l2: set[int] = set()
            if self.K_ep_g[g] > 0:
                live_l2.update(p for p in self.ep_pos[g].tolist() if lo <= p < promoted_end)
            if self.K_hh_g[g] > 0:
                live_l2.update(p for p in self.hh_pos[g].tolist() if lo <= p < promoted_end)
            out.append(max(0, n_prom - len(live_l2)))
        return out

    def dropped_kv_tokens(self) -> int:
        """Total non-sink KV entries permanently dropped across unarchived KV groups in this layer."""
        return sum(self.dropped_kv_tokens_per_group())

    def close_l4(self) -> None:
        for a in self.l4_archives:
            if a is not None:
                a.close()

    def _ensure_l2_packed(self) -> None:
        """Pack heterogeneous per-group ep/hh int8 stores into contiguous flat buffers with zero extra RAM."""
        if not self._l2_dirty or self._l2_total == 0:
            return
        ks_l, vs_l, k_l, v_l, pos_l = [], [], [], [], []
        for g in range(self.n_kv):
            if self.K_ep_g[g] > 0:
                k_l.append(self.ep_k[g])
                v_l.append(self.ep_v[g])
                ks_l.append(self.ep_ks[g][:, 0])
                vs_l.append(self.ep_vs[g][:, 0])
                pos_l.append(self.ep_pos[g])
            if self.K_hh_g[g] > 0:
                k_l.append(self.hh_k[g])
                v_l.append(self.hh_v[g])
                ks_l.append(self.hh_ks[g][:, 0])
                vs_l.append(self.hh_vs[g][:, 0])
                pos_l.append(self.hh_pos[g])
        self._l2_k = mx.concatenate(k_l, axis=0)
        self._l2_v = mx.concatenate(v_l, axis=0)
        self._l2_ks = mx.concatenate(ks_l, axis=0)
        self._l2_vs = mx.concatenate(vs_l, axis=0)
        self._l2_pos = mx.concatenate(pos_l, axis=0)
        # Rebind per-group lists to zero-copy slices so separate arrays are freed (no 2x RAM!)
        off = 0
        for g in range(self.n_kv):
            ne = self.K_ep_g[g]
            nh = self.K_hh_g[g]
            if ne > 0:
                self.ep_k[g] = self._l2_k[off : off + ne]
                self.ep_v[g] = self._l2_v[off : off + ne]
                self.ep_ks[g] = self._l2_ks[off : off + ne, None]
                self.ep_vs[g] = self._l2_vs[off : off + ne, None]
                self.ep_pos[g] = self._l2_pos[off : off + ne]
                off += ne
            if nh > 0:
                self.hh_k[g] = self._l2_k[off : off + nh]
                self.hh_v[g] = self._l2_v[off : off + nh]
                self.hh_ks[g] = self._l2_ks[off : off + nh, None]
                self.hh_vs[g] = self._l2_vs[off : off + nh, None]
                self.hh_pos[g] = self._l2_pos[off : off + nh]
                off += nh
        self._l2_dirty = False

    def _query_l4_packed(
        self,
        q_rot: mx.array,  # (H, C_q, D)
        top_tokens: int,
        q_np: Optional[np.ndarray] = None,
    ) -> Optional[tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]]:
        """Demand-page top L4 cold tokens for active retrieval groups, packed for Metal FlashDecode."""
        if not self.has_l4:
            return None
        G, N_REP = self.n_kv, self.n_rep
        any_toks = any(a is not None and a.n_tokens() > 0 for a in self.l4_archives)
        if not any_toks:
            return None
        if q_np is None:
            q_np = np.array(q_rot.astype(mx.float32))
        l4_cfg = self.cfg.l4_cfg
        elo = int(l4_cfg.expand_lo) if l4_cfg is not None else 0
        ehi = int(l4_cfg.expand_hi) if l4_cfg is not None else 0
        span_w = max(1, ehi - elo + 1)
        cfg_kpq = int(l4_cfg.k_per_query) if l4_cfg is not None else int(top_tokens)
        k_l, v_l, ks_l, vs_l, pos_l = [], [], [], [], []
        pos_sets: list[set[int]] = [set() for _ in range(G)]
        offs = [0]
        for g in range(G):
            arch = self.l4_archives[g]
            if arch is None or arch.n_tokens() == 0:
                offs.append(offs[-1])
                continue
            qg = q_np[g * N_REP : (g + 1) * N_REP].reshape(-1, self.d_h)
            n_rows = max(1, int(qg.shape[0]))
            k_pq = max(1, min(cfg_kpq, max(1, int(top_tokens) // (n_rows * span_w))))
            res = arch.query_per_head_topk_union(qg, k_per_q=k_pq, expand_lo=elo, expand_hi=ehi)
            if res is None:
                offs.append(offs[-1])
                continue
            pk, pv, pks, pvs, ppos = res
            k_l.append(pk); v_l.append(pv); ks_l.append(pks); vs_l.append(pvs); pos_l.append(ppos)
            pos_sets[g] = set(ppos.tolist())
            offs.append(offs[-1] + int(pk.shape[0]))
        self._l4_cache_pos_sets = pos_sets
        if offs[-1] == 0:
            return None
        return (
            mx.array(np.concatenate(k_l, axis=0)),
            mx.array(np.concatenate(v_l, axis=0)),
            mx.array(np.concatenate(ks_l, axis=0)),
            mx.array(np.concatenate(vs_l, axis=0)),
            mx.array(np.concatenate(pos_l, axis=0)),
            mx.array(offs, dtype=mx.int32),
        )

    def _compute_l4_residual_packed(
        self,
        q_rot: mx.array,  # (H, 1, D)
        dedupe_cut: int,
        attn_scale: float,
        q_np: Optional[np.ndarray] = None,
    ) -> Optional[tuple[mx.array, mx.array, mx.array, mx.array]]:
        """Compute per-head `(res_k, res_v, res_log_z_t0, res_log_neff)` for Fused Metal FlashDecode."""
        if not self.has_l4:
            return None
        G, N_REP, H, D = self.n_kv, self.n_rep, self.n_q, self.d_h
        if q_np is None:
            q_np = np.array(q_rot.astype(mx.float32))  # (H, 1, D)
        res_k = np.zeros((H, D), dtype=np.float32)
        res_v = np.zeros((H, D), dtype=np.float32)
        res_lz = np.full((H,), -np.inf, dtype=np.float32)
        res_lneff = np.full((H,), -np.inf, dtype=np.float32)

        def _eval_group(g: int) -> tuple[int, Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
            arch = self.l4_archives[g]
            if arch is None or arch.n_tokens() == 0:
                return g, None
            pos_s = self._l4_cache_pos_sets[g] if g < len(self._l4_cache_pos_sets) else None
            fetched_p = np.fromiter(pos_s, dtype=np.int32, count=len(pos_s)) if pos_s else None
            qg = q_np[g * N_REP : (g + 1) * N_REP]  # (N_REP, 1, D)
            return g, arch.compute_pruned_tail_residual_gibbs(
                qg,
                fetched_p,
                dedupe_cut=dedupe_cut,
                attn_scale=attn_scale,
            )

        if G >= 8:
            results = list(_get_l4_res_executor().map(_eval_group, range(G)))
        else:
            results = [_eval_group(g) for g in range(G)]

        any_valid = False
        for g, tup in results:
            if tup is None:
                continue
            kg, vg, lzg, lneg = tup
            hs = slice(g * N_REP, (g + 1) * N_REP)
            res_k[hs] = kg[:, 0, :]
            res_v[hs] = vg[:, 0, :]
            res_lz[hs] = lzg[:, 0, 0]
            res_lneff[hs] = lneg[:, 0, 0]
            any_valid = True
        if not any_valid:
            return None
        return (
            mx.array(res_k, dtype=mx.float32),
            mx.array(res_v, dtype=mx.float32),
            mx.array(res_lz, dtype=mx.float32),
            mx.array(res_lneff, dtype=mx.float32),
        )

    def _compute_novelty(self, k_raw: mx.array) -> mx.array:
        G, C, d = k_raw.shape
        mode = self.cfg.nov_mode
        if mode == "none":
            return mx.ones((G, C), dtype=mx.float32)
        kn = _l2_norm(k_raw.astype(mx.float32))
        if mode == "kept":
            if self._bank_raw_k.shape[1] > 0:
                sim_bank = mx.max(mx.matmul(kn, self._bank_raw_k.astype(mx.float32).transpose(0, 2, 1)), axis=-1)
            else:
                sim_bank = mx.full((G, C), -1.0, dtype=mx.float32)
            sim_c = mx.matmul(kn, kn.transpose(0, 2, 1))
            ci = mx.arange(C)
            sim_c = mx.where((ci[None, :] < ci[:, None])[None], sim_c, -1.0)
            sim_in = mx.max(sim_c, axis=-1)
            max_sim = mx.maximum(sim_bank, sim_in)
            nov = mx.where(max_sim < -0.5, mx.ones_like(max_sim), 1.0 - max_sim)
            return mx.clip(nov, 0.0, 1.0)
        if mode == "sm_lev":
            P = self.P_inv
            f, lam = self.cfg.sm_forget, self.cfg.sm_lam
            novs = []
            eye_d = mx.eye(d, dtype=mx.float32)[None]
            for b0 in range(0, C, 32):
                b1 = min(b0 + 32, C)
                K_blk = kn[:, b0:b1, :]
                b = b1 - b0
                PKt = mx.matmul(P, K_blk.transpose(0, 2, 1))
                ku = mx.maximum(mx.sum(K_blk * PKt.transpose(0, 2, 1), axis=-1), 0.0)
                novs.append(ku / (1.0 + ku))
                M = mx.eye(b, dtype=mx.float32)[None] + mx.matmul(K_blk, PKt)
                M_inv = mx.linalg.inv(M, stream=mx.cpu)
                P = P - mx.matmul(mx.matmul(PKt, M_inv), PKt.transpose(0, 2, 1))
                decay_b = f ** b
                P = decay_b * P + (1.0 - decay_b) * (eye_d / lam)
            self.P_inv = P
            return mx.concatenate(novs, axis=1)
        if mode == "reservoir":
            kn_np = np.array(kn)
            res_np = np.array(self.res_k)
            nov_np = np.ones((G, C), dtype=np.float32)
            for c in range(C):
                if self.res_n > 0:
                    m = min(self.res_n, 512)
                    sims = np.einsum("gmd,gd->gm", res_np[:, :m, :], kn_np[:, c, :])
                    nov_np[:, c] = 1.0 - sims.max(axis=-1)
                if self.res_n < 512:
                    res_np[:, self.res_n, :] = kn_np[:, c, :]
                else:
                    j = int(self._rng.integers(0, self.res_n + 1))
                    if j < 512:
                        res_np[:, j, :] = kn_np[:, c, :]
                self.res_n += 1
            self.res_k = mx.array(res_np)
            return mx.array(nov_np)
        raise ValueError(f"Unknown nov_mode: {mode}")

    def forward_chunk(
        self,
        q_raw: mx.array,  # (H, C, d) float32 or bfloat16
        k_raw: mx.array,  # (G, C, d) float32 or bfloat16
        q_rot: mx.array,  # (H, C, d) float32 or bfloat16
        k_rot: mx.array,  # (G, C, d) float32 or bfloat16
        v: mx.array,      # (G, C, d) float32 or bfloat16
        query_l4: bool = False,
        scale: Optional[float] = None,
        custom_mask: Optional[mx.array] = None,
        custom_mask_is_additive: bool = False,
    ) -> mx.array:
        H, C, d = q_raw.shape
        G, N_REP = self.n_kv, self.n_rep
        p = self.params
        attn_scale = float(d ** -0.5) if scale is None else float(scale)

        # 1. L3: Gated-Delta read track
        if self.use_delta:
            q_raw_f = q_raw.astype(mx.float32)
            k_raw_f = k_raw.astype(mx.float32)
            v_f = v.astype(mx.float32)
            pk_r = _l2_norm(mx.matmul(k_raw_f, p.r_wk))
            pq_r = _l2_norm(mx.matmul(q_raw_f, p.r_wq)).reshape(G, N_REP, C, d)
            ga_r, be_r = _delta_gates(k_raw_f, p.r_bgamma, p.r_wgamma, p.r_bbeta, p.r_wbeta, p.r_beta_scale)
            v_r = v_f if p.r_wv is None else mx.matmul(v_f, p.r_wv)
            if C == 1:
                d_out, s_new = _delta_step_1(self.S.astype(mx.float32), pk_r[:, 0, :], pq_r[:, :, 0, :], v_r[:, 0, :], ga_r[:, 0, :], be_r[:, 0])
                self.S = s_new.astype(self.dsdtype)
                delta_out = (d_out[:, :, None, :]).reshape(H, 1, d)
            else:
                d_out, s_new = gated_delta_scan_metal(self.S.astype(mx.float32), pk_r, pq_r, v_r, ga_r, be_r)
                self.S = s_new.astype(self.dsdtype)
                delta_out = d_out.reshape(H, C, d)
            delta_out = delta_out * (p.r_gain[:, None, :] * (p.delta_scale * self.cfg.delta_gain_scale))
        else:
            delta_out = None

        # 2. Episodic admission score (skipped here when using zero-state L1-exit gate v2!)
        if self.any_ep and not self.use_gate_v2:
            k_raw_f = k_raw.astype(mx.float32)
            v_f = v.astype(mx.float32)
            if self.cfg.ep_score_mode != "nov_only":
                pk_a = _l2_norm(mx.matmul(k_raw_f, p.a_wk))
                ga_a, be_a = _delta_gates(k_raw_f, p.a_bgamma, p.a_wgamma, p.a_bbeta, p.a_wbeta, p.a_beta_scale)
                if C == 1:
                    err_a, sa_new = _delta_step_1(self.S_adm.astype(mx.float32), pk_a[:, 0, :], None, v_f[:, 0, :], ga_a[:, 0, :], be_a[:, 0])
                    self.S_adm = sa_new.astype(self.dsdtype)
                    err_a = err_a[:, None, :]
                else:
                    err_a, sa_new = gated_delta_adm_metal(self.S_adm.astype(mx.float32), pk_a, v_f, ga_a, be_a)
                    self.S_adm = sa_new.astype(self.dsdtype)
                inn = mx.sqrt(mx.sum(err_a * err_a, axis=-1) + 1e-12)
                if self.cfg.ep_score_mode == "nov_rel_inn":
                    inn = inn / mx.sqrt(mx.sum(v_f * v_f, axis=-1) + 1e-6)
            else:
                inn = mx.ones((G, C), dtype=mx.float32)

            nov = mx.ones((G, C), dtype=mx.float32) if self.cfg.ep_score_mode == "inn_only" else self._compute_novelty(k_raw_f)
            if self.cfg.ep_score_mode == "gate" and p.adm_gate is not None:
                feats, self.prev_k_norm, self.prev_nov, self.prev_inn = build_causal_gate_features(
                    k_raw_f, v_f, nov, inn, self.prev_k_norm, self.prev_nov, self.prev_inn
                )
                ep_chunk = p.adm_gate.score(feats)
            else:
                ep_chunk = nov * inn
        else:
            ep_chunk = mx.zeros((G, C), dtype=mx.float32)

        # 3. Subset softmax read over L0 U L2_ep[g] U L2_hh[g] (U L4[g]) U L1_med U L1_hot U chunk
        t0 = self.t
        q_pos = t0 + mx.arange(C, dtype=mx.int32)
        n_sk = self.n_sink
        n_med = self.med_k.shape[1]
        n_rg = self.ring_k.shape[1]
        use_sharp = self.cfg.use_sharp and (p.eta is not None)

        use_val_res = bool(self.has_l4 and self.cfg.l4_cfg is not None and getattr(self.cfg.l4_cfg, "value_residual", False))
        # FAST PATH (v0.8.0): Single-dispatch Fused Metal int8 FlashDecoding on C==1 INCLUDING
        # native 1-slot Zero-Drop Value Moment Residual + Gibbs Variational Calibration!
        can_flash = (
            C == 1
            and custom_mask is None
            and self.cfg.use_flash_decode
            and self.l2_bits == 8
            and self.sdtype == mx.bfloat16
            and not use_sharp
            and (not self.any_hh)
            and (0 < self.d_h <= 256)
            and (self.d_h % 32 == 0)
            and (self.n_q % self.n_kv == 0)
        )
        if can_flash:
            dedupe_cut_int = max(0, t0 - n_rg - n_med)
            self._ensure_l2_packed()
            res_v_in: Optional[mx.array] = None
            res_lz_in: Optional[mx.array] = None
            if self.has_l4 and self.cfg.l4_cfg is not None:
                ref_int = max(1, int(self.cfg.l4_cfg.refresh_interval))
                did_refresh = False
                _rec = None
                q_np_shared: Optional[np.ndarray] = None
                # refresh_interval is the cap; the default FixedPolicy is exactly `cache None or age >= cap`
                if self.refresh_policy.should_refresh(self._l4_cache is None, self._l4_cache_age, ref_int, q_raw):
                    _rec = _probe._ACTIVE  # opt-in refresh recorder; None by default
                    if _rec is not None:
                        _rec.refresh_begin(self, q_rot, q_raw, "flash")
                    q_np_shared = np.array(q_rot.astype(mx.float32))
                    self._l4_cache = self._query_l4_packed(
                        q_rot, top_tokens=self.cfg.l4_cfg.effective_top_tokens(), q_np=q_np_shared
                    )
                    self._l4_cache_age = 0
                    did_refresh = True
                l4_pack = self._l4_cache
                self._l4_cache_age += 1
                if use_val_res:
                    if did_refresh or self._l4_res_v is None:
                        rtup = self._compute_l4_residual_packed(
                            q_rot, dedupe_cut=dedupe_cut_int, attn_scale=attn_scale, q_np=q_np_shared
                        )
                        if rtup is not None:
                            rk, rv, rlz, rlneff = rtup
                            self._l4_res_k = rk
                            self._l4_res_v = rv
                            self._l4_res_log_neff = rlneff
                            res_v_in = rv
                            res_lz_in = rlz
                        else:
                            self._l4_res_k = None
                            self._l4_res_v = None
                            self._l4_res_log_neff = None
                    elif self._l4_res_k is not None and self._l4_res_v is not None and self._l4_res_log_neff is not None:
                        # Intermediate decode step between refreshes: 0 CPU syncs, 0 NVMe reads, 100% GPU Gibbs recalibration!
                        q_f32 = q_rot[:, 0, :].astype(mx.float32)
                        s_t = mx.sum(q_f32 * self._l4_res_k, axis=-1) * attn_scale
                        res_v_in = self._l4_res_v
                        res_lz_in = self._l4_res_log_neff + s_t
                if _rec is not None:
                    _rec.refresh_end(self)
            else:
                l4_pack = None
            l2_k_in = self._l2_k if self._l2_k is not None else mx.zeros((0, d), dtype=mx.int8)
            l2_v_in = self._l2_v if self._l2_v is not None else mx.zeros((0, d), dtype=mx.int8)
            l2_ks_in = self._l2_ks if self._l2_ks is not None else mx.ones((0,), dtype=mx.float16)
            l2_vs_in = self._l2_vs if self._l2_vs is not None else mx.ones((0,), dtype=mx.float16)
            l2_pos_in = self._l2_pos if self._l2_pos is not None else mx.full((0,), -1, dtype=mx.int32)
            med_ks_2d = self.med_ks[:, :, 0] if (self.med_ks is not None and n_med > 0) else mx.ones((G, 0), dtype=mx.float16)
            med_vs_2d = self.med_vs[:, :, 0] if (self.med_vs is not None and n_med > 0) else mx.ones((G, 0), dtype=mx.float16)
            sub_out = flash_decode_int8_metal(
                q_rot[:, 0, :],
                self.sink_k, self.sink_v,
                self.ring_k, self.ring_v,
                k_rot[:, 0, :].astype(mx.bfloat16),
                v[:, 0, :].astype(mx.bfloat16),
                self.med_k, self.med_v, med_ks_2d, med_vs_2d,
                l2_k_in, l2_v_in, l2_ks_in, l2_vs_in, l2_pos_in, self._l2_off,
                n_sk=n_sk, n_rg=n_rg, n_med=n_med,
                dedupe_cut=dedupe_cut_int, sink_min_pos=self.SINK,
                l4_k=l4_pack[0] if l4_pack is not None else None,
                l4_v=l4_pack[1] if l4_pack is not None else None,
                l4_ks=l4_pack[2] if l4_pack is not None else None,
                l4_vs=l4_pack[3] if l4_pack is not None else None,
                l4_pos=l4_pack[4] if l4_pack is not None else None,
                l4_off=l4_pack[5] if l4_pack is not None else None,
                scale=attn_scale,
                res_v=res_v_in,
                res_log_z=res_lz_in,
            )
            chunk_hh = mx.zeros((G, 1), dtype=mx.float32)
        else:
            dedupe_cut_int = max(0, t0 - n_rg - n_med)
            dedupe_cut = mx.full((C,), dedupe_cut_int, dtype=mx.int32)
            sk_pos = mx.arange(n_sk, dtype=mx.int32)[None, :] if n_sk > 0 else None
            m_med_base = mx.ones((C, n_med), dtype=mx.bool_) if n_med > 0 else None
            m_rg_base = mx.ones((C, n_rg), dtype=mx.bool_) if n_rg > 0 else None
            dist_ch = q_pos[:, None] - q_pos[None, :]
            if custom_mask is not None and int(custom_mask.shape[2]) == C and C > 1:
                # Caller supplied an explicit per-query custom mask: honor it verbatim on the current chunk.
                m_ch_base = mx.ones((C, C), dtype=mx.bool_)
            else:
                m_ch_base = dist_ch >= 0
            m_sk_base = (sk_pos < dedupe_cut[:, None]) if n_sk > 0 else None

            decay_hh = self.cfg.hh_decay ** (C / 128.0)
            q_rot_f = q_rot.astype(mx.float32)
            k_rot_f = k_rot.astype(mx.float32)
            v_f = v.astype(mx.float32)

            # Optional L4 demand-paging on query prefill chunks OR L4-guided streaming prefill,
            # with exact per-query causal candidate masks (zero future-token leakage!)
            l4_chunk_pages: list[Optional[tuple]] = [None] * G
            l4_chunk_masks: list[Optional[np.ndarray]] = [None] * G
            l4_guide = bool(
                (not query_l4)
                and self.has_l4
                and self.cfg.l4_cfg is not None
                and self.cfg.l4_cfg.l4_prefill_guide
                and C > 1
            )
            if query_l4 and self.has_l4 and self.cfg.l4_cfg is not None:
                _rec = _probe._ACTIVE if C == 1 else None  # opt-in recorder; this path queries every step
                if _rec is not None:
                    _rec.refresh_begin(self, q_rot, q_raw, "generic")
                q_all_np = np.array(q_rot_f)  # (H, C, d)
                k_pq = int(self.cfg.l4_cfg.k_per_query)
                elo = int(self.cfg.l4_cfg.expand_lo)
                ehi = int(self.cfg.l4_cfg.expand_hi)
                for g in range(G):
                    arch = self.l4_archives[g]
                    if arch is not None and arch.n_tokens() > 0:
                        qg_3d = q_all_np[g * N_REP : (g + 1) * N_REP]  # (N_REP, C, d)
                        res_c = arch.query_per_token_causal(
                            qg_3d, k_per_q=k_pq, expand_lo=elo, expand_hi=ehi
                        )
                        if res_c is not None:
                            l4_chunk_pages[g] = res_c[:5]
                            l4_chunk_masks[g] = res_c[5]
                if _rec is not None:
                    _rec.refresh_end(self, positions=[p[4] if p is not None else None for p in l4_chunk_pages])
            elif l4_guide:
                # Sample causal anchor positions across the chunk; token i only attends to latest anchor <= i!
                stride_q = max(1, C // 4)
                anchor_idxs = list(range(0, C, stride_q))
                q_rep_np = np.array(q_rot_f[:, anchor_idxs, :])  # (H, n_anchors, d)
                top_g = int(self.cfg.l4_cfg.l4_guide_tokens)
                k_guide = max(1, top_g // max(1, N_REP))
                tok_to_anchor = np.arange(C, dtype=np.int32) // stride_q
                for g in range(G):
                    arch = self.l4_archives[g]
                    if arch is not None and arch.n_tokens() > 0:
                        qg_rep = q_rep_np[g * N_REP : (g + 1) * N_REP]  # (N_REP, n_anchors, d)
                        res_c = arch.query_per_token_causal(
                            qg_rep, k_per_q=k_guide, expand_lo=0, expand_hi=0
                        )
                        if res_c is not None:
                            l4_chunk_pages[g] = res_c[:5]
                            l4_chunk_masks[g] = res_c[5][tok_to_anchor]

            sub_parts = []
            med_hh_new = []
            ring_hh_new = []
            chunk_hh_list = []
            fast_bf16_attn = bool(self.cfg.fast_bf16_backbone and not use_sharp and C > 1 and custom_mask is None and not use_val_res)
            kv_len_cur = t0 + C
            cm_hm = int(custom_mask.shape[1]) if custom_mask is not None else 0
            cm_sm = int(custom_mask.shape[2]) if custom_mask is not None else 0

            for g in range(G):
                n_ep = self.K_ep_g[g]
                n_hh = self.K_hh_g[g]
                hs = slice(g * N_REP, (g + 1) * N_REP)
                qg = q_rot_f[hs]  # (N_REP, C, d)

                kp_l, vp_l, mp_l = [], [], []
                pos_l: list[mx.array] = []
                if n_sk > 0:
                    kp_l.append(self.sink_k[g, :n_sk, :].astype(mx.float32))
                    vp_l.append(self.sink_v[g, :n_sk, :].astype(mx.float32))
                    mp_l.append(m_sk_base)
                    if custom_mask is not None:
                        pos_l.append(mx.arange(n_sk, dtype=mx.int32))
                if n_ep > 0:
                    if self.l2_bits == 4:
                        kp_l.append(_dequant_int4_g32(self.ep_k[g], self.ep_ks[g]))
                        vp_l.append(_dequant_int4_g32(self.ep_v[g], self.ep_vs[g]))
                    elif self.l2_bits == 8:
                        kp_l.append(_dequant_int8_tok(self.ep_k[g], self.ep_ks[g]))
                        vp_l.append(_dequant_int8_tok(self.ep_v[g], self.ep_vs[g]))
                    else:
                        kp_l.append(self.ep_k[g].astype(mx.float32))
                        vp_l.append(self.ep_v[g].astype(mx.float32))
                    mp_l.append((self.ep_pos[g][None, :] >= self.SINK) & (self.ep_pos[g][None, :] < dedupe_cut[:, None]))
                    if custom_mask is not None:
                        pos_l.append(self.ep_pos[g])
                if n_hh > 0:
                    if self.l2_bits == 4:
                        kp_l.append(_dequant_int4_g32(self.hh_k[g], self.hh_ks[g]))
                        vp_l.append(_dequant_int4_g32(self.hh_v[g], self.hh_vs[g]))
                    elif self.l2_bits == 8:
                        kp_l.append(_dequant_int8_tok(self.hh_k[g], self.hh_ks[g]))
                        vp_l.append(_dequant_int8_tok(self.hh_v[g], self.hh_vs[g]))
                    else:
                        kp_l.append(self.hh_k[g].astype(mx.float32))
                        vp_l.append(self.hh_v[g].astype(mx.float32))
                    mp_l.append((self.hh_pos[g][None, :] >= self.SINK) & (self.hh_pos[g][None, :] < dedupe_cut[:, None]))
                    if custom_mask is not None:
                        pos_l.append(self.hh_pos[g])
                n_l4_g = 0
                if l4_chunk_pages[g] is not None:
                    pk4, pv4, pks4, pvs4, ppos4 = l4_chunk_pages[g]
                    n_l4_g = int(pk4.shape[0])
                    kp_l.append(_dequant_int8_tok(mx.array(pk4), mx.array(pks4)[:, None]))
                    vp_l.append(_dequant_int8_tok(mx.array(pv4), mx.array(pvs4)[:, None]))
                    ppos4_mx = mx.array(ppos4)
                    l4_valid = (ppos4_mx[None, :] >= self.SINK) & (ppos4_mx[None, :] < dedupe_cut[:, None])
                    if l4_chunk_masks[g] is not None:
                        l4_valid = l4_valid & mx.array(l4_chunk_masks[g], dtype=mx.bool_)
                    mp_l.append(l4_valid)
                    if custom_mask is not None:
                        pos_l.append(ppos4_mx)
                if n_med > 0:
                    if self.l2_bits == 4:
                        kp_l.append(_dequant_int4_g32(self.med_k[g], self.med_ks[g]))
                        vp_l.append(_dequant_int4_g32(self.med_v[g], self.med_vs[g]))
                    elif self.l2_bits == 8:
                        kp_l.append(_dequant_int8_tok(self.med_k[g], self.med_ks[g]))
                        vp_l.append(_dequant_int8_tok(self.med_v[g], self.med_vs[g]))
                    else:
                        kp_l.append(self.med_k[g].astype(mx.float32))
                        vp_l.append(self.med_v[g].astype(mx.float32))
                    mp_l.append(m_med_base)
                    if custom_mask is not None:
                        pos_l.append(self.med_pos)
                if n_rg > 0:
                    kp_l.append(self.ring_k[g].astype(mx.float32))
                    vp_l.append(self.ring_v[g].astype(mx.float32))
                    mp_l.append(m_rg_base)
                    if custom_mask is not None:
                        pos_l.append(self.ring_pos)
                kp_l.append(k_rot_f[g])
                vp_l.append(v_f[g])
                mp_l.append(m_ch_base)
                if custom_mask is not None:
                    pos_l.append(q_pos)

                Kg = mx.concatenate(kp_l, axis=0)  # (P, d)
                Vg = mx.concatenate(vp_l, axis=0)  # (P, d)
                valid_g = mx.concatenate(mp_l, axis=1)  # (C, P)

                if fast_bf16_attn and n_hh == 0:
                    # Fused MLX SDPA directly in bf16 (no materialized (N_REP, C, P) attention tensor!)
                    mask_sdpa = mx.where(valid_g[None, None, :, :], mx.array(0.0, dtype=mx.bfloat16), mx.array(-1e9, dtype=mx.bfloat16))
                    og = mx.fast.scaled_dot_product_attention(
                        qg[None].astype(mx.bfloat16),
                        Kg[None, None].astype(mx.bfloat16),
                        Vg[None, None].astype(mx.bfloat16),
                        scale=attn_scale,
                        mask=mask_sdpa,
                    )[0].astype(mx.float32)
                    sub_parts.append(og)
                    med_hh_new.append(self.med_hh[g] if n_med > 0 else mx.zeros((0,), dtype=mx.float32))
                    ring_hh_new.append(self.ring_hh[g] if n_rg > 0 else mx.zeros((0,), dtype=mx.float32))
                    chunk_hh_list.append(mx.zeros((C,), dtype=mx.float32))
                    continue

                if fast_bf16_attn:
                    logits = mx.matmul(qg.astype(mx.bfloat16), Kg.astype(mx.bfloat16).T).astype(mx.float32) * attn_scale
                else:
                    logits = mx.matmul(qg, Kg.T) * attn_scale  # (N_REP, C, P)
                if use_sharp:
                    logits = logits * p.eta[hs][:, None, None]
                    b_l = []
                    if n_sk > 0:
                        b_l.append(mx.broadcast_to(p.b_sink[hs][:, None, None], (N_REP, 1, n_sk)))
                    n_st = n_ep + n_hh + n_l4_g
                    if n_st > 0:
                        b_l.append(mx.broadcast_to(p.b_store[hs][:, None, None], (N_REP, 1, n_st)))
                    b_l.append(mx.zeros((N_REP, 1, n_med + n_rg + C), dtype=mx.float32))
                    logits = logits + mx.concatenate(b_l, axis=-1)

                if custom_mask is not None:
                    pos_g = mx.concatenate(pos_l, axis=0)  # (P,)
                    pos_safe = mx.clip(pos_g, 0, max(0, kv_len_cur - 1))
                    mg_src = custom_mask[0, 0:1] if cm_hm == 1 else custom_mask[0, hs]  # (1 or N_REP, Sm, kv_len)
                    if cm_sm == 1 and C > 1:
                        mg_src = mx.broadcast_to(mg_src, (mg_src.shape[0], C, mg_src.shape[2]))
                    m_sel = mx.take(mg_src, pos_safe, axis=-1)  # (1 or N_REP, C, P)
                    if custom_mask_is_additive:
                        m_sel_f = m_sel.astype(mx.float32)
                        neg_thr = -1e8 if m_sel.dtype == mx.float32 else -6e4
                        eff_valid = valid_g[None, :, :] & mx.isfinite(m_sel_f) & (m_sel_f > neg_thr)
                        logits = logits + mx.where(eff_valid, m_sel_f, 0.0)
                    else:
                        eff_valid = valid_g[None, :, :] & m_sel
                    any_valid = mx.any(eff_valid, axis=-1, keepdims=True)
                    logits_masked = mx.where(eff_valid, logits, -mx.inf)
                    safe_logits = mx.where(any_valid, logits_masked, 0.0)
                    A = mx.where(any_valid, mx.softmax(safe_logits, axis=-1), 0.0)
                else:
                    eff_valid = valid_g[None, :, :]
                    any_valid = mx.any(eff_valid, axis=-1, keepdims=True)
                    logits_masked = mx.where(eff_valid, logits, -mx.inf)
                    safe_logits = mx.where(any_valid, logits_masked, 0.0)
                    A = mx.where(any_valid, mx.softmax(safe_logits, axis=-1), 0.0)  # (N_REP, C, P)
                if fast_bf16_attn:
                    og = mx.matmul(A.astype(mx.bfloat16), Vg.astype(mx.bfloat16)).astype(mx.float32)
                else:
                    og = mx.matmul(A, Vg)  # (N_REP, C, d)
                if use_val_res and custom_mask is None and self.l4_archives[g] is not None and self.l4_archives[g].n_tokens() > 0:
                    arch_g = self.l4_archives[g]
                    fetched_p = l4_chunk_pages[g][4] if l4_chunk_pages[g] is not None else None
                    res_tup = arch_g.compute_pruned_tail_residual(
                        np.array(qg),
                        fetched_p,
                        dedupe_cut=max(0, t0 - n_rg - n_med),
                        attn_scale=attn_scale,
                    )
                    if res_tup is not None:
                        v_res_np, log_z_res_np = res_tup
                        lse_gpu = mx.logsumexp(safe_logits, axis=-1, keepdims=True)  # (N_REP, C, 1)
                        lse_gpu = mx.where(any_valid, lse_gpu, -mx.inf)
                        log_z_mx = mx.array(log_z_res_np)
                        v_res_mx = mx.array(v_res_np)
                        m_merge = mx.maximum(lse_gpu, log_z_mx)
                        w_gpu = mx.where(mx.isfinite(m_merge), mx.exp(lse_gpu - m_merge), 0.0)
                        w_res = mx.where(mx.isfinite(m_merge), mx.exp(log_z_mx - m_merge), 0.0)
                        og = (w_gpu * og + w_res * v_res_mx) / mx.maximum(w_gpu + w_res, 1e-30)
                if use_sharp and p.w_mass is not None:
                    mu = mx.sigmoid(mx.sum(q_raw.astype(mx.float32)[hs] * p.w_mass[hs][:, None, :], axis=-1) * (d ** -0.5) + p.b_mass[hs][:, None])
                    og = og * mu[:, :, None]
                sub_parts.append(og)

                if n_hh > 0:
                    a_grp = mx.max(A, axis=0) if self.cfg.hh_agg == "max" else mx.mean(A, axis=0)  # (C, P)
                    a_sum = mx.sum(a_grp, axis=0)  # (P,)
                    off = n_sk + n_ep
                    live_hh = self.hh_pos[g] >= self.SINK
                    self.hh_score[g] = mx.where(live_hh, self.hh_score[g] * decay_hh + a_sum[off : off + n_hh], -1e30)
                    off += n_hh + n_l4_g
                    med_hh_new.append((self.med_hh[g] * decay_hh + a_sum[off : off + n_med]) if n_med > 0 else mx.zeros((0,), dtype=mx.float32))
                    off += n_med
                    ring_hh_new.append((self.ring_hh[g] * decay_hh + a_sum[off : off + n_rg]) if n_rg > 0 else mx.zeros((0,), dtype=mx.float32))
                    chunk_hh_list.append(a_sum[off + n_rg : off + n_rg + C])
                else:
                    med_hh_new.append(self.med_hh[g] if n_med > 0 else mx.zeros((0,), dtype=mx.float32))
                    ring_hh_new.append(self.ring_hh[g] if n_rg > 0 else mx.zeros((0,), dtype=mx.float32))
                    chunk_hh_list.append(mx.zeros((C,), dtype=mx.float32))

            sub_out = mx.concatenate(sub_parts, axis=0)  # (H, C, d)
            if n_med > 0:
                self.med_hh = mx.stack(med_hh_new, axis=0)
            if n_rg > 0:
                self.ring_hh = mx.stack(ring_hh_new, axis=0)
            chunk_hh = mx.stack(chunk_hh_list, axis=0)

        # 4. Update L0 (sinks)
        if t0 < self.SINK:
            take = min(self.SINK - t0, C)
            if t0 == 0 and take == self.SINK:
                self.sink_k = k_rot[:, :self.SINK, :].astype(self.sdtype)
                self.sink_v = v[:, :self.SINK, :].astype(self.sdtype)
            else:
                sk_l = [self.sink_k[:, :t0, :], k_rot[:, :take, :].astype(self.sdtype)]
                sv_l = [self.sink_v[:, :t0, :], v[:, :take, :].astype(self.sdtype)]
                rem = self.SINK - (t0 + take)
                if rem > 0:
                    sk_l.append(self.sink_k[:, t0 + take:, :])
                    sv_l.append(self.sink_v[:, t0 + take:, :])
                self.sink_k = mx.concatenate(sk_l, axis=1)
                self.sink_v = mx.concatenate(sv_l, axis=1)
            self.n_sink = min(self.SINK, t0 + take)

        # 5. L1_hot -> (optional L1_med chronological int8 FIFO) -> L2 per-group promotion
        comb_k = mx.concatenate([self.ring_k, k_rot.astype(self.sdtype)], axis=1) if n_rg > 0 else k_rot.astype(self.sdtype)
        comb_v = mx.concatenate([self.ring_v, v.astype(self.sdtype)], axis=1) if n_rg > 0 else v.astype(self.sdtype)
        comb_pos = mx.concatenate([self.ring_pos, q_pos], axis=0) if n_rg > 0 else q_pos
        comb_ep = mx.concatenate([self.ring_ep, ep_chunk], axis=1) if n_rg > 0 else ep_chunk
        comb_hh = mx.concatenate([self.ring_hh, chunk_hh], axis=1) if n_rg > 0 else chunk_hh

        n_comb = comb_pos.shape[0]
        exit_thresh = (self.W + self.decode_slack) if (C == 1 and self.decode_slack > 0) else self.W
        if n_comb > exit_thresh:
            n_exit = n_comb - self.W
            ex_pos = comb_pos[:n_exit]

            # Zero-state L1-exit gate v2: un-rotate exiting + lookahead tokens (legally inside L1_hot!)
            v2_scores: Optional[mx.array] = None
            look_extra = max(1, self.cfg.span_pool_k)
            if self.use_gate_v2:
                m_take = min(n_comb, n_exit + look_extra)
                k_rot_sub = comb_k[:, :m_take, :].astype(mx.float32)
                p_sub = comb_pos[:m_take]
                k_raw_sub = _inverse_rope(k_rot_sub, p_sub, self._inv_freq)
                v_sub = comb_v[:, :m_take, :].astype(mx.float32)
                n_score = min(m_take, n_exit + max(0, self.cfg.span_pool_k - 1))
                if self.prev_exit_k is not None:
                    k_in = mx.concatenate([self.prev_exit_k, k_raw_sub], axis=1)
                    v_in = mx.concatenate([mx.zeros((G, 1, d), dtype=mx.float32), v_sub], axis=1)
                    feats_v2 = build_l1_exit_features(k_in, v_in, n_score + 1)[:, 1 : 1 + n_score, :]
                else:
                    feats_v2 = build_l1_exit_features(k_raw_sub, v_sub, n_score)
                self.prev_exit_k = k_raw_sub[:, n_exit - 1 : n_exit, :]
                v2_scores = p.adm_gate.score(feats_v2)  # (G, n_score)

            # Quantize exiting L1_hot tokens once & compute right-looking pooled scores
            ex_k_list, ex_v_list, ex_ks_list, ex_vs_list, ex_ep_list = [], [], [], [], []
            for g in range(G):
                ex_k_f = comb_k[g, :n_exit, :].astype(mx.float32)
                ex_v_f = comb_v[g, :n_exit, :].astype(mx.float32)
                if self.l2_bits == 4:
                    ek, eks = _quant_int4_g32(ex_k_f)
                    ev, evs = _quant_int4_g32(ex_v_f)
                elif self.l2_bits == 8:
                    ek, eks = _quant_int8_tok(ex_k_f)
                    ev, evs = _quant_int8_tok(ex_v_f)
                else:
                    ek, eks = comb_k[g, :n_exit, :], None
                    ev, evs = comb_v[g, :n_exit, :], None
                ex_k_list.append(ek)
                ex_v_list.append(ev)
                ex_ks_list.append(eks)
                ex_vs_list.append(evs)
                ep_g_seq = v2_scores[g] if v2_scores is not None else comb_ep[g]
                if self.cfg.span_pool_k > 1:
                    ep_g_raw = _span_max_pool_1d(ep_g_seq, self.cfg.span_pool_k, right_decay=self.cfg.span_pool_alpha)[:n_exit]
                else:
                    ep_g_raw = ep_g_seq[:n_exit]
                ex_ep_list.append(ep_g_raw)

            # Route through optional L1_med chronological FIFO before L2 promotion
            if self.W_med > 0:
                ek_all = mx.stack(ex_k_list, axis=0)
                ev_all = mx.stack(ex_v_list, axis=0)
                eep_all = mx.stack(ex_ep_list, axis=0)
                ehh_all = comb_hh[:, :n_exit]
                m_k = mx.concatenate([self.med_k, ek_all], axis=1) if n_med > 0 else ek_all
                m_v = mx.concatenate([self.med_v, ev_all], axis=1) if n_med > 0 else ev_all
                m_pos = mx.concatenate([self.med_pos, ex_pos], axis=0) if n_med > 0 else ex_pos
                m_ep = mx.concatenate([self.med_ep, eep_all], axis=1) if n_med > 0 else eep_all
                m_hh = mx.concatenate([self.med_hh, ehh_all], axis=1) if n_med > 0 else ehh_all
                if self.l2_quant:
                    eks_all = mx.stack(ex_ks_list, axis=0)
                    evs_all = mx.stack(ex_vs_list, axis=0)
                    m_ks = mx.concatenate([self.med_ks, eks_all], axis=1) if n_med > 0 else eks_all
                    m_vs = mx.concatenate([self.med_vs, evs_all], axis=1) if n_med > 0 else evs_all
                else:
                    m_ks, m_vs = None, None

                n_m_comb = m_pos.shape[0]
                if n_m_comb > self.W_med:
                    n_m_exit = n_m_comb - self.W_med
                    prom_pos = m_pos[:n_m_exit]
                    prom_k = [m_k[g, :n_m_exit] for g in range(G)]
                    prom_v = [m_v[g, :n_m_exit] for g in range(G)]
                    prom_ks = [m_ks[g, :n_m_exit] if self.l2_quant else None for g in range(G)]
                    prom_vs = [m_vs[g, :n_m_exit] if self.l2_quant else None for g in range(G)]
                    prom_ep = [m_ep[g, :n_m_exit] for g in range(G)]
                    prom_hh = m_hh[:, :n_m_exit]
                    self.med_k = m_k[:, n_m_exit:, :]
                    self.med_v = m_v[:, n_m_exit:, :]
                    self.med_pos = m_pos[n_m_exit:]
                    self.med_ep = m_ep[:, n_m_exit:]
                    self.med_hh = m_hh[:, n_m_exit:]
                    if self.l2_quant:
                        self.med_ks = m_ks[:, n_m_exit:, :]
                        self.med_vs = m_vs[:, n_m_exit:, :]
                    do_promote = True
                else:
                    self.med_k, self.med_v, self.med_pos = m_k, m_v, m_pos
                    self.med_ep, self.med_hh = m_ep, m_hh
                    if self.l2_quant:
                        self.med_ks, self.med_vs = m_ks, m_vs
                    do_promote = False
            else:
                prom_pos = ex_pos
                prom_k, prom_v = ex_k_list, ex_v_list
                prom_ks, prom_vs = ex_ks_list, ex_vs_list
                prom_ep, prom_hh = ex_ep_list, comb_hh[:, :n_exit]
                do_promote = True

            if do_promote:
                prom_valid = prom_pos >= self.SINK
                self._l2_dirty = True
                ref_int = max(1, int(self.cfg.l4_cfg.refresh_interval)) if (self.cfg.l4_cfg is not None) else 1
                l4_invalidated = bool(self._l4_cache is not None and ref_int <= 1)
                for g in range(G):
                    n_ep = self.K_ep_g[g]
                    n_hh = self.K_hh_g[g]
                    arch = self.l4_archives[g]
                    if n_ep == 0 and n_hh == 0 and arch is None:
                        continue
                    ex_k_s, ex_ks = prom_k[g], prom_ks[g]
                    ex_v_s, ex_vs = prom_v[g], prom_vs[g]
                    ev_ep_k = ev_ep_v = ev_ep_ks = ev_ep_vs = ev_ep_pos = None

                    if n_ep == 0 and n_hh == 0 and arch is not None:
                        ev_ep_k = ex_k_s
                        ev_ep_v = ex_v_s
                        ev_ep_ks = ex_ks
                        ev_ep_vs = ex_vs
                        ev_ep_pos = prom_pos

                    if n_ep > 0:
                        ex_ep_g = mx.where(prom_valid, prom_ep[g], -1e30)
                        if self.cfg.dedup_thresh > 0.0:
                            ep_live = self.ep_pos[g] >= self.SINK
                            if self.l2_bits == 4:
                                ep_k_dec = _dequant_int4_g32(self.ep_k[g], self.ep_ks[g])
                                ex_k_dec = _dequant_int4_g32(ex_k_s, ex_ks)
                            elif self.l2_bits == 8:
                                ep_k_dec = _dequant_int8_tok(self.ep_k[g], self.ep_ks[g])
                                ex_k_dec = _dequant_int8_tok(ex_k_s, ex_ks)
                            else:
                                ep_k_dec = self.ep_k[g].astype(mx.float32)
                                ex_k_dec = ex_k_s.astype(mx.float32)
                            ep_kn = _l2_norm(_inverse_rope(ep_k_dec, self.ep_pos[g], self._inv_freq))
                            ex_kn = _l2_norm(_inverse_rope(ex_k_dec, prom_pos, self._inv_freq))
                            sim_ep = mx.matmul(ex_kn, ep_kn.T)
                            far_live = ep_live[None, :] & (mx.abs(prom_pos[:, None] - self.ep_pos[g][None, :]) >= 16)
                            sim_ep = mx.where(far_live, sim_ep, -1.0)
                            is_dup = mx.max(sim_ep, axis=-1) > self.cfg.dedup_thresh
                            ex_ep_g = mx.where(is_dup, -1e30, ex_ep_g)
                        if self.cfg.ep_decay < 1.0:
                            if self.cfg.ep_score_mode == "gate":
                                decay_log = float((C / 128.0) * math.log(max(self.cfg.ep_decay, 1e-12)))
                                decayed = mx.maximum(self.ep_score[g] + decay_log, -1e29)
                            else:
                                decay_f = float(self.cfg.ep_decay ** (C / 128.0))
                                decayed = mx.where(
                                    self.ep_score[g] >= 0.0,
                                    self.ep_score[g] * decay_f,
                                    mx.maximum(self.ep_score[g] / max(decay_f, 1e-12), -1e29),
                                )
                            self.ep_score[g] = mx.where(self.ep_pos[g] >= self.SINK, decayed, -1e30)
                        cand_k = mx.concatenate([self.ep_k[g], ex_k_s], axis=0)
                        cand_v = mx.concatenate([self.ep_v[g], ex_v_s], axis=0)
                        cand_pos = mx.concatenate([self.ep_pos[g], prom_pos], axis=0)
                        cand_sc = mx.concatenate([self.ep_score[g], ex_ep_g], axis=0)
                        part = mx.argpartition(-cand_sc, n_ep)
                        order = part[:n_ep]
                        self.ep_k[g] = cand_k[order]
                        self.ep_v[g] = cand_v[order]
                        self.ep_pos[g] = cand_pos[order]
                        self.ep_score[g] = cand_sc[order]
                        if self.l2_quant:
                            cand_ks = mx.concatenate([self.ep_ks[g], ex_ks], axis=0)
                            cand_vs = mx.concatenate([self.ep_vs[g], ex_vs], axis=0)
                            self.ep_ks[g] = cand_ks[order]
                            self.ep_vs[g] = cand_vs[order]
                            if arch is not None:
                                ev_idx = part[n_ep:]
                                ev_ep_k = cand_k[ev_idx]
                                ev_ep_v = cand_v[ev_idx]
                                ev_ep_ks = cand_ks[ev_idx]
                                ev_ep_vs = cand_vs[ev_idx]
                                ev_ep_pos = cand_pos[ev_idx]

                    ev_hh_k = ev_hh_v = ev_hh_ks = ev_hh_vs = ev_hh_pos = None
                    if n_hh > 0:
                        ex_hh_g = mx.where(prom_valid, prom_hh[g], -1e30)
                        ex_hh_pos = mx.where(prom_valid, prom_pos, mx.array(-1, dtype=mx.int32))
                        if n_ep > 0:
                            in_ep = mx.any(prom_pos[:, None] == self.ep_pos[g][None, :], axis=-1)
                            ex_hh_g = mx.where(in_ep, -1e30, ex_hh_g)
                            ex_hh_pos = mx.where(in_ep, mx.array(-1, dtype=mx.int32), ex_hh_pos)
                            hh_dup = mx.any((self.hh_pos[g][:, None] == self.ep_pos[g][None, :]) & (self.hh_pos[g][:, None] >= 0), axis=-1)
                            self.hh_score[g] = mx.where(hh_dup, -1e30, self.hh_score[g])
                            self.hh_pos[g] = mx.where(hh_dup, mx.array(-1, dtype=mx.int32), self.hh_pos[g])
                        cand_k = mx.concatenate([self.hh_k[g], ex_k_s], axis=0)
                        cand_v = mx.concatenate([self.hh_v[g], ex_v_s], axis=0)
                        cand_pos = mx.concatenate([self.hh_pos[g], ex_hh_pos], axis=0)
                        cand_sc = mx.concatenate([self.hh_score[g], ex_hh_g], axis=0)
                        part_h = mx.argpartition(-cand_sc, n_hh)
                        order = part_h[:n_hh]
                        self.hh_k[g] = cand_k[order]
                        self.hh_v[g] = cand_v[order]
                        self.hh_pos[g] = cand_pos[order]
                        self.hh_score[g] = cand_sc[order]
                        if self.l2_quant:
                            cand_ks = mx.concatenate([self.hh_ks[g], ex_ks], axis=0)
                            cand_vs = mx.concatenate([self.hh_vs[g], ex_vs], axis=0)
                            self.hh_ks[g] = cand_ks[order]
                            self.hh_vs[g] = cand_vs[order]
                            if arch is not None:
                                ev_h = part_h[n_hh:]
                                ev_hh_k = cand_k[ev_h]
                                ev_hh_v = cand_v[ev_h]
                                ev_hh_ks = cand_ks[ev_h]
                                ev_hh_vs = cand_vs[ev_h]
                                ev_hh_pos = cand_pos[ev_h]

                    # Spillover strictly evicted tokens into L4 cold archive (100% disjoint from L0/L1/L2!)
                    if arch is not None:
                        live_l2: set[int] = set()
                        if n_ep > 0:
                            live_l2.update(int(x) for x in np.array(self.ep_pos[g]).tolist() if x >= self.SINK)
                        if n_hh > 0:
                            live_l2.update(int(x) for x in np.array(self.hh_pos[g]).tolist() if x >= self.SINK)
                        if (not l4_invalidated) and self._l4_cache is not None and self._l4_cache_pos_sets[g]:
                            if self._l4_cache_pos_sets[g] & live_l2:
                                l4_invalidated = True
                        sp_k, sp_v, sp_ks, sp_vs, sp_p = [], [], [], [], []
                        seen_sp: set[int] = set()
                        for ek, ev, eks, evs, ep in (
                            (ev_ep_k, ev_ep_v, ev_ep_ks, ev_ep_vs, ev_ep_pos),
                            (ev_hh_k, ev_hh_v, ev_hh_ks, ev_hh_vs, ev_hh_pos),
                        ):
                            if ep is None:
                                continue
                            ep_np = np.array(ep, dtype=np.int32)
                            keep_idx = [
                                i for i, pos_v in enumerate(ep_np.tolist())
                                if pos_v >= self.SINK and pos_v not in live_l2 and pos_v not in seen_sp and not seen_sp.add(pos_v)
                            ]
                            if keep_idx:
                                idx_arr = np.array(keep_idx, dtype=np.int32)
                                sp_k.append(np.array(ek, dtype=np.int8)[idx_arr])
                                sp_v.append(np.array(ev, dtype=np.int8)[idx_arr])
                                sp_ks.append(np.array(eks, dtype=np.float16).reshape(-1)[idx_arr])
                                sp_vs.append(np.array(evs, dtype=np.float16).reshape(-1)[idx_arr])
                                sp_p.append(ep_np[idx_arr])
                        if sp_k:
                            arch.append_evicted(
                                np.concatenate(sp_k, axis=0) if len(sp_k) > 1 else sp_k[0],
                                np.concatenate(sp_v, axis=0) if len(sp_v) > 1 else sp_v[0],
                                np.concatenate(sp_ks, axis=0) if len(sp_ks) > 1 else sp_ks[0],
                                np.concatenate(sp_vs, axis=0) if len(sp_vs) > 1 else sp_vs[0],
                                np.concatenate(sp_p, axis=0) if len(sp_p) > 1 else sp_p[0],
                            )
                if l4_invalidated:
                    self._clear_l4_cache("hot_window")

            self.ring_k = comb_k[:, n_exit:, :]
            self.ring_v = comb_v[:, n_exit:, :]
            self.ring_pos = comb_pos[n_exit:]
            self.ring_ep = comb_ep[:, n_exit:]
            self.ring_hh = comb_hh[:, n_exit:]
        else:
            self.ring_k = comb_k
            self.ring_v = comb_v
            self.ring_pos = comb_pos
            self.ring_ep = comb_ep
            self.ring_hh = comb_hh

        if self.cfg.nov_mode == "kept" and self.any_ep and not self.use_gate_v2:
            bsz = self.cfg.bank_size
            head_sz = bsz // 4
            tail_sz = bsz - head_sz
            kn = _l2_norm(k_raw.astype(mx.float32)).astype(mx.bfloat16)
            prev = self._bank_raw_k
            if prev.shape[1] == 0:
                self._bank_raw_k = kn[:, -min(C, bsz):, :]
            elif prev.shape[1] + C <= bsz:
                self._bank_raw_k = mx.concatenate([prev, kn], axis=1)
            else:
                head = prev[:, :head_sz, :]
                tail = mx.concatenate([prev[:, head_sz:, :], kn], axis=1)[:, -tail_sz:, :]
                self._bank_raw_k = mx.concatenate([head, tail], axis=1)

        # Cache the cumulative causal L4 working set from the query chunk (l4_chunk_masks[g][-1]
        # is the strictly causal union over tokens 0..S-1) for subsequent C==1 FlashDecode steps;
        # invalidate any stale _l4_cache when a multi-token non-query chunk (C > 1, query_l4=False) runs.
        if (not can_flash) and query_l4 and self.has_l4:
            if any(p4 is not None for p4 in l4_chunk_pages):
                k_l, v_l, ks_l, vs_l, pos_l = [], [], [], [], []
                pos_sets: list[set[int]] = [set() for _ in range(G)]
                offs = [0]
                for g in range(G):
                    p4 = l4_chunk_pages[g]
                    if p4 is None or int(p4[0].shape[0]) == 0:
                        offs.append(offs[-1])
                        continue
                    pk4, pv4, pks4, pvs4, ppos4 = p4
                    if l4_chunk_masks[g] is not None:
                        last_keep = np.flatnonzero(l4_chunk_masks[g][-1])
                        if last_keep.size == 0:
                            offs.append(offs[-1])
                            continue
                        pk4 = pk4[last_keep]
                        pv4 = pv4[last_keep]
                        pks4 = pks4[last_keep]
                        pvs4 = pvs4[last_keep]
                        ppos4 = ppos4[last_keep]
                    k_l.append(pk4); v_l.append(pv4); ks_l.append(pks4); vs_l.append(pvs4); pos_l.append(ppos4)
                    pos_sets[g] = set(ppos4.tolist())
                    offs.append(offs[-1] + int(pk4.shape[0]))
                self._l4_cache_pos_sets = pos_sets
                if offs[-1] > 0:
                    self._l4_cache = (
                        mx.array(np.concatenate(k_l, axis=0)),
                        mx.array(np.concatenate(v_l, axis=0)),
                        mx.array(np.concatenate(ks_l, axis=0)),
                        mx.array(np.concatenate(vs_l, axis=0)),
                        mx.array(np.concatenate(pos_l, axis=0)),
                        mx.array(offs, dtype=mx.int32),
                    )
                    self._l4_cache_age = 0
                    self._l4_res_k = None
                    self._l4_res_v = None
                    self._l4_res_log_neff = None
                else:
                    self._clear_l4_cache("new_chunk")
            else:
                self._clear_l4_cache("new_chunk")
        elif C > 1 and not query_l4 and self._l4_cache is not None:
            self._clear_l4_cache("new_chunk")

        if delta_out is not None:
            if self.cfg.delta_rel_cap > 0.0:
                sub_norm = mx.sqrt(mx.sum(sub_out * sub_out, axis=-1, keepdims=True) + 1e-8)
                del_norm = mx.sqrt(mx.sum(delta_out * delta_out, axis=-1, keepdims=True) + 1e-8)
                delta_out = delta_out * mx.minimum(1.0, (self.cfg.delta_rel_cap * sub_norm) / del_norm)
            self.t = t0 + C
            return sub_out + delta_out

        self.t = t0 + C
        return sub_out

    def eval_tensors(self) -> list[mx.array]:
        out = [self.S, self.S_adm, self.sink_k, self.sink_v, self.ring_k, self.ring_v,
               self.ring_pos, self.ring_ep, self.ring_hh,
               self.med_k, self.med_v, self.med_pos, self.med_ep, self.med_hh, self._bank_raw_k]
        if self.l2_quant and self.med_ks is not None:
            out.extend([self.med_ks, self.med_vs])
        out.extend(self.ep_k); out.extend(self.ep_v); out.extend(self.ep_pos); out.extend(self.ep_score)
        out.extend(self.hh_k); out.extend(self.hh_v); out.extend(self.hh_pos); out.extend(self.hh_score)
        if self.l2_quant:
            out.extend([x for x in self.ep_ks if x is not None])
            out.extend([x for x in self.ep_vs if x is not None])
            out.extend([x for x in self.hh_ks if x is not None])
            out.extend([x for x in self.hh_vs if x is not None])
        if self.P_inv is not None:
            out.append(self.P_inv)
        if self.prev_k_norm is not None:
            out.extend([self.prev_k_norm, self.prev_nov, self.prev_inn])
        if self.prev_exit_k is not None:
            out.append(self.prev_exit_k)
        return out


class PalimpsestMLXModel:
    """Architecture-agnostic O(1)-memory MLX PALIMPSEST-X2 wrapper (Qwen2, Llama-3, Mistral, etc.)."""

    def __init__(
        self,
        mlx_model: Any,
        layer_params: list[X0LayerParams],
        cfg: X0Config,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ):
        self.model = mlx_model
        self.layer_params = layer_params
        self.cfg = cfg
        self.compute_dtype = compute_dtype
        self.n_layers = len(mlx_model.model.layers)
        attn0 = mlx_model.model.layers[0].self_attn
        self.n_q = attn0.n_heads
        self.n_kv = attn0.n_kv_heads
        self.d_h = int(
            getattr(attn0, "head_dim", None)
            or getattr(mlx_model.args, "head_dim", None)
            or (mlx_model.args.hidden_size // self.n_q)
        )
        self.inv_freq = extract_rope_inv_freq(attn0.rope, self.d_h, cfg.rope_base)
        self.tie_word_embeddings = bool(getattr(mlx_model.args, "tie_word_embeddings", False))
        # Build per-(layer, kv_group) L4 mask if enabled
        k_ep_grid = [
            ([int(x)] * self.n_kv if isinstance(x, (int, np.integer)) else [int(v) for v in x])
            for x in cfg.k_ep_per_layer
        ]
        self.l4_mask = (
            select_l4_groups(k_ep_grid, cfg.l4_cfg)
            if (cfg.l4_cfg is not None and cfg.l4_cfg.enabled)
            else [[False] * self.n_kv for _ in range(self.n_layers)]
        )

    def init_states(self) -> list[X0LayerState]:
        return [
            X0LayerState(
                params=self.layer_params[li],
                n_q=self.n_q,
                n_kv=self.n_kv,
                d_h=self.d_h,
                W=self.cfg.w_per_layer[li],
                K_ep=self.cfg.k_ep_per_layer[li],
                K_hh=self.cfg.k_hh_per_layer[li],
                cfg=self.cfg,
                inv_freq=self.inv_freq,
                l4_mask=self.l4_mask[li],
                layer_idx=li,
            )
            for li in range(self.n_layers)
        ]

    def total_state_bytes(self, states: list[X0LayerState]) -> int:
        return sum(s.state_bytes() for s in states)

    def total_working_set_bytes(self, states: list[X0LayerState]) -> int:
        return sum(s.working_set_bytes() for s in states)

    def total_l4_host_bytes(self, states: list[X0LayerState]) -> int:
        return sum(s.l4_host_bytes() for s in states)

    def total_l4_disk_bytes(self, states: list[X0LayerState]) -> int:
        return sum(s.l4_disk_bytes() for s in states)

    def close_l4(self, states: list[X0LayerState]) -> None:
        for s in states:
            s.close_l4()

    def _lm_head(self, h_norm: mx.array) -> mx.array:
        h_c = h_norm.astype(self.compute_dtype)
        if self.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(h_c)
        return self.model.lm_head(h_c)

    def forward_chunk(
        self,
        token_ids: mx.array,
        states: list[X0LayerState],
        return_logits: bool = True,
        logits_from: int = 0,
    ) -> Optional[mx.array]:
        eff_l2_bits = 8 if (self.cfg.l2_int8 and self.cfg.l2_bits == 16) else int(self.cfg.l2_bits)
        if eff_l2_bits != 8:
            raise ValueError(
                f"prefill_layerwise_l4 requires 8-bit L2/L4 quantization (l2_bits=8 or l2_int8=True), got l2_bits={eff_l2_bits}"
            )
        if self.cfg.l4_cfg is None or not self.cfg.l4_cfg.enabled:
            raise ValueError("prefill_layerwise_l4 requires cfg.l4_cfg.enabled=True")
        m = self.model.model
        B, C = token_ids.shape
        assert B == 1
        offset = states[0].t
        fast_bf16 = bool(self.cfg.fast_bf16_backbone)

        if fast_bf16:
            cd = self.compute_dtype
            h = m.embed_tokens(token_ids).astype(cd)
            for li, layer in enumerate(m.layers):
                attn = layer.self_attn
                x = mx.fast.rms_norm(h, layer.input_layernorm.weight, layer.input_layernorm.eps)
                q_raw = attn.q_proj(x).reshape(1, C, self.n_q, self.d_h)
                k_raw = attn.k_proj(x).reshape(1, C, self.n_kv, self.d_h)
                if getattr(attn, "q_norm", None) is not None:
                    q_raw = attn.q_norm(q_raw)
                if getattr(attn, "k_norm", None) is not None:
                    k_raw = attn.k_norm(k_raw)
                q_raw = q_raw.transpose(0, 2, 1, 3)
                k_raw = k_raw.transpose(0, 2, 1, 3)
                v = attn.v_proj(x).reshape(1, C, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
                q_rot = attn.rope(q_raw, offset=offset)
                k_rot = attn.rope(k_raw, offset=offset)
                attn_scale = float(getattr(attn, "scale", self.d_h ** -0.5))
                o = states[li].forward_chunk(q_raw[0], k_raw[0], q_rot[0], k_rot[0], v[0], query_l4=return_logits, scale=attn_scale)
                o_flat = o.transpose(1, 0, 2).reshape(1, C, -1).astype(cd)
                h = h + attn.o_proj(o_flat)
                xn = mx.fast.rms_norm(h, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps)
                h = h + layer.mlp(xn)
                if C > 1:
                    mx.eval(h, *states[li].eval_tensors())
            if not return_logits:
                return None
            h_tail = h[:, logits_from:, :]
            h_norm = mx.fast.rms_norm(h_tail, m.norm.weight, m.norm.eps)
            return self._lm_head(h_norm).astype(mx.float32)

        h = m.embed_tokens(token_ids).astype(mx.float32)
        for li, layer in enumerate(m.layers):
            attn = layer.self_attn
            x = mx.fast.rms_norm(h, layer.input_layernorm.weight.astype(mx.float32), layer.input_layernorm.eps).astype(self.compute_dtype)
            q_raw = attn.q_proj(x).reshape(1, C, self.n_q, self.d_h)
            k_raw = attn.k_proj(x).reshape(1, C, self.n_kv, self.d_h)
            if getattr(attn, "q_norm", None) is not None:
                q_raw = attn.q_norm(q_raw)
            if getattr(attn, "k_norm", None) is not None:
                k_raw = attn.k_norm(k_raw)
            q_raw = q_raw.astype(mx.float32).transpose(0, 2, 1, 3)
            k_raw = k_raw.astype(mx.float32).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).astype(mx.float32).reshape(1, C, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
            q_rot = attn.rope(q_raw, offset=offset)
            k_rot = attn.rope(k_raw, offset=offset)
            attn_scale = float(getattr(attn, "scale", self.d_h ** -0.5))
            o = states[li].forward_chunk(q_raw[0], k_raw[0], q_rot[0], k_rot[0], v[0], query_l4=return_logits, scale=attn_scale)
            o_flat = o.transpose(1, 0, 2).reshape(1, C, -1).astype(self.compute_dtype)
            h = h + attn.o_proj(o_flat).astype(mx.float32)
            xn = mx.fast.rms_norm(h, layer.post_attention_layernorm.weight.astype(mx.float32), layer.post_attention_layernorm.eps).astype(self.compute_dtype)
            h = h + layer.mlp(xn).astype(mx.float32)
            if C > 1:
                mx.eval(h, *states[li].eval_tensors())

        if not return_logits:
            return None
        h_tail = h[:, logits_from:, :]
        h_norm = mx.fast.rms_norm(h_tail, m.norm.weight.astype(mx.float32), m.norm.eps)
        return self._lm_head(h_norm).astype(mx.float32)

    def prefill_layerwise_l4(
        self,
        token_ids: mx.array,   # (1, T) int32
        chunk_q: int = 2048,
    ) -> list[X0LayerState]:
        """Zero-drift Layer-by-Layer Flash-Exact prefill keeping only 1/L transient KV on GPU.

        Computes exact causal Metal SDPA one layer at a time, compacts each layer immediately into
        flat O(1) GPU state (L0 sinks + L1_hot + L1_med + compiled L2_ep on non-L4 groups) and
        streams evicted int8 K/V into Host RAM L4 archives on tomography-selected retrieval groups,
        then frees the layer's transient KV buffer before advancing to the next layer.
        """
        eff_l2_bits = 8 if (self.cfg.l2_int8 and self.cfg.l2_bits == 16) else int(self.cfg.l2_bits)
        if eff_l2_bits != 8:
            raise ValueError(
                f"prefill_layerwise_l4 requires 8-bit L2/L4 quantization (l2_bits=8 or l2_int8=True), got l2_bits={eff_l2_bits}"
            )
        if self.cfg.l4_cfg is None or not self.cfg.l4_cfg.enabled:
            raise ValueError("prefill_layerwise_l4 requires cfg.l4_cfg.enabled=True")
        m = self.model.model
        B, T = token_ids.shape
        assert B == 1
        cd = self.compute_dtype
        inv_sq = float(self.d_h ** -0.5)
        states = self.init_states()

        h = m.embed_tokens(token_ids).astype(cd)
        mx.eval(h)

        for li, layer in enumerate(m.layers):
            st = states[li]
            attn = layer.self_attn
            # 1. Build transient layer K_l, V_l in 4096-tok slices (only 1/L of full KV on GPU!)
            k_chunks, v_chunks = [], []
            for c0 in range(0, T, 4096):
                c1 = min(c0 + 4096, T)
                x = mx.fast.rms_norm(h[:, c0:c1, :], layer.input_layernorm.weight, layer.input_layernorm.eps)
                kc_raw = attn.k_proj(x).reshape(1, c1 - c0, self.n_kv, self.d_h)
                if getattr(attn, "k_norm", None) is not None:
                    kc_raw = attn.k_norm(kc_raw)
                kc = attn.rope(kc_raw.transpose(0, 2, 1, 3), offset=c0)
                vc = attn.v_proj(x).reshape(1, c1 - c0, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
                mx.eval(kc, vc)
                k_chunks.append(kc)
                v_chunks.append(vc)
            K_l = mx.concatenate(k_chunks, axis=2)  # (1, G, T, D)
            V_l = mx.concatenate(v_chunks, axis=2)
            del k_chunks, v_chunks
            mx.eval(K_l, V_l)

            # 2. Extract L0 sinks, L1_hot, L1_med with explicit copies so slices never pin K_l/V_l!
            n_sk = min(st.SINK, T)
            n_rg = min(st.W, T)
            rg_start = T - n_rg
            med_end = max(0, rg_start)
            med_start = max(0, med_end - st.W_med) if st.W_med > 0 else med_end
            n_med = med_end - med_start

            st.sink_k = mx.array(np.array(K_l[0, :, :n_sk, :].astype(mx.float32)), dtype=st.sdtype)
            st.sink_v = mx.array(np.array(V_l[0, :, :n_sk, :].astype(mx.float32)), dtype=st.sdtype)
            if n_sk < st.SINK:
                pad_z = mx.zeros((self.n_kv, st.SINK - n_sk, self.d_h), dtype=st.sdtype)
                st.sink_k = mx.concatenate([st.sink_k, pad_z], axis=1)
                st.sink_v = mx.concatenate([st.sink_v, pad_z], axis=1)
            st.n_sink = n_sk

            st.ring_k = mx.array(np.array(K_l[0, :, rg_start:T, :].astype(mx.float32)), dtype=st.sdtype)
            st.ring_v = mx.array(np.array(V_l[0, :, rg_start:T, :].astype(mx.float32)), dtype=st.sdtype)
            st.ring_pos = mx.arange(rg_start, T, dtype=mx.int32)
            st.ring_ep = mx.zeros((self.n_kv, n_rg), dtype=mx.float32)
            st.ring_hh = mx.zeros((self.n_kv, n_rg), dtype=mx.float32)

            if n_med > 0:
                mk_l, mv_l, mks_l, mvs_l = [], [], [], []
                for g in range(self.n_kv):
                    mk, mks = _quant_int8_tok(K_l[0, g, med_start:med_end, :].astype(mx.float32))
                    mv, mvs = _quant_int8_tok(V_l[0, g, med_start:med_end, :].astype(mx.float32))
                    mk_l.append(mk); mv_l.append(mv); mks_l.append(mks); mvs_l.append(mvs)
                st.med_k = mx.stack(mk_l, axis=0)
                st.med_v = mx.stack(mv_l, axis=0)
                st.med_ks = mx.stack(mks_l, axis=0)
                st.med_vs = mx.stack(mvs_l, axis=0)
                st.med_pos = mx.arange(med_start, med_end, dtype=mx.int32)
                st.med_ep = mx.zeros((self.n_kv, n_med), dtype=mx.float32)
                st.med_hh = mx.zeros((self.n_kv, n_med), dtype=mx.float32)

            # 3. Archive [SINK .. med_start) into L4 host archives (on L4 groups) & L2_ep (on non-L4 groups)!
            mid_lo = st.SINK
            mid_hi = med_start
            if mid_hi > mid_lo:
                has_non_l4_ep = any(
                    (st.l4_archives[g] is None and st.K_ep_g[g] > 0) for g in range(self.n_kv)
                )
                for b0 in range(mid_lo, mid_hi, 8192):
                    b1 = min(b0 + 8192, mid_hi)
                    kf = K_l[0, :, b0:b1, :].astype(mx.float32)
                    vf = V_l[0, :, b0:b1, :].astype(mx.float32)
                    ks_c = mx.clip(mx.max(mx.abs(kf), axis=-1, keepdims=True) / 127.0, 6e-8, 65504.0).astype(mx.float16)
                    ki_c = mx.clip(mx.round(kf / ks_c.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
                    vs_c = mx.clip(mx.max(mx.abs(vf), axis=-1, keepdims=True) / 127.0, 6e-8, 65504.0).astype(mx.float16)
                    vi_c = mx.clip(mx.round(vf / vs_c.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
                    mx.eval(ki_c, ks_c, vi_c, vs_c)
                    pos_blk = np.arange(b0, b1, dtype=np.int32)
                    ki_np = np.array(ki_c); ks_np = np.array(ks_c)[:, :, 0]
                    vi_np = np.array(vi_c); vs_np = np.array(vs_c)[:, :, 0]
                    for g in range(self.n_kv):
                        arch = st.l4_archives[g]
                        if arch is not None:
                            arch.append_evicted(ki_np[g], vi_np[g], ks_np[g], vs_np[g], pos_blk)

                    # Populate L2_ep for non-L4 groups using the learned zero-state admission gate (keeps 100% groups strong!)
                    if has_non_l4_ep and st.use_gate_v2:
                        p_sub = mx.arange(b0, b1, dtype=mx.int32)
                        k_raw_sub = _inverse_rope(kf, p_sub, st._inv_freq)
                        feats_v2 = build_l1_exit_features(k_raw_sub, vf, b1 - b0)
                        sc_v2 = st.params.adm_gate.score(feats_v2)  # (G, b1-b0)
                        for g in range(self.n_kv):
                            n_ep = st.K_ep_g[g]
                            if st.l4_archives[g] is not None or n_ep <= 0:
                                continue
                            sc_g = _span_max_pool_1d(sc_v2[g], st.cfg.span_pool_k, right_decay=st.cfg.span_pool_alpha) if st.cfg.span_pool_k > 1 else sc_v2[g]
                            cand_k = mx.concatenate([st.ep_k[g], ki_c[g]], axis=0)
                            cand_v = mx.concatenate([st.ep_v[g], vi_c[g]], axis=0)
                            cand_ks = mx.concatenate([st.ep_ks[g], ks_c[g]], axis=0)
                            cand_vs = mx.concatenate([st.ep_vs[g], vs_c[g]], axis=0)
                            cand_pos = mx.concatenate([st.ep_pos[g], p_sub], axis=0)
                            cand_sc = mx.concatenate([st.ep_score[g], sc_g], axis=0)
                            order = mx.argpartition(-cand_sc, n_ep)[:n_ep]
                            st.ep_k[g] = cand_k[order]; st.ep_v[g] = cand_v[order]
                            st.ep_ks[g] = cand_ks[order]; st.ep_vs[g] = cand_vs[order]
                            st.ep_pos[g] = cand_pos[order]; st.ep_score[g] = cand_sc[order]

            st.t = T
            st._l2_dirty = True
            mx.eval(*st.eval_tensors())

            # 4. Exact causal Metal SDPA + MLP in chunk_q slices, then immediately free K_l/V_l!
            if li < self.n_layers - 1:
                h_next = []
                for c0 in range(0, T, chunk_q):
                    c1 = min(c0 + chunk_q, T)
                    hc = h[:, c0:c1, :]
                    x = mx.fast.rms_norm(hc, layer.input_layernorm.weight, layer.input_layernorm.eps)
                    qc_raw = attn.q_proj(x).reshape(1, c1 - c0, self.n_q, self.d_h)
                    if getattr(attn, "q_norm", None) is not None:
                        qc_raw = attn.q_norm(qc_raw)
                    qc = attn.rope(qc_raw.transpose(0, 2, 1, 3), offset=c0)
                    layer_scale = float(getattr(attn, "scale", inv_sq))
                    o = mx.fast.scaled_dot_product_attention(qc, K_l[:, :, :c1, :], V_l[:, :, :c1, :], scale=layer_scale, mask="causal")
                    hc = hc + attn.o_proj(o.transpose(0, 2, 1, 3).reshape(1, c1 - c0, -1))
                    xn = mx.fast.rms_norm(hc, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps)
                    hc = hc + layer.mlp(xn)
                    mx.eval(hc)
                    h_next.append(hc)
                h = mx.concatenate(h_next, axis=1)
                del K_l, V_l, h_next
                mx.eval(h)
                mx.clear_cache()
            else:
                del K_l, V_l, h
                mx.clear_cache()

        return states

    def prefill_and_eval_tail(
        self,
        token_ids: mx.array,
        eval_start: int,
        chunk_size: int = 256,
        states: Optional[list[X0LayerState]] = None,
    ) -> tuple[mx.array, list[X0LayerState]]:
        T = token_ids.shape[1]
        eff_l2_bits = 8 if (self.cfg.l2_int8 and self.cfg.l2_bits == 16) else int(self.cfg.l2_bits)
        if (
            states is None
            and self.cfg.l4_cfg is not None
            and self.cfg.l4_cfg.enabled
            and self.cfg.l4_cfg.layer_prefill
            and T > 1024
            and eval_start >= 512
            and eff_l2_bits == 8
        ):
            tail_n = min(64, max(1, T - eval_start + 48))
            split = max(512, min(eval_start, T - tail_n))
            states = self.prefill_layerwise_l4(token_ids[:, :split])
            token_ids = token_ids[:, split:]
            eval_start = eval_start - split
            T = token_ids.shape[1]
        if states is None:
            states = self.init_states()
        logit_chunks = []
        for c0 in range(0, T, chunk_size):
            c1 = min(c0 + chunk_size, T)
            need = c1 > eval_start
            l_from = max(0, eval_start - c0)
            out = self.forward_chunk(token_ids[:, c0:c1], states, return_logits=need, logits_from=l_from)
            ev = []
            for s in states:
                ev.extend(s.eval_tensors())
            if out is not None:
                ev.append(out)
                logit_chunks.append(out)
            mx.eval(*ev)
        return mx.concatenate(logit_chunks, axis=1), states

    def eval_decode_tail(
        self,
        token_ids: mx.array,  # (1, T) int32
        eval_start: int,
        prefill_chunk: int = 512,
        states: Optional[list[X0LayerState]] = None,
    ) -> tuple[mx.array, list[X0LayerState]]:
        """Strict autoregressive eval: prefill [0:eval_start] in O(1) chunks, then score
        [eval_start:T] token-by-token (chunk=1, exact W local window, zero chunk-tail artifact)."""
        if states is None:
            states = self.init_states()
        if eval_start > 0:
            for c0 in range(0, eval_start, prefill_chunk):
                c1 = min(c0 + prefill_chunk, eval_start)
                self.forward_chunk(token_ids[:, c0:c1], states, return_logits=False)
                ev = []
                for s in states:
                    ev.extend(s.eval_tensors())
                mx.eval(*ev)
        T = token_ids.shape[1]
        lgs = []
        for step, p in enumerate(range(eval_start, T)):
            lg = self.forward_chunk(token_ids[:, p : p + 1], states, return_logits=True, logits_from=0)
            if (step + 1) % 16 == 0:
                ev = [lg]
                for s in states:
                    ev.extend(s.eval_tensors())
                mx.eval(*ev)
            else:
                mx.eval(lg)
            lgs.append(lg[0, 0])
        return mx.stack(lgs, axis=0)[None], states

    def generate(
        self,
        prompt_ids: mx.array,
        max_new_tokens: int = 32,
        chunk_size: int = 256,
        stop_token_ids: Optional[set[int]] = None,
    ) -> tuple[list[int], list[X0LayerState]]:
        T = prompt_ids.shape[1]
        logits, states = self.prefill_and_eval_tail(prompt_ids, eval_start=T - 1, chunk_size=chunk_size)
        nxt = int(mx.argmax(logits[0, -1]).item())
        out = [nxt]
        if stop_token_ids and nxt in stop_token_ids:
            return out, states
        for step in range(max_new_tokens - 1):
            logits = self.forward_chunk(mx.array([[nxt]], dtype=mx.int32), states, return_logits=True, logits_from=0)
            if (step + 1) % 16 == 0:
                ev = [logits]
                for s in states:
                    ev.extend(s.eval_tensors())
                mx.eval(*ev)
            else:
                mx.eval(logits)
            nxt = int(mx.argmax(logits[0, -1]).item())
            out.append(nxt)
            if stop_token_ids and nxt in stop_token_ids:
                break
        return out, states
