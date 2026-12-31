"""Drop-in `mlx_lm`-compatible HorizonKV GQA cache & attention wrapper.

Wraps ANY standard Grouped-Query Attention (GQA / MHA) Transformer layer
(`Llama`, `Qwen2`, `Qwen3`, `Qwen3-MoE`, `Mistral`, `Gemma`, `Phi3`, etc.) using:
  - `palimpsest.mlx_x0.engine.X0LayerState` (strictly O(1) GPU VRAM L0 attention
    sinks inspired by StreamingLLM, Xiao et al., ICLR 2024 + L1_hot + per-KV-group
    int8 L2 episodic store)
  - `palimpsest.mlx_x0.l4_archive.L4Config` (Host RAM or O(1)-Host-RAM + O(T)-NVMe
    Darwin `F_NOCACHE` / Linux `POSIX_FADV_DONTNEED` Direct-I/O cold archive with
    exact B=16 Min-Max Box-Bound pruning, building on Quest, Tang et al., ICML 2024,
    and ArkVale, Chen et al., NeurIPS 2024)
  - `palimpsest.mlx_x0.flash_decode.flash_decode_int8_metal` (single-dispatch fused
    Metal int8 FlashDecoding on single-token decode)

Implements the full `mlx_lm` cache protocol (`.offset`, `.make_mask(...)`, `.state`,
`.nbytes`, `.size()`, `.empty()`, `.is_trimmable()`) so standard `mlx_lm.generate(...)`,
`mlx_lm.stream_generate(...)`, and `mlx_lm.server` work out of the box with ZERO code
changes!
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import io
import json
import math
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from palimpsest.mlx_x0.admission_gate import build_l1_exit_features
from horizonkv._gen_gc import (
    SessionGenerationPin,
    extract_generation_name,
    reclaim_superseded_generations,
)
from palimpsest.mlx_x0.engine import (
    X0Config,
    X0LayerParams,
    X0LayerState,
    _inverse_rope,
    _l2_norm,
    _span_max_pool_1d,
    extract_rope_inv_freq,
    make_default_layer_params,
)
from palimpsest.mlx_x0.l4_archive import (
    GroupL4Archive,
    L4Config,
    _compute_sound_box_bounds,
    _enable_nocache,
    _pread_all,
    _pwrite_all,
)


def _clone_l4_archive(arch: Optional[GroupL4Archive]) -> Optional[GroupL4Archive]:
    """Deep-clone a GroupL4Archive safely so forked caches never share/double-close NVMe fds or reuse GCM nonces."""
    if arch is None:
        return None
    new_dp: Optional[Path] = None
    if arch.disk_path is not None:
        new_dp = arch.disk_path.parent / f"{arch.disk_path.name}_fork_{uuid.uuid4().hex[:8]}"
    cid = arch._layer_cipher.layer_idx if arch._layer_cipher is not None else 0
    fork_sc: Optional[Any] = None
    fork_lc: Optional[Any] = None
    if arch.encrypt_l4:
        if arch._session_cipher is None:
            raise RuntimeError("Encrypted GroupL4Archive has already been closed / crypto-shredded.")
        fork_sc = arch._session_cipher.spawn_fork()
        fork_lc = fork_sc.for_layer(cid)
    try:
        clone = GroupL4Archive(
            d_h=arch.d_h,
            page_size=arch.page_size,
            disk_path=new_dp,
            box_block_size=arch.box_block_size,
            box_top_blocks=arch.box_top_blocks,
            unlink_on_close=True,
            sector_align=bool(getattr(arch, "sector_align", False)),
            encrypt_l4=arch.encrypt_l4,
            enable_moment_residual=bool(getattr(arch, "enable_moment_residual", False)),
            cold_quant=str(getattr(arch, "cold_quant", "int8")),
            _session_cipher=fork_sc,
            _layer_cipher=fork_lc,
            cipher_layer_id=cid,
        )
    finally:
        if fork_sc is not None:
            fork_sc.release()
    try:
        clone._sorted = arch._sorted
        clone._last_pos = arch._last_pos
        if arch._wht_mu_k is not None:
            clone._wht_mu_k = arch._wht_mu_k.copy()
        if arch._wht_mu_v is not None:
            clone._wht_mu_v = arch._wht_mu_v.copy()
        if arch._m_mu_k is not None:
            clone._m_mu_k = arch._m_mu_k.copy()
        if arch._m_mu_v is not None:
            clone._m_mu_v = arch._m_mu_v.copy()
        if arch._mbox_on_disk and arch._moment_n_blocks > 0:
            sub_m = 2048
            for b0 in range(0, arch._moment_n_blocks, sub_m):
                b1 = min(b0 + sub_m, arch._moment_n_blocks)
                cnt = b1 - b0
                m_plain, _ = arch._pread_mbox_range_plain(b0, cnt)
                if clone._layer_cipher is not None:
                    m_out = clone._layer_cipher.encrypt_records("mbox", b0, m_plain, clone._mbox_bytes)
                else:
                    m_out = m_plain
                clone._pwrite_base_mbox(b0, m_out)
            clone._moment_n_blocks = int(arch._moment_n_blocks)
        elif arch._moment_boxes is not None and arch._moment_n_blocks > 0:
            clone._moment_boxes = arch._moment_boxes[: arch._moment_n_blocks].copy()
            clone._moment_pos_lo = arch._moment_pos_lo[: arch._moment_n_blocks].copy()
            clone._moment_pos_hi = arch._moment_pos_hi[: arch._moment_n_blocks].copy()
            clone._moment_n_blocks = int(arch._moment_n_blocks)
        if arch.is_disk:
            clone._n_blocks = arch._n_blocks
            clone._tail_n = arch._tail_n
            if arch._n_blocks > 0:
                sub = 2048
                for b0 in range(0, arch._n_blocks, sub):
                    b1 = min(b0 + sub, arch._n_blocks)
                    cnt = b1 - b0
                    blk_plain, _ = arch._pread_blk_range_plain(b0, cnt)
                    box_plain, _ = arch._pread_box_range_plain(b0, cnt)
                    if clone._layer_cipher is not None:
                        blk_out = clone._layer_cipher.encrypt_records("blk", b0, blk_plain, clone._blk_bytes)
                        box_out = clone._layer_cipher.encrypt_records("box", b0, box_plain, clone._box_bytes)
                    else:
                        blk_out = blk_plain
                        box_out = box_plain
                    blk_out = clone._pad_blk_records(blk_out, cnt)
                    clone._pwrite_base_blocks(b0, blk_out, box_out)
            if arch._tail_n > 0:
                tn = arch._tail_n
                clone._tail_k[:tn] = arch._tail_k[:tn]
                clone._tail_v[:tn] = arch._tail_v[:tn]
                clone._tail_ks[:tn] = arch._tail_ks[:tn]
                clone._tail_vs[:tn] = arch._tail_vs[:tn]
                clone._tail_pos[:tn] = arch._tail_pos[:tn]
            if arch._uo_pos is not None and arch._uo_row is not None:
                clone._uo_cap = int(arch._uo_cap)
                clone._uo_n = int(arch._uo_n)
                clone._uo_sorted_dirty = bool(arch._uo_sorted_dirty)
                clone._uo_pos = np.empty((clone._uo_cap,), dtype=np.int32)
                clone._uo_row = np.empty((clone._uo_cap,), dtype=np.int32)
                if clone._uo_n > 0:
                    clone._uo_pos[: clone._uo_n] = arch._uo_pos[: clone._uo_n]
                    clone._uo_row[: clone._uo_n] = arch._uo_row[: clone._uo_n]
        elif arch.n_tok > 0:
            # Allocate with clone.n_tok == 0 FIRST so _ensure_cap never reads unallocated None buffers!
            clone._ensure_cap(arch.n_tok)
            n = arch.n_tok
            clone._k[:n] = arch._k[:n]
            clone._v[:n] = arch._v[:n]
            clone._ks[:n] = arch._ks[:n]
            clone._vs[:n] = arch._vs[:n]
            clone._pos[:n] = arch._pos[:n]
        clone.n_tok = arch.n_tok
        return clone
    except Exception:
        clone.close()
        raise


class HorizonGQACache:
    """Drop-in `mlx_lm`-compatible O(1)-GPU + O(1)-Host-RAM cache for one standard GQA layer."""

    def __init__(
        self,
        n_q: int,
        n_kv: int,
        head_dim: int,
        *,
        layer_idx: int = 0,
        hot_window: int = 512,
        sink: int = 4,
        k_ep: Union[int, Sequence[int]] = 256,
        k_hh: Union[int, Sequence[int]] = 0,
        l4_mask: Optional[Sequence[bool]] = None,
        disk_dir: Optional[Path] = None,
        refresh_interval: int = 16,
        top_tokens: int = 256,
        k_per_query: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        box_block_size: int = 16,
        box_top_blocks: int = 48,
        sector_align: bool = False,
        inv_freq: Optional[mx.array] = None,
        params: Optional[X0LayerParams] = None,
        state_dtype: mx.Dtype = mx.bfloat16,
        encrypt_l4: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        value_residual: bool = False,
        cold_quant: str = "int8",
        _session_cipher: Optional[Any] = None,
    ):
        self.n_q = int(n_q)
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self.layer_idx = int(layer_idx)
        self.sector_align = bool(sector_align)

        k_ep_g = [int(k_ep)] * self.n_kv if isinstance(k_ep, (int, np.integer)) else [int(x) for x in k_ep]
        k_hh_g = [int(k_hh)] * self.n_kv if isinstance(k_hh, (int, np.integer)) else [int(x) for x in k_hh]
        mask_g = [True] * self.n_kv if l4_mask is None else [bool(x) for x in l4_mask]

        # Ensure every L4-enabled KV group has >= 16 L2 slots so X0LayerState runs L1->L2->L4 eviction
        for g in range(self.n_kv):
            if mask_g[g] and k_ep_g[g] <= 0 and k_hh_g[g] <= 0:
                k_ep_g[g] = 16

        l4_any = any(mask_g)
        l4_cfg = L4Config(
            enabled=l4_any,
            top_tokens=int(top_tokens),
            k_per_query=int(k_per_query),
            expand_lo=int(expand_lo),
            expand_hi=int(expand_hi),
            refresh_interval=max(1, int(refresh_interval)),
            disk_dir=Path(disk_dir) if (disk_dir is not None and l4_any) else None,
            box_block_size=int(box_block_size),
            box_top_blocks=int(box_top_blocks),
            encrypt_l4=bool(encrypt_l4),
            encryption_key=encryption_key,
            sector_align=bool(sector_align),
            value_residual=bool(value_residual),
            cold_quant=str(cold_quant),
        )
        if _session_cipher is not None:
            l4_cfg._shared_session_cipher = _session_cipher  # type: ignore[attr-defined]

        # Single-dispatch Metal int8 FlashDecoding supports DK % 32 == 0 and DK <= 256
        can_metal_flash = (
            (self.head_dim % 32 == 0)
            and (self.head_dim <= 256)
            and (state_dtype == mx.bfloat16)
        )
        cfg = X0Config(
            w_per_layer=[int(hot_window)],
            k_ep_per_layer=[k_ep_g],
            k_hh_per_layer=[k_hh_g],
            sink=int(sink),
            nov_mode="kept",
            state_dtype=state_dtype,
            use_delta=False,
            ep_score_mode="nov_only",
            use_sharp=False,
            l2_bits=8,
            decode_slack=32,
            use_flash_decode=can_metal_flash,
            fast_bf16_backbone=True,
            l4_cfg=l4_cfg,
        )

        if params is None:
            params = make_default_layer_params(1, self.n_q, self.n_kv, self.head_dim)[0]
            params.delta_scale = 0.0

        self.cfg = cfg
        self._gen_pin: Optional[SessionGenerationPin] = None
        self._io_error: Optional[str] = None
        self._session_health: list[Optional[str]] = [None]
        self.layer_state = X0LayerState(
            params=params,
            n_q=self.n_q,
            n_kv=self.n_kv,
            d_h=self.head_dim,
            W=int(hot_window),
            K_ep=k_ep_g,
            K_hh=k_hh_g,
            cfg=cfg,
            inv_freq=inv_freq,
            l4_mask=mask_g,
            layer_idx=self.layer_idx,
        )

    # --- Standard mlx_lm cache protocol ---

    @property
    def offset(self) -> int:
        return int(self.layer_state.t)

    @offset.setter
    def offset(self, value: int) -> None:
        self.layer_state.t = int(value)

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: Optional[int] = None,
    ) -> Optional[str | mx.array]:
        if window_size is not None:
            rinds = mx.arange(self.offset + N, dtype=mx.int32)
            linds = mx.arange(self.offset, self.offset + N, dtype=mx.int32)[:, None]
            return (linds >= rinds[None, :]) & (linds < rinds[None, :] + int(window_size))
        if N == 1:
            return None
        if return_array:
            rinds = mx.arange(self.offset + N, dtype=mx.int32)
            linds = mx.arange(self.offset, self.offset + N, dtype=mx.int32)[:, None]
            return linds >= rinds[None, :]
        return "causal"

    @property
    def state(self) -> list[mx.array]:
        return self.layer_state.eval_tensors()

    @state.setter
    def state(self, v: Any) -> None:
        # Provided for mlx_lm protocol compatibility
        pass

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    def is_trimmable(self) -> bool:
        return False

    @property
    def nbytes(self) -> int:
        return self.gpu_kv_bytes()

    # --- Telemetry & lifecycle ---

    def hot_kv_bytes(self) -> int:
        """GPU VRAM bytes for L0/L1/L2 state excluding cached L4 working set."""
        tot = int(self.layer_state.state_bytes())
        ws = self.working_set_bytes()
        return max(0, tot - ws)

    def working_set_bytes(self) -> int:
        """GPU VRAM bytes currently held by cached L4 decode working set."""
        if hasattr(self.layer_state, "working_set_bytes"):
            return int(self.layer_state.working_set_bytes())
        l4c = getattr(self.layer_state, "_l4_cache", None)
        if l4c is None:
            return 0
        return sum(int(x.nbytes) for x in l4c if hasattr(x, "nbytes"))

    def gpu_kv_bytes(self) -> int:
        """Exact honest active GPU VRAM bytes for this layer (L0/L1/L2 + live L4 working set)."""
        return int(self.layer_state.state_bytes())

    def host_bytes(self) -> int:
        """Exact honest permanent Host RAM bytes for L4 cold archive."""
        return int(self.layer_state.l4_host_bytes())

    def disk_bytes(self) -> int:
        """Exact honest NVMe bytes stored on disk for L4 cold archive."""
        return int(self.layer_state.l4_disk_bytes())

    def archived_kv_groups(self) -> int:
        """Number of KV groups in this layer backed by an L4 cold archive."""
        return int(self.layer_state.archived_kv_groups())

    def unarchived_kv_groups(self) -> int:
        """Number of KV groups in this layer without an L4 cold archive."""
        return int(self.layer_state.unarchived_kv_groups())

    def dropped_kv_tokens_per_group(self) -> list[int]:
        """Non-sink KV entries permanently dropped due to missing L4 archives, per KV group."""
        return self.layer_state.dropped_kv_tokens_per_group()

    def dropped_kv_tokens(self) -> int:
        """Total non-sink KV entries permanently dropped across unarchived KV groups."""
        return int(self.layer_state.dropped_kv_tokens())

    def l4_io_stats(self) -> dict[str, Any]:
        """Cumulative NVMe L4 read telemetry across all KV groups in this layer."""
        blks = 0
        rbytes = 0
        rms = 0.0
        for a in getattr(self.layer_state, "l4_archives", ()):
            if a is not None:
                blks += int(getattr(a, "total_blocks_read", 0))
                rbytes += int(getattr(a, "total_bytes_read", 0))
                rms += float(getattr(a, "total_read_ms", 0.0))
        return {
            "l4_blocks_read": blks,
            "l4_read_bytes": rbytes,
            "l4_read_ms": round(rms, 4),
        }

    @property
    def encrypt_l4(self) -> bool:
        return any(
            a is not None and bool(getattr(a, "encrypt_l4", False))
            for a in getattr(self.layer_state, "l4_archives", ())
        )

    def close(self) -> None:
        dirs_to_prune: set[Path] = set()
        for a in getattr(self.layer_state, "l4_archives", ()):
            if (
                a is not None
                and getattr(a, "disk_path", None) is not None
                and getattr(a, "_unlink_on_close", False)
            ):
                parent = Path(a.disk_path).parent
                if parent.name.startswith("hkv_"):
                    dirs_to_prune.add(parent)
        self.layer_state.close_l4()
        gpin = getattr(self, "_gen_pin", None)
        if gpin is not None:
            self._gen_pin = None
            try:
                gpin.release()
            except Exception:
                pass
        for d in dirs_to_prune:
            try:
                d.rmdir()  # only succeeds if directory is completely empty
            except OSError:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __deepcopy__(self, memo: dict[int, Any]) -> "HorizonGQACache":
        """Safe deep copy cloning NVMe L4 archives so LRUPromptCache never double-closes fds."""
        clone = HorizonGQACache.__new__(HorizonGQACache)
        memo[id(self)] = clone
        clone.n_q = self.n_q
        clone.n_kv = self.n_kv
        clone.head_dim = self.head_dim
        clone.layer_idx = self.layer_idx
        clone.sector_align = bool(getattr(self, "sector_align", False))
        clone.cfg = self.cfg
        clone._gen_pin = None
        clone._io_error = self._io_error
        clone._session_health = [self._session_health[0]] if self._session_health else [None]

        st = self.layer_state
        nst = copy.copy(st)
        # Clone mutable lists & L4 archives safely
        nst.l4_archives = [_clone_l4_archive(a) for a in st.l4_archives]
        nst.ep_k = [mx.contiguous(x) for x in st.ep_k]
        nst.ep_v = [mx.contiguous(x) for x in st.ep_v]
        nst.ep_ks = [mx.contiguous(x) if x is not None else None for x in st.ep_ks]
        nst.ep_vs = [mx.contiguous(x) if x is not None else None for x in st.ep_vs]
        nst.ep_pos = [mx.contiguous(x) for x in st.ep_pos]
        nst.ep_score = [mx.contiguous(x) for x in st.ep_score]
        nst.hh_k = [mx.contiguous(x) for x in st.hh_k]
        nst.hh_v = [mx.contiguous(x) for x in st.hh_v]
        nst.hh_ks = [mx.contiguous(x) if x is not None else None for x in st.hh_ks]
        nst.hh_vs = [mx.contiguous(x) if x is not None else None for x in st.hh_vs]
        nst.hh_pos = [mx.contiguous(x) for x in st.hh_pos]
        nst.hh_score = [mx.contiguous(x) for x in st.hh_score]
        nst.K_ep_g = list(st.K_ep_g)
        nst.K_hh_g = list(st.K_hh_g)
        nst._l2_dirty = True
        nst._clear_l4_cache()
        # copy.copy shared the refresh policy object; a DriftPolicy holds per-cache state
        # (reference query, pending drift), so each clone gets its own fresh policy.
        pol = getattr(st, "refresh_policy", None)
        if pol is not None and hasattr(pol, "clone"):
            nst.refresh_policy = pol.clone()
        nst._rng = copy.deepcopy(st._rng)
        clone.layer_state = nst
        return clone


def _normalize_gqa_custom_mask(
    mask: Optional[Any],
    n_heads: int,
    L: int,
    kv_len: int,
) -> tuple[Optional[mx.array], bool]:
    """Validate & normalize caller mask into (1, Hm, Sm, kv_len), returning (None, False) for None/'causal'."""
    if mask is None or (isinstance(mask, str) and mask == "causal"):
        return None, False
    if isinstance(mask, str):
        raise ValueError(
            f"Unsupported attention mask string {mask!r} for HorizonGQAAttention "
            "(expected None, 'causal', or an mx.array mask)."
        )
    if not isinstance(mask, mx.array):
        raise TypeError(
            f"Unsupported attention mask type {type(mask).__name__!r} for HorizonGQAAttention."
        )
    ndim = mask.ndim
    shp = mask.shape
    if ndim == 1:
        if shp[0] != kv_len:
            raise ValueError(f"1D mask length {shp[0]} does not match kv_len {kv_len}.")
        m4 = mask.reshape(1, 1, 1, kv_len)
    elif ndim == 2:
        if shp[0] not in (1, L) or shp[1] != kv_len:
            raise ValueError(f"2D mask shape {shp} incompatible with (L={L}, kv_len={kv_len}).")
        m4 = mask.reshape(1, 1, shp[0], kv_len)
    elif ndim == 3:
        if shp[0] == 1 and shp[1] in (1, L) and shp[2] == kv_len:
            m4 = mask.reshape(1, 1, shp[1], kv_len)
        elif shp[0] == n_heads and shp[1] in (1, L) and shp[2] == kv_len:
            m4 = mask.reshape(1, n_heads, shp[1], kv_len)
        else:
            raise ValueError(f"3D mask shape {shp} incompatible with (H={n_heads}, L={L}, kv_len={kv_len}).")
    elif ndim == 4:
        if shp[0] != 1 or shp[1] not in (1, n_heads) or shp[2] not in (1, L) or shp[3] != kv_len:
            raise ValueError(f"4D mask shape {shp} incompatible with (1, H={n_heads}, L={L}, kv_len={kv_len}).")
        m4 = mask
    else:
        raise ValueError(f"Unsupported mask rank {ndim} (shape {shp}).")

    if m4.dtype == mx.bool_:
        return m4, False
    if mx.issubdtype(m4.dtype, mx.floating):
        return m4, True
    if mx.issubdtype(m4.dtype, mx.integer):
        return (m4 != 0), False
    raise TypeError(f"Unsupported mask dtype {m4.dtype} for HorizonGQAAttention.")


def _is_supported_qk_norm_module(norm: Any, n_heads: int, head_dim: int) -> bool:
    """Validate that an optional Q/K norm module matches a verified per-head or full-projection shape."""
    if norm is None:
        return True
    w = getattr(norm, "weight", None)
    if w is None:
        return True
    if w.ndim == 1:
        return int(w.shape[-1]) in (head_dim, n_heads * head_dim)
    if w.ndim == 2:
        return tuple(int(s) for s in w.shape) == (n_heads, head_dim)
    return False


def _apply_qk_norm(
    x: mx.array,
    norm: Optional[nn.Module],
    B: int,
    L: int,
    n_heads: int,
    head_dim: int,
) -> mx.array:
    """Apply optional Q/K norm and return `(B, L, n_heads, head_dim)`.

    Supports:
      - Full-projection 1D norm (OLMo2 `nn.RMSNorm(n_heads * head_dim)`) applied on
        `(B, L, n_heads * head_dim)` BEFORE splitting heads.
      - Per-head 2D norm (Cohere `LayerNorm2D(n_heads, head_dim)`) applied on
        `(B, L, n_heads, head_dim)` BEFORE transposing to `(B, n_heads, L, head_dim)`.
      - Per-head 1D norm (Qwen3, Qwen3.5, Gemma3 `nn.RMSNorm(head_dim)`) applied on
        `(B, L, n_heads, head_dim)`.
    """
    if norm is None:
        return x if x.ndim == 4 else x.reshape(B, L, n_heads, head_dim)
    w = getattr(norm, "weight", None)
    if w is not None:
        if w.ndim == 1 and int(w.shape[-1]) == n_heads * head_dim and n_heads > 1:
            x_flat = x.reshape(B, L, n_heads * head_dim) if x.ndim == 4 else x
            return norm(x_flat).reshape(B, L, n_heads, head_dim)
        if (w.ndim == 1 and int(w.shape[-1]) == head_dim) or (
            w.ndim == 2 and tuple(int(s) for s in w.shape) == (n_heads, head_dim)
        ):
            x_4d = x if x.ndim == 4 else x.reshape(B, L, n_heads, head_dim)
            return norm(x_4d)
        raise ValueError(
            f"Unsupported Q/K norm weight shape {tuple(w.shape)} for "
            f"(n_heads={n_heads}, head_dim={head_dim})."
        )
    x_4d = x if x.ndim == 4 else x.reshape(B, L, n_heads, head_dim)
    return norm(x_4d)


def infer_gqa_dims(attn: nn.Module) -> tuple[int, int, int]:
    """Infer `(n_heads, n_kv_heads, head_dim)` from any standard mlx_lm GQA Attention module."""
    orig = attn._orig if isinstance(attn, HorizonGQAAttention) else attn
    n_q = int(getattr(orig, "n_heads", getattr(orig, "num_heads", getattr(orig, "num_attention_heads", 0))) or 0)
    n_kv = int(getattr(orig, "n_kv_heads", getattr(orig, "num_key_value_heads", n_q)) or 0)
    head_dim = int(getattr(orig, "head_dim", 0) or 0)
    if head_dim <= 0:
        use_qk_norm = bool(getattr(orig, "use_qk_norm", True))
        q_norm = getattr(orig, "q_norm", None) if use_qk_norm else None
        k_norm = getattr(orig, "k_norm", None) if use_qk_norm else None
        if q_norm is not None and hasattr(q_norm, "weight"):
            qw = q_norm.weight
            if qw.ndim == 2:
                head_dim = int(qw.shape[-1])
            elif qw.ndim == 1:
                w_q = getattr(getattr(orig, "q_proj", None), "weight", None)
                if w_q is not None and n_q > 1 and int(qw.shape[-1]) == int(w_q.shape[0]):
                    head_dim = int(qw.shape[-1]) // n_q
                else:
                    head_dim = int(qw.shape[-1])
        elif k_norm is not None and hasattr(k_norm, "weight"):
            kw = k_norm.weight
            if kw.ndim == 2:
                head_dim = int(kw.shape[-1])
            elif kw.ndim == 1:
                w_k = getattr(getattr(orig, "k_proj", None), "weight", None)
                if w_k is not None and n_kv > 1 and int(kw.shape[-1]) == int(w_k.shape[0]):
                    head_dim = int(kw.shape[-1]) // n_kv
                else:
                    head_dim = int(kw.shape[-1])
        elif hasattr(orig, "k_proj") and hasattr(orig.k_proj, "weight") and n_kv > 0:
            head_dim = int(orig.k_proj.weight.shape[0]) // n_kv
        elif hasattr(orig, "v_proj") and hasattr(orig.v_proj, "weight") and n_kv > 0:
            head_dim = int(orig.v_proj.weight.shape[0]) // n_kv
        elif hasattr(orig, "q_proj") and hasattr(orig.q_proj, "weight") and n_q > 0:
            head_dim = int(orig.q_proj.weight.shape[0]) // n_q
        elif hasattr(orig, "scale") and float(orig.scale) > 0:
            head_dim = int(round(1.0 / (float(orig.scale) ** 2)))
        elif hasattr(orig, "o_proj") and hasattr(orig.o_proj, "weight") and not hasattr(orig.o_proj, "bits") and n_q > 0:
            head_dim = int(orig.o_proj.weight.shape[1]) // n_q
    assert n_q > 0 and n_kv > 0 and head_dim > 0, (
        f"Could not infer GQA dims from {type(orig).__name__} (n_q={n_q}, n_kv={n_kv}, head_dim={head_dim})"
    )
    return n_q, n_kv, head_dim


class HorizonGQAAttention(nn.Module):
    """Zero-weight-copy HorizonKV wrapper around standard GQA AND Qwen3.5/Qwen3-Next gated-query GQA."""

    def __init__(self, orig_attn: nn.Module):
        super().__init__()
        self._orig = orig_attn
        self.n_heads, self.n_kv_heads, self.head_dim = infer_gqa_dims(orig_attn)
        self._is_gated_q_proj: bool = is_qwen3_5_gated_gqa_attention(orig_attn)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if not isinstance(cache, HorizonGQACache):
            return self._orig(x, mask=mask, cache=cache)

        if cache._io_error or (cache._session_health and cache._session_health[0]):
            reason = cache._io_error or cache._session_health[0]
            raise RuntimeError(
                f"HorizonGQACache is unusable after an earlier I/O error ({reason}); "
                "discard or reload the session."
            )

        attn = self._orig
        B, L, _ = x.shape
        if B != 1:
            raise NotImplementedError(
                f"HorizonGQAAttention currently supports batch_size == 1 only; received batch_size={B}"
            )

        n_q = self.n_heads
        n_kv = self.n_kv_heads
        d_h = self.head_dim
        offset = cache.offset
        kv_len = offset + L
        custom_mask_4d, custom_mask_is_add = _normalize_gqa_custom_mask(mask, n_q, L, kv_len)

        # 1. Q/K/V projections + optional QK-Norm (supports standard q/k/v_proj, fused qkv_proj,
        #    Qwen3.5 gated q_proj, OLMo2 full-projection QK-norm, Cohere 2D LayerNorm2D, Qwen3/Gemma3 per-head norm!)
        use_qk_norm = bool(getattr(attn, "use_qk_norm", True))
        q_norm = getattr(attn, "q_norm", None) if use_qk_norm else None
        k_norm = getattr(attn, "k_norm", None) if use_qk_norm else None

        gate: Optional[mx.array] = None
        if self._is_gated_q_proj:
            q_proj_out = attn.q_proj(x)
            q_raw_4d, gate = mx.split(q_proj_out.reshape(B, L, n_q, 2 * d_h), 2, axis=-1)
            gate = gate.reshape(B, L, n_q * d_h)
            q = _apply_qk_norm(q_raw_4d, q_norm, B, L, n_q, d_h)
            k = _apply_qk_norm(attn.k_proj(x), k_norm, B, L, n_kv, d_h)
            v = attn.v_proj(x).reshape(B, L, n_kv, d_h)
        elif hasattr(attn, "qkv_proj"):
            qkv = attn.qkv_proj(x)
            q_end = n_q * d_h
            k_end = q_end + n_kv * d_h
            q_flat, k_flat, v_flat = mx.split(qkv, [q_end, k_end], axis=-1)
            q = _apply_qk_norm(q_flat, q_norm, B, L, n_q, d_h)
            k = _apply_qk_norm(k_flat, k_norm, B, L, n_kv, d_h)
            v = v_flat.reshape(B, L, n_kv, d_h)
        else:
            q_flat, k_flat, v_flat = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
            q = _apply_qk_norm(q_flat, q_norm, B, L, n_q, d_h)
            k = _apply_qk_norm(k_flat, k_norm, B, L, n_kv, d_h)
            v = v_flat.reshape(B, L, n_kv, d_h)

        q_raw = q.transpose(0, 2, 1, 3)  # (1, H, L, D)
        k_raw = k.transpose(0, 2, 1, 3)  # (1, G, L, D)
        v_t = v.transpose(0, 2, 1, 3)    # (1, G, L, D)

        # 2. RoPE at exact sequence offset (handles both full and partial RoPE natively)
        rope = getattr(attn, "rope", None)
        if rope is not None:
            q_rot = rope(q_raw, offset=offset)
            k_rot = rope(k_raw, offset=offset)
        else:
            q_rot = q_raw
            k_rot = k_raw

        # Preserve non-standard attention scale (e.g. Gemma2 query_pre_attn_scalar)
        attn_scale = float(getattr(attn, "scale", d_h**-0.5))
        default_scale = float(d_h**-0.5)
        if abs(attn_scale - default_scale) > 1e-6:
            q_rot = q_rot * (attn_scale / default_scale)

        # 3. Tiered O(1)-GPU + O(1)-Host-RAM + O(T)-NVMe L4 + Fused Metal int8 FlashDecoding attention.
        # Whenever any L4 archive has cold tokens, NEVER silently skip L4 on large chunks (L > 512):
        # tile into bounded 128-token slices with query_l4=True so multi-turn follow-ups always attend to L4!
        has_cold_l4 = any(
            a is not None and a.n_tok > 0 for a in cache.layer_state.l4_archives
        )
        tile_sz = 128
        try:
            if has_cold_l4 and L > 512:
                o_parts: list[mx.array] = []
                for s0 in range(0, L, tile_sz):
                    s1 = min(s0 + tile_sz, L)
                    cm_tile: Optional[mx.array] = None
                    if custom_mask_4d is not None:
                        if int(custom_mask_4d.shape[2]) == L:
                            cm_tile = custom_mask_4d[:, :, s0:s1, : offset + s1]
                        else:
                            cm_tile = custom_mask_4d[:, :, :, : offset + s1]
                    o_parts.append(
                        cache.layer_state.forward_chunk(
                            q_raw[0, :, s0:s1, :],
                            k_raw[0, :, s0:s1, :],
                            q_rot[0, :, s0:s1, :],
                            k_rot[0, :, s0:s1, :],
                            v_t[0, :, s0:s1, :],
                            query_l4=True,
                            custom_mask=cm_tile,
                            custom_mask_is_additive=custom_mask_is_add,
                        )
                    )
                o = mx.concatenate(o_parts, axis=1)  # (H, L, D)
            else:
                o = cache.layer_state.forward_chunk(
                    q_raw[0],
                    k_raw[0],
                    q_rot[0],
                    k_rot[0],
                    v_t[0],
                    query_l4=(L == 1 or has_cold_l4),
                    custom_mask=custom_mask_4d,
                    custom_mask_is_additive=custom_mask_is_add,
                )  # (H, L, D)
        except OSError as exc:
            msg = f"Layer {cache.layer_idx} I/O failure: {exc}"
            cache._io_error = msg
            if cache._session_health:
                cache._session_health[0] = msg
            raise

        out = o.transpose(1, 0, 2).reshape(1, L, n_q * d_h).astype(x.dtype)
        if gate is not None:
            out = (out * mx.sigmoid(gate)).astype(x.dtype)
        return attn.o_proj(out)


def is_standard_gqa_attention(attn: Any) -> bool:
    if isinstance(attn, HorizonGQAAttention):
        return True
    if hasattr(attn, "indexer") or hasattr(attn, "kv_a_proj_with_mqa"):
        return False
    # Reject attention layers with gated query/output projections (e.g., Qwen3.5 q_proj -> 2*n_heads*head_dim)
    if (
        getattr(attn, "attn_output_gate", False)
        or getattr(attn, "use_q_gate", False)
        or getattr(attn, "gated_attention", False)
        or hasattr(attn, "q_gate")
        or hasattr(attn, "g_proj")
        or hasattr(attn, "gate_proj")
    ):
        return False
    has_qkv = hasattr(attn, "qkv_proj")
    has_sep = hasattr(attn, "q_proj") and hasattr(attn, "k_proj") and hasattr(attn, "v_proj")
    if not ((has_qkv or has_sep) and hasattr(attn, "o_proj")):
        return False
    try:
        n_q, n_kv, d_h = infer_gqa_dims(attn)
    except Exception:
        return False
    if n_q <= 0 or n_kv <= 0 or d_h <= 0 or (n_q % n_kv != 0):
        return False
    # Verify exact projection output dimensions so gated projections (e.g. 2 * n_q * d_h) are cleanly rejected
    if has_qkv:
        w_qkv = getattr(attn.qkv_proj, "weight", None)
        if w_qkv is not None and int(w_qkv.shape[0]) != (n_q + 2 * n_kv) * d_h:
            return False
    else:
        w_q = getattr(attn.q_proj, "weight", None)
        w_k = getattr(attn.k_proj, "weight", None)
        w_v = getattr(attn.v_proj, "weight", None)
        if w_q is not None and int(w_q.shape[0]) != n_q * d_h:
            return False
        if w_k is not None and int(w_k.shape[0]) != n_kv * d_h:
            return False
        if w_v is not None and int(w_v.shape[0]) != n_kv * d_h:
            return False
    w_o = getattr(attn.o_proj, "weight", None)
    if w_o is not None and not hasattr(attn.o_proj, "bits"):
        if int(w_o.shape[1]) != n_q * d_h:
            return False
    use_qk_norm = bool(getattr(attn, "use_qk_norm", True))
    if use_qk_norm:
        if not _is_supported_qk_norm_module(getattr(attn, "q_norm", None), n_q, d_h):
            return False
        if not _is_supported_qk_norm_module(getattr(attn, "k_norm", None), n_kv, d_h):
            return False
    return True


def is_qwen3_5_gated_gqa_attention(attn: Any) -> bool:
    """Explicitly recognize verified Qwen3.5 / Qwen3-Next gated-query full-attention layers.

    Keeps `is_standard_gqa_attention()` strict so arbitrary unknown gated projections are
    still safely rejected until their gate semantics are verified.
    """
    orig = attn._orig if isinstance(attn, HorizonGQAAttention) else attn
    if hasattr(orig, "indexer") or hasattr(orig, "kv_a_proj_with_mqa"):
        return False
    cls_name = type(orig).__name__
    mod_name = getattr(type(orig), "__module__", "")
    is_known_cls = (
        cls_name in ("Qwen3NextAttention", "Qwen3_5Attention")
        or ("qwen3_next" in mod_name)
        or ("qwen3_5" in mod_name)
    )
    if not is_known_cls:
        return False
    if not (
        hasattr(orig, "q_proj")
        and hasattr(orig, "k_proj")
        and hasattr(orig, "v_proj")
        and hasattr(orig, "o_proj")
    ):
        return False
    try:
        n_q, n_kv, d_h = infer_gqa_dims(orig)
    except Exception:
        return False
    if n_q <= 0 or n_kv <= 0 or d_h <= 0 or (n_q % n_kv != 0):
        return False
    w_q = getattr(orig.q_proj, "weight", None)
    w_k = getattr(orig.k_proj, "weight", None)
    w_v = getattr(orig.v_proj, "weight", None)
    if w_q is None or int(w_q.shape[0]) != 2 * n_q * d_h:
        return False
    if w_k is not None and int(w_k.shape[0]) != n_kv * d_h:
        return False
    if w_v is not None and int(w_v.shape[0]) != n_kv * d_h:
        return False
    w_o = getattr(orig.o_proj, "weight", None)
    if w_o is not None and not hasattr(orig.o_proj, "bits"):
        if int(w_o.shape[1]) != n_q * d_h:
            return False
    return True


def is_supported_gqa_attention(attn: Any) -> bool:
    """Return True for standard GQA OR verified Qwen3.5 / Qwen3-Next gated-query GQA layers."""
    return is_standard_gqa_attention(attn) or is_qwen3_5_gated_gqa_attention(attn)


def extract_layer_inv_freq(attn: nn.Module, head_dim: int) -> Optional[mx.array]:
    orig = attn._orig if isinstance(attn, HorizonGQAAttention) else attn
    rope = getattr(orig, "rope", None)
    if rope is None:
        return None
    try:
        return extract_rope_inv_freq(rope, head_dim)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Zero-Drift Universal Layerwise Flash L4 Prefill (Standard GQA, Gated GQA, Hybrid)
# ---------------------------------------------------------------------------


def _resolve_gqa_inner_and_layers(model: Any) -> tuple[Any, list[nn.Module]]:
    """Resolve the inner backbone holding `(embed_tokens, layers, norm)` across MLX model wrappers."""
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
    ]
    for obj in candidates:
        if obj is not None:
            layers = getattr(obj, "layers", None)
            if layers is not None and getattr(obj, "embed_tokens", None) is not None:
                return obj, list(layers)
    for obj in candidates:
        if obj is not None:
            layers = getattr(obj, "layers", None)
            if layers is not None:
                return obj, list(layers)
    inner = getattr(model, "model", model)
    return inner, list(getattr(inner, "layers", []))


def _is_gemma_embedding_scaled(model: Any, inner: Any) -> bool:
    for obj in (inner, model):
        if obj is None:
            continue
        if "gemma" in type(obj).__name__.lower():
            return True
        args = getattr(obj, "args", None)
        mt = getattr(args, "model_type", None) if args is not None else None
        if isinstance(mt, str) and "gemma" in mt.lower():
            return True
    return False


def _clip_residual_fp16(x: mx.array, y: mx.array) -> mx.array:
    if x.dtype != mx.float16:
        return x + y
    bound = mx.finfo(mx.float16).max
    return mx.clip(x.astype(mx.float32) + y.astype(mx.float32), -bound, bound).astype(mx.float16)


def _is_recurrent_or_ssm_layer(layer: Any, cache: Any) -> bool:
    if getattr(layer, "is_linear", False) or hasattr(layer, "linear_attn"):
        return True
    if getattr(layer, "layer_type", None) in ("linear_attention", "mamba", "ssm", "recurrent"):
        return True
    if cache is not None and hasattr(cache, "cache") and isinstance(cache.cache, list) and not hasattr(cache, "keys"):
        return True
    return False


def _make_non_hkv_layer_mask(layer: Any, inner: Any, cache: Any, seq_len: int) -> Any:
    """Compute exact per-tile mask for non-HorizonKV layers (DeltaNet/SSM, sliding-window, or standard KVCache)."""
    if _is_recurrent_or_ssm_layer(layer, cache):
        if cache is not None and hasattr(cache, "make_mask"):
            return cache.make_mask(seq_len)
        return None
    if seq_len <= 1:
        if cache is not None and hasattr(cache, "make_mask"):
            try:
                return cache.make_mask(seq_len)
            except TypeError:
                return None
        return None

    attn = getattr(layer, "self_attn", None)
    orig_attn = getattr(attn, "_orig", attn) if attn is not None else None
    need_array = bool(getattr(orig_attn, "attn_logit_softcapping", None))
    is_sliding = bool(
        getattr(layer, "use_sliding", False)
        or getattr(layer, "is_sliding", False)
        or getattr(layer, "layer_type", None) in ("sliding_attention", "local_attention")
    )
    win_sz: Optional[int] = None
    if is_sliding:
        for obj in (layer, orig_attn, inner):
            if obj is None:
                continue
            w = getattr(obj, "sliding_window", None) or getattr(obj, "window_size", None)
            if w is not None:
                win_sz = int(w)
                break

    if cache is not None and hasattr(cache, "make_mask"):
        try:
            if win_sz is not None:
                return cache.make_mask(seq_len, return_array=need_array, window_size=win_sz)
            if need_array:
                return cache.make_mask(seq_len, return_array=True)
            return cache.make_mask(seq_len)
        except TypeError:
            return cache.make_mask(seq_len)
    return "causal"


_KNOWN_GQA_BLOCK_SUBMODULES = frozenset((
    "self_attn",
    "mlp",
    "block_sparse_moe",
    "feed_forward",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
))


def _contains_nn_module(obj: Any) -> bool:
    if isinstance(obj, nn.Module):
        return True
    if isinstance(obj, (list, tuple)):
        return any(_contains_nn_module(x) for x in obj)
    if isinstance(obj, dict):
        return any(_contains_nn_module(x) for x in obj.values())
    return False


def _classify_gqa_block_layout(layer: nn.Module) -> str:
    """Classify a HorizonKV GQA TransformerBlock into a verified residual/norm layout.

    Returns one of:
      - `"standard"`: pre-norm sequential (Llama, Qwen2/3/3.5, Mistral, Mixtral, Phi3)
      - `"sandwich"`: pre+post sandwich norm (Gemma2, Gemma3)
      - `"parallel"`: parallel attn + MLP sharing `input_layernorm` (Cohere, Phi)
      - `"post_norm"`: post-attention + post-FFN norms with no `input_layernorm` (OLMo2, OLMo3, EXAONE4)

    Raises `ValueError` for unknown/non-standard block layouts so layerwise prefill never
    silently skips norms, drops parallel branches, or mis-wires residual connections.
    """
    children = layer.children() if hasattr(layer, "children") and callable(layer.children) else {}
    unknown_children = sorted(
        k for k, v in children.items()
        if k not in _KNOWN_GQA_BLOCK_SUBMODULES and _contains_nn_module(v)
    )
    if unknown_children:
        raise ValueError(
            f"Unsupported non-standard GQA TransformerBlock layout on {type(layer).__name__}: "
            f"unrecognized submodules {unknown_children!r}. Use streaming prefill (`mode='streaming'`) instead."
        )
    if getattr(layer, "layer_scalar", None) is not None:
        raise ValueError(
            f"Unsupported non-standard GQA TransformerBlock layout on {type(layer).__name__}: "
            "non-standard `layer_scalar` residual scaling is not supported in layerwise prefill."
        )
    n_ffn = sum(
        getattr(layer, attr, None) is not None
        for attr in ("mlp", "block_sparse_moe", "feed_forward")
    )
    if n_ffn > 1:
        raise ValueError(
            f"Unsupported non-standard GQA TransformerBlock layout on {type(layer).__name__}: "
            "multiple FFN submodules found."
        )

    has_in = getattr(layer, "input_layernorm", None) is not None
    has_pa = getattr(layer, "post_attention_layernorm", None) is not None
    has_pre_ffn = getattr(layer, "pre_feedforward_layernorm", None) is not None
    has_post_ffn = getattr(layer, "post_feedforward_layernorm", None) is not None

    if has_in and has_pa and has_pre_ffn and has_post_ffn:
        return "sandwich"
    if has_in and has_pa and not has_pre_ffn and not has_post_ffn:
        return "standard"
    if has_in and not has_pa and not has_pre_ffn and not has_post_ffn:
        return "parallel"
    if not has_in and has_pa and not has_pre_ffn and has_post_ffn:
        return "post_norm"

    raise ValueError(
        f"Unsupported non-standard GQA TransformerBlock norm layout on {type(layer).__name__} "
        f"(input_layernorm={has_in}, post_attention_layernorm={has_pa}, "
        f"pre_feedforward_layernorm={has_pre_ffn}, post_feedforward_layernorm={has_post_ffn}). "
        "Use streaming prefill (`mode='streaming'`) instead."
    )


def prefill_gqa_layerwise_l4(
    model: nn.Module,
    input_ids: mx.array,
    caches: list[Any],
    *,
    chunk_q: int = 2048,
    kv_proj_chunk: int = 4096,
) -> mx.array:
    """Zero-drift Layer-by-Layer Flash L4 Prefill for ALL GQA & Hybrid MLX models.

    Computes exact causal Metal SDPA one layer at a time so only ONE layer's transient
    `(K_l, V_l)` buffer is ever live on GPU (~1/L of stock KV!), directly populates each
    `HorizonGQACache` (`L0` sinks, `L1_hot`, optional `L1_med`, chronological int8 `L4`
    archives on RAM/NVMe/sector-aligned/AES-256-GCM, and `L2_ep` on non-L4 groups) with
    zero array slices pinning `K_l`/`V_l`, and runs non-HorizonKV hybrid layers (e.g.,
    Qwen3.5/Qwen3-Next `GatedDeltaNet` `ArraysCache` or sliding-window `RotatingKVCache`)
    in exact causal chunks. Returns last-token logits of shape `(1, 1, V)`.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids of shape (1, T), got shape {tuple(input_ids.shape)}")
    if int(input_ids.shape[0]) != 1:
        raise NotImplementedError(
            f"prefill_gqa_layerwise_l4 currently supports batch_size == 1 only; received batch_size={int(input_ids.shape[0])}"
        )
    T = int(input_ids.shape[1])
    if T <= 0:
        raise ValueError("prefill_gqa_layerwise_l4 requires non-empty input_ids (T >= 1).")
    chunk_q = int(chunk_q)
    kv_proj_chunk = int(kv_proj_chunk)
    if chunk_q <= 0 or kv_proj_chunk <= 0:
        raise ValueError(f"chunk_q ({chunk_q}) and kv_proj_chunk ({kv_proj_chunk}) must be >= 1.")

    inner, layers = _resolve_gqa_inner_and_layers(model)
    n_layers = len(layers)
    if len(caches) != n_layers:
        raise ValueError(f"Expected {n_layers} caches for {n_layers} layers, got {len(caches)}")
    for li, c in enumerate(caches):
        if c is None:
            continue
        if isinstance(c, HorizonGQACache):
            if c.offset != 0:
                raise ValueError(
                    f"prefill_gqa_layerwise_l4 requires fresh empty caches (all offset == 0); "
                    f"layer {li} HorizonGQACache has offset={c.offset}."
                )
        else:
            off = getattr(c, "offset", 0)
            if isinstance(off, int) and off != 0:
                raise ValueError(
                    f"prefill_gqa_layerwise_l4 requires fresh empty caches (all offset == 0); "
                    f"layer {li} {type(c).__name__} has offset={off}."
                )
            empty_fn = getattr(c, "empty", None)
            if callable(empty_fn) and not empty_fn():
                raise ValueError(
                    f"prefill_gqa_layerwise_l4 requires fresh empty caches; "
                    f"layer {li} {type(c).__name__} is non-empty."
                )

    # Validate all HorizonGQACache layer block layouts & Q/K norm shapes upfront before mutating any cache
    layer_layouts: dict[int, str] = {}
    for li, (layer, c) in enumerate(zip(layers, caches)):
        if not isinstance(c, HorizonGQACache):
            continue
        if c.layer_state.l2_bits != 8:
            raise ValueError(
                f"prefill_gqa_layerwise_l4 requires 8-bit L2/L4 quantization, got l2_bits={c.layer_state.l2_bits}"
            )
        layer_layouts[li] = _classify_gqa_block_layout(layer)
        raw_attn = getattr(layer, "self_attn", None)
        if raw_attn is None:
            raise ValueError(f"Layer {li} ({type(layer).__name__}) has no `self_attn` module.")
        attn_chk = raw_attn._orig if isinstance(raw_attn, HorizonGQAAttention) else raw_attn
        if bool(getattr(attn_chk, "use_qk_norm", True)):
            qn = getattr(attn_chk, "q_norm", None)
            kn = getattr(attn_chk, "k_norm", None)
            if not _is_supported_qk_norm_module(qn, c.n_q, c.head_dim):
                raise ValueError(
                    f"Unsupported q_norm weight shape {tuple(qn.weight.shape)} on layer {li} "
                    f"for (n_heads={c.n_q}, head_dim={c.head_dim})."
                )
            if not _is_supported_qk_norm_module(kn, c.n_kv, c.head_dim):
                raise ValueError(
                    f"Unsupported k_norm weight shape {tuple(kn.weight.shape)} on layer {li} "
                    f"for (n_kv_heads={c.n_kv}, head_dim={c.head_dim})."
                )

    h = inner.embed_tokens(input_ids)
    if _is_gemma_embedding_scaled(model, inner):
        args_obj = getattr(inner, "args", None) or getattr(model, "args", None)
        h_sz = getattr(args_obj, "hidden_size", None) if args_obj is not None else None
        if h_sz is not None:
            h = h * mx.array(float(h_sz) ** 0.5, mx.bfloat16).astype(h.dtype)
    mx.eval(h)

    for li, layer in enumerate(layers):
        cache = caches[li]
        if isinstance(cache, HorizonGQACache):
            st = cache.layer_state
            block_layout = layer_layouts[li]
            raw_attn = layer.self_attn
            attn = raw_attn._orig if isinstance(raw_attn, HorizonGQAAttention) else raw_attn
            n_q, n_kv, d_h = cache.n_q, cache.n_kv, cache.head_dim
            is_gated = is_qwen3_5_gated_gqa_attention(attn)
            has_qkv = hasattr(attn, "qkv_proj")
            rope = getattr(attn, "rope", None)
            use_qk_norm = bool(getattr(attn, "use_qk_norm", True))
            k_norm = getattr(attn, "k_norm", None) if use_qk_norm else None
            q_norm = getattr(attn, "q_norm", None) if use_qk_norm else None
            in_norm = getattr(layer, "input_layernorm", None)
            post_attn_norm = getattr(layer, "post_attention_layernorm", None)
            pre_ffn_norm = getattr(layer, "pre_feedforward_layernorm", None)
            post_ffn_norm = getattr(layer, "post_feedforward_layernorm", None)
            ffn = (
                getattr(layer, "mlp", None)
                or getattr(layer, "block_sparse_moe", None)
                or getattr(layer, "feed_forward", None)
            )
            use_clip_res = bool(block_layout == "sandwich" and h.dtype == mx.float16)
            attn_scale = float(getattr(attn, "scale", d_h**-0.5))
            act_dtype = h.dtype

            # 1. Build transient layer K_l, V_l in kv_proj_chunk slices (only 1/L of full KV on GPU!)
            k_chunks: list[mx.array] = []
            v_chunks: list[mx.array] = []
            for c0 in range(0, T, kv_proj_chunk):
                c1 = min(c0 + kv_proj_chunk, T)
                Lc = c1 - c0
                hc = h[:, c0:c1, :]
                x = in_norm(hc) if in_norm is not None else hc
                if is_gated:
                    kc_flat = attn.k_proj(x)
                    vc = attn.v_proj(x).reshape(1, Lc, n_kv, d_h).transpose(0, 2, 1, 3)
                elif has_qkv:
                    qkv = attn.qkv_proj(x)
                    q_end = n_q * d_h
                    k_end = q_end + n_kv * d_h
                    _, kc_flat, vc_flat = mx.split(qkv, [q_end, k_end], axis=-1)
                    vc = vc_flat.reshape(1, Lc, n_kv, d_h).transpose(0, 2, 1, 3)
                else:
                    kc_flat = attn.k_proj(x)
                    vc = attn.v_proj(x).reshape(1, Lc, n_kv, d_h).transpose(0, 2, 1, 3)
                kc_raw = _apply_qk_norm(kc_flat, k_norm, 1, Lc, n_kv, d_h)
                kc_t = kc_raw.transpose(0, 2, 1, 3)  # (1, n_kv, Lc, d_h)
                kc = rope(kc_t, offset=c0) if rope is not None else kc_t
                mx.eval(kc, vc)
                k_chunks.append(kc)
                v_chunks.append(vc)
            K_l = k_chunks[0] if len(k_chunks) == 1 else mx.concatenate(k_chunks, axis=2)  # (1, n_kv, T, d_h)
            V_l = v_chunks[0] if len(v_chunks) == 1 else mx.concatenate(v_chunks, axis=2)  # (1, n_kv, T, d_h)
            del k_chunks, v_chunks
            mx.eval(K_l, V_l)

            # 2. Populate L0 sinks, L1_hot ring, L1_med with explicit copies (ZERO slices pinning K_l/V_l!)
            n_sk = min(st.SINK, T)
            n_rg = min(st.W, T)
            rg_start = T - n_rg
            med_end = max(0, rg_start)
            med_start = max(0, med_end - st.W_med) if st.W_med > 0 else med_end
            n_med = med_end - med_start

            if n_sk > 0:
                st.sink_k = mx.array(np.array(K_l[0, :, :n_sk, :].astype(mx.float32)), dtype=st.sdtype)
                st.sink_v = mx.array(np.array(V_l[0, :, :n_sk, :].astype(mx.float32)), dtype=st.sdtype)
                if n_sk < st.SINK:
                    pad_z = mx.zeros((n_kv, st.SINK - n_sk, d_h), dtype=st.sdtype)
                    st.sink_k = mx.concatenate([st.sink_k, pad_z], axis=1)
                    st.sink_v = mx.concatenate([st.sink_v, pad_z], axis=1)
            else:
                st.sink_k = mx.zeros((n_kv, st.SINK, d_h), dtype=st.sdtype)
                st.sink_v = mx.zeros((n_kv, st.SINK, d_h), dtype=st.sdtype)
            st.n_sink = n_sk

            if n_rg > 0:
                st.ring_k = mx.array(np.array(K_l[0, :, rg_start:T, :].astype(mx.float32)), dtype=st.sdtype)
                st.ring_v = mx.array(np.array(V_l[0, :, rg_start:T, :].astype(mx.float32)), dtype=st.sdtype)
            else:
                st.ring_k = mx.zeros((n_kv, 0, d_h), dtype=st.sdtype)
                st.ring_v = mx.zeros((n_kv, 0, d_h), dtype=st.sdtype)
            st.ring_pos = mx.arange(rg_start, T, dtype=mx.int32)
            st.ring_ep = mx.zeros((n_kv, n_rg), dtype=mx.float32)
            st.ring_hh = mx.zeros((n_kv, n_rg), dtype=mx.float32)

            if st.W_med > 0 and n_med > 0:
                mk_f = K_l[0, :, med_start:med_end, :].astype(mx.float32)
                mv_f = V_l[0, :, med_start:med_end, :].astype(mx.float32)
                mks = mx.clip(mx.max(mx.abs(mk_f), axis=-1, keepdims=True) / 127.0, 6e-8, 65504.0).astype(mx.float16)
                mk = mx.clip(mx.round(mk_f / mks.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
                mvs = mx.clip(mx.max(mx.abs(mv_f), axis=-1, keepdims=True) / 127.0, 6e-8, 65504.0).astype(mx.float16)
                mv = mx.clip(mx.round(mv_f / mvs.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
                mx.eval(mk, mv, mks, mvs)
                st.med_k = mx.array(np.array(mk), dtype=mx.int8)
                st.med_v = mx.array(np.array(mv), dtype=mx.int8)
                st.med_ks = mx.array(np.array(mks), dtype=mx.float16)
                st.med_vs = mx.array(np.array(mvs), dtype=mx.float16)
                st.med_pos = mx.arange(med_start, med_end, dtype=mx.int32)
                st.med_ep = mx.zeros((n_kv, n_med), dtype=mx.float32)
                st.med_hh = mx.zeros((n_kv, n_med), dtype=mx.float32)

            # 3. Spill chronological [st.SINK .. med_start) int8 K/V into L4 archives & populate L2_ep on non-L4 groups
            mid_lo = st.SINK
            mid_hi = med_start
            if mid_hi > mid_lo:
                has_non_l4_ep = any(
                    (st.l4_archives[g] is None and st.K_ep_g[g] > 0) for g in range(n_kv)
                )
                for b0 in range(mid_lo, mid_hi, 8192):
                    b1 = min(b0 + 8192, mid_hi)
                    M = b1 - b0
                    kf = K_l[0, :, b0:b1, :].astype(mx.float32)
                    vf = V_l[0, :, b0:b1, :].astype(mx.float32)
                    ks_c = mx.clip(mx.max(mx.abs(kf), axis=-1, keepdims=True) / 127.0, 6e-8, 65504.0).astype(mx.float16)
                    ki_c = mx.clip(mx.round(kf / ks_c.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
                    vs_c = mx.clip(mx.max(mx.abs(vf), axis=-1, keepdims=True) / 127.0, 6e-8, 65504.0).astype(mx.float16)
                    vi_c = mx.clip(mx.round(vf / vs_c.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
                    mx.eval(ki_c, ks_c, vi_c, vs_c)

                    pos_blk = np.arange(b0, b1, dtype=np.int32)
                    ki_np = np.array(ki_c)
                    ks_np = np.array(ks_c)[:, :, 0]
                    vi_np = np.array(vi_c)
                    vs_np = np.array(vs_c)[:, :, 0]
                    for g in range(n_kv):
                        arch = st.l4_archives[g]
                        if arch is not None:
                            arch.append_evicted(ki_np[g], vi_np[g], ks_np[g], vs_np[g], pos_blk)

                    if has_non_l4_ep:
                        p_sub = mx.arange(b0, b1, dtype=mx.int32)
                        k_raw_sub = (
                            _inverse_rope(kf, p_sub, st._inv_freq)
                            if (rope is not None and st._inv_freq is not None)
                            else kf
                        )
                        if st.use_gate_v2:
                            feats_v2 = build_l1_exit_features(k_raw_sub, vf, M)
                            sc_all = st.params.adm_gate.score(feats_v2)  # (n_kv, M)
                        else:
                            sc_parts: list[mx.array] = []
                            for sb0 in range(0, M, 256):
                                sb1 = min(sb0 + 256, M)
                                k_sb = k_raw_sub[:, sb0:sb1, :]
                                sc_parts.append(st._compute_novelty(k_sb))
                                if st.cfg.nov_mode == "kept":
                                    bsz = st.cfg.bank_size
                                    head_sz = bsz // 4
                                    tail_sz = bsz - head_sz
                                    kn = _l2_norm(k_sb).astype(mx.bfloat16)
                                    prev = st._bank_raw_k
                                    if prev.shape[1] == 0:
                                        st._bank_raw_k = kn[:, -min(sb1 - sb0, bsz) :, :]
                                    elif prev.shape[1] + (sb1 - sb0) <= bsz:
                                        st._bank_raw_k = mx.concatenate([prev, kn], axis=1)
                                    else:
                                        head = prev[:, :head_sz, :]
                                        tail = mx.concatenate([prev[:, head_sz:, :], kn], axis=1)[:, -tail_sz:, :]
                                        st._bank_raw_k = mx.concatenate([head, tail], axis=1)
                            sc_all = sc_parts[0] if len(sc_parts) == 1 else mx.concatenate(sc_parts, axis=1)

                        for g in range(n_kv):
                            n_ep = st.K_ep_g[g]
                            if st.l4_archives[g] is not None or n_ep <= 0:
                                continue
                            sc_g = (
                                _span_max_pool_1d(sc_all[g], st.cfg.span_pool_k, right_decay=st.cfg.span_pool_alpha)
                                if st.cfg.span_pool_k > 1
                                else sc_all[g]
                            )
                            cand_k = mx.concatenate([st.ep_k[g], ki_c[g]], axis=0)
                            cand_v = mx.concatenate([st.ep_v[g], vi_c[g]], axis=0)
                            cand_ks = mx.concatenate([st.ep_ks[g], ks_c[g]], axis=0)
                            cand_vs = mx.concatenate([st.ep_vs[g], vs_c[g]], axis=0)
                            cand_pos = mx.concatenate([st.ep_pos[g], p_sub], axis=0)
                            cand_sc = mx.concatenate([st.ep_score[g], sc_g], axis=0)
                            order = mx.argpartition(-cand_sc, n_ep)[:n_ep]
                            st.ep_k[g] = cand_k[order]
                            st.ep_v[g] = cand_v[order]
                            st.ep_ks[g] = cand_ks[order]
                            st.ep_vs[g] = cand_vs[order]
                            st.ep_pos[g] = cand_pos[order]
                            st.ep_score[g] = cand_sc[order]

            st.t = T
            cache.offset = T
            st._l2_dirty = True
            st._clear_l4_cache()
            mx.eval(*st.eval_tensors())

            # 4. Exact causal Flash-SDPA + residual + MLP in chunk_q tiles, then free K_l/V_l immediately!
            # On the final layer, only the final tile ending at T is needed for final norm + lm_head
            # (cache is already populated), preserving the exact Steel FlashAttention tile dispatch.
            tile_ranges = [(max(0, T - chunk_q), T)] if li == n_layers - 1 else [
                (s0, min(s0 + chunk_q, T)) for s0 in range(0, T, chunk_q)
            ]
            h_next_chunks: list[mx.array] = []
            for s0, s1 in tile_ranges:
                L_c = s1 - s0
                hc = h[:, s0:s1, :]
                x = in_norm(hc) if in_norm is not None else hc

                gate: Optional[mx.array] = None
                if is_gated:
                    q_proj_out = attn.q_proj(x)
                    qc_4d, gate = mx.split(q_proj_out.reshape(1, L_c, n_q, 2 * d_h), 2, axis=-1)
                    gate = gate.reshape(1, L_c, n_q * d_h)
                    qc_raw = _apply_qk_norm(qc_4d, q_norm, 1, L_c, n_q, d_h)
                elif has_qkv:
                    qkv = attn.qkv_proj(x)
                    qc_flat = qkv[..., : n_q * d_h]
                    qc_raw = _apply_qk_norm(qc_flat, q_norm, 1, L_c, n_q, d_h)
                else:
                    qc_flat = attn.q_proj(x)
                    qc_raw = _apply_qk_norm(qc_flat, q_norm, 1, L_c, n_q, d_h)

                qs = qc_raw.transpose(0, 2, 1, 3)  # (1, n_q, L_c, d_h)
                if rope is not None:
                    qs = rope(qs, offset=s0)

                o = mx.fast.scaled_dot_product_attention(
                    qs,
                    K_l[:, :, :s1, :],
                    V_l[:, :, :s1, :],
                    scale=attn_scale,
                    mask="causal" if L_c > 1 else None,
                )
                out = o.transpose(0, 2, 1, 3).reshape(1, L_c, n_q * d_h).astype(act_dtype)
                if gate is not None:
                    out = (out * mx.sigmoid(gate)).astype(act_dtype)
                attn_out = attn.o_proj(out)

                if block_layout == "parallel":
                    # Cohere / Phi parallel attention + MLP sharing `x = input_layernorm(hc)` in bounded tiles
                    if ffn is not None:
                        ffn_out = ffn(x)
                        h_out = attn_out + ffn_out + hc
                    else:
                        h_out = hc + attn_out
                elif block_layout == "post_norm":
                    # OLMo2 / OLMo3 / EXAONE4 post-norm block (no input_layernorm)
                    h_res = hc + post_attn_norm(attn_out)
                    if ffn is not None:
                        h_out = h_res + post_ffn_norm(ffn(h_res))
                    else:
                        h_out = h_res
                elif block_layout == "sandwich":
                    # Gemma2 / Gemma3 pre+post sandwich norm block
                    attn_out = post_attn_norm(attn_out)
                    h_res = _clip_residual_fp16(hc, attn_out) if use_clip_res else (hc + attn_out)
                    if ffn is not None:
                        ffn_out = post_ffn_norm(ffn(pre_ffn_norm(h_res)))
                        h_out = _clip_residual_fp16(h_res, ffn_out) if use_clip_res else (h_res + ffn_out)
                    else:
                        h_out = h_res
                else:
                    # Standard pre-norm sequential block (Llama, Qwen2/3/3.5, Mistral, Mixtral, Phi3)
                    h_res = hc + attn_out
                    if ffn is not None:
                        h_out = h_res + ffn(post_attn_norm(h_res))
                    else:
                        h_out = h_res

                mx.eval(h_out)
                h_next_chunks.append(h_out)

            del K_l, V_l
            h = h_next_chunks[0] if len(h_next_chunks) == 1 else mx.concatenate(h_next_chunks, axis=1)
            del h_next_chunks
            mx.eval(h)
            mx.clear_cache()
        else:
            # Case B: non-HorizonKV layer (e.g., Qwen3.5 GatedDeltaNet ArraysCache or sliding-window KVCache)
            h_next_chunks = []
            for s0 in range(0, T, chunk_q):
                s1 = min(s0 + chunk_q, T)
                L_c = s1 - s0
                m_c = _make_non_hkv_layer_mask(layer, inner, cache, L_c)
                h_c = layer(h[:, s0:s1, :], mask=m_c, cache=cache)
                if cache is not None and hasattr(cache, "state"):
                    mx.eval(h_c, cache.state)
                else:
                    mx.eval(h_c)
                h_next_chunks.append(h_c)
            h = h_next_chunks[0] if len(h_next_chunks) == 1 else mx.concatenate(h_next_chunks, axis=1)
            del h_next_chunks
            mx.eval(h)
            mx.clear_cache()

    norm_fn = getattr(inner, "norm", None)
    h_last = norm_fn(h[:, -1:, :]) if norm_fn is not None else h[:, -1:, :]
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and inner is not model:
        lm_head = getattr(inner, "lm_head", None)
    if lm_head is None and hasattr(model, "language_model"):
        lm_head = getattr(model.language_model, "lm_head", None)
    if lm_head is not None:
        logits = lm_head(h_last)
    else:
        logits = inner.embed_tokens.as_linear(h_last)
    logit_scale: Optional[float] = None
    for obj in (inner, model):
        args_obj = getattr(obj, "args", None) if obj is not None else None
        ls = getattr(args_obj, "logit_scale", None) if args_obj is not None else None
        if ls is not None:
            logit_scale = float(ls)
            break
    if logit_scale is not None and logit_scale != 1.0:
        logits = logits * logit_scale
    final_cap = getattr(model, "final_logit_softcapping", None)
    if final_cap is not None and float(final_cap) > 0.0:
        cap = float(final_cap)
        logits = mx.tanh(logits / cap) * cap
    mx.eval(logits)
    return logits


# ---------------------------------------------------------------------------
# Self-Contained Atomic Persistent GQA Sessions (Plaintext + AES-256-GCM AEAD)
# ---------------------------------------------------------------------------

_DTYPE_TO_NAME: dict[mx.Dtype, str] = {
    mx.bfloat16: "bfloat16",
    mx.float16: "float16",
    mx.float32: "float32",
    mx.int8: "int8",
    mx.uint8: "uint8",
    mx.int32: "int32",
}
_NAME_TO_DTYPE: dict[str, mx.Dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}


def _mx_to_lossless_np(arr: mx.array) -> tuple[np.ndarray, str]:
    mx.eval(arr)
    if arr.dtype == mx.bfloat16:
        return np.array(arr.view(mx.uint16), dtype=np.uint16), "bfloat16_u16"
    for dt, name in _DTYPE_TO_NAME.items():
        if arr.dtype == dt:
            return np.array(arr), name
    return np.array(arr.astype(mx.float32), dtype=np.float32), "float32"


def _lossless_np_to_mx(arr: np.ndarray, enc: str) -> mx.array:
    if enc == "bfloat16_u16":
        return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
    dt = _NAME_TO_DTYPE.get(enc)
    if dt is not None:
        return mx.array(arr, dtype=dt)
    return mx.array(arr)


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _resolve_session_relpath(sdir: Path, rel_name: str) -> Path:
    root = sdir.resolve()
    cand = (root / rel_name).resolve()
    if not cand.is_relative_to(root):
        raise ValueError(f"Refusing path traversal outside session dir: {rel_name!r}")
    return cand


def _canonical_gqa_manifest_bytes(meta: dict[str, Any]) -> bytes:
    cleaned = json.loads(json.dumps(meta))
    enc = cleaned.get("encryption")
    if isinstance(enc, dict):
        enc.pop("manifest_mac_hex", None)
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _export_group_l4_archive(
    arch: GroupL4Archive,
    sdir: Path,
    rel_stem: str,
    *,
    dst_layer_cipher: Optional[Any],
    arrays: dict[str, np.ndarray],
    arr_prefix: str,
) -> dict[str, Any]:
    """Export one `GroupL4Archive` (RAM or Disk/Delta) into self-contained atomic `.blk`/`.box` files."""
    blk_rel = f"{rel_stem}.blk"
    box_rel = f"{rel_stem}.box"
    blk_dst = sdir / blk_rel
    box_dst = sdir / box_rel
    blk_dst.parent.mkdir(parents=True, exist_ok=True)
    has_mbox_export = bool(getattr(arch, "enable_moment_residual", False) and getattr(arch, "_mbox_dtype", None) is not None)
    mbox_rel = f"{rel_stem}.mbox" if has_mbox_export else None
    mbox_dst = (sdir / mbox_rel) if mbox_rel is not None else None

    B, D = arch.box_block_size, arch.d_h
    sector_align = bool(getattr(arch, "sector_align", False))
    raw_blk_sz = dst_layer_cipher.disk_record_bytes(arch._blk_bytes) if dst_layer_cipher is not None else arch._blk_bytes
    dst_blk_sz = ((raw_blk_sz + 4095) // 4096) * 4096 if sector_align else raw_blk_sz
    dst_box_sz = dst_layer_cipher.disk_record_bytes(arch._box_bytes) if dst_layer_cipher is not None else arch._box_bytes
    dst_mbox_sz = (
        (dst_layer_cipher.disk_record_bytes(arch._mbox_bytes) if dst_layer_cipher is not None else arch._mbox_bytes)
        if has_mbox_export
        else 0
    )

    def _pad_out(raw: bytes, cnt: int) -> bytes:
        if (not sector_align) or dst_blk_sz == raw_blk_sz or cnt <= 0:
            return raw
        out = np.zeros((cnt, dst_blk_sz), dtype=np.uint8)
        out[:, :raw_blk_sz] = np.frombuffer(raw, dtype=np.uint8).reshape(cnt, raw_blk_sz)
        return out.tobytes()

    tmp_blk = blk_dst.with_name(f".{blk_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    tmp_box = box_dst.with_name(f".{box_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    tmp_mbox = (
        mbox_dst.with_name(f".{mbox_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        if mbox_dst is not None
        else None
    )
    bfd = os.open(str(tmp_blk), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    xfd = os.open(str(tmp_box), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    mfd = os.open(str(tmp_mbox), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600) if tmp_mbox is not None else -1
    _enable_nocache(bfd)
    _enable_nocache(xfd)
    if mfd >= 0:
        _enable_nocache(mfd)
    moment_n_blocks = 0
    try:
        if arch.is_disk:
            n_blocks = int(arch._n_blocks)
            tail_n = int(arch._tail_n)
            sub = 2048
            for b0 in range(0, n_blocks, sub):
                b1 = min(b0 + sub, n_blocks)
                cnt = b1 - b0
                # Always read via pinned open FDs across base + delta (never reopen by path!)
                blk_plain, _ = arch._pread_blk_range_plain(b0, cnt)
                box_plain, _ = arch._pread_box_range_plain(b0, cnt)
                if dst_layer_cipher is not None:
                    blk_enc = dst_layer_cipher.encrypt_records("blk", b0, blk_plain, arch._blk_bytes)
                    box_enc = dst_layer_cipher.encrypt_records("box", b0, box_plain, arch._box_bytes)
                else:
                    blk_enc = blk_plain
                    box_enc = box_plain
                _pwrite_all(bfd, _pad_out(blk_enc, cnt), b0 * dst_blk_sz)
                _pwrite_all(xfd, box_enc, b0 * dst_box_sz)
            if has_mbox_export and mfd >= 0 and arch._moment_n_blocks > 0:
                moment_n_blocks = int(arch._moment_n_blocks)
                for b0 in range(0, moment_n_blocks, sub):
                    b1 = min(b0 + sub, moment_n_blocks)
                    cnt = b1 - b0
                    if arch._mbox_on_disk:
                        m_plain, _ = arch._pread_mbox_range_plain(b0, cnt)
                    else:
                        assert arch._moment_boxes is not None and arch._moment_pos_lo is not None and arch._moment_pos_hi is not None
                        mrec = np.empty((cnt,), dtype=arch._mbox_dtype)
                        mrec["mbox"] = arch._moment_boxes[b0:b1]
                        mrec["pos_lo"] = arch._moment_pos_lo[b0:b1]
                        mrec["pos_hi"] = arch._moment_pos_hi[b0:b1]
                        m_plain = mrec.tobytes()
                    m_enc = dst_layer_cipher.encrypt_records("mbox", b0, m_plain, arch._mbox_bytes) if dst_layer_cipher is not None else m_plain
                    _pwrite_all(mfd, m_enc, b0 * dst_mbox_sz)
            if tail_n > 0:
                arrays[f"{arr_prefix}_tk"] = np.array(arch._tail_k[:tail_n], copy=True)
                arrays[f"{arr_prefix}_tv"] = np.array(arch._tail_v[:tail_n], copy=True)
                arrays[f"{arr_prefix}_tks"] = np.array(arch._tail_ks[:tail_n], copy=True)
                arrays[f"{arr_prefix}_tvs"] = np.array(arch._tail_vs[:tail_n], copy=True)
                arrays[f"{arr_prefix}_tpos"] = np.array(arch._tail_pos[:tail_n], copy=True)
        else:
            if has_mbox_export:
                arch._ensure_ram_moment_boxes()
            n = int(arch.n_tok)
            n_blocks = n // B
            tail_n = n % B
            sub = 2048
            for b0 in range(0, n_blocks, sub):
                b1 = min(b0 + sub, n_blocks)
                cnt = b1 - b0
                t0, t1 = b0 * B, b1 * B
                k_s = arch._k[t0:t1].reshape(cnt, B, D)
                v_s = arch._v[t0:t1].reshape(cnt, B, D)
                ks_s = arch._ks[t0:t1].reshape(cnt, B)
                vs_s = arch._vs[t0:t1].reshape(cnt, B)
                pos_s = arch._pos[t0:t1].reshape(cnt, B)

                blks, boxes = arch._pack_blocks_and_boxes(k_s, v_s, ks_s, vs_s, pos_s)

                blk_raw = blks.tobytes()
                box_raw = boxes.tobytes()
                if dst_layer_cipher is not None:
                    blk_raw = dst_layer_cipher.encrypt_records("blk", b0, blk_raw, arch._blk_bytes)
                    box_raw = dst_layer_cipher.encrypt_records("box", b0, box_raw, arch._box_bytes)
                _pwrite_all(bfd, _pad_out(blk_raw, cnt), b0 * dst_blk_sz)
                _pwrite_all(xfd, box_raw, b0 * dst_box_sz)
            if has_mbox_export and mfd >= 0 and arch._moment_n_blocks > 0 and arch._moment_boxes is not None:
                moment_n_blocks = int(arch._moment_n_blocks)
                for b0 in range(0, moment_n_blocks, sub):
                    b1 = min(b0 + sub, moment_n_blocks)
                    cnt = b1 - b0
                    mrec = np.empty((cnt,), dtype=arch._mbox_dtype)
                    mrec["mbox"] = arch._moment_boxes[b0:b1]
                    mrec["pos_lo"] = arch._moment_pos_lo[b0:b1]
                    mrec["pos_hi"] = arch._moment_pos_hi[b0:b1]
                    m_raw = mrec.tobytes()
                    if dst_layer_cipher is not None:
                        m_raw = dst_layer_cipher.encrypt_records("mbox", b0, m_raw, arch._mbox_bytes)
                    _pwrite_all(mfd, m_raw, b0 * dst_mbox_sz)
            if tail_n > 0:
                n_fl = n_blocks * B
                arrays[f"{arr_prefix}_tk"] = np.array(arch._k[n_fl:n], copy=True)
                arrays[f"{arr_prefix}_tv"] = np.array(arch._v[n_fl:n], copy=True)
                arrays[f"{arr_prefix}_tks"] = np.array(arch._ks[n_fl:n], copy=True)
                arrays[f"{arr_prefix}_tvs"] = np.array(arch._vs[n_fl:n], copy=True)
                arrays[f"{arr_prefix}_tpos"] = np.array(arch._pos[n_fl:n], copy=True)
        os.fsync(bfd)
        os.fsync(xfd)
        if mfd >= 0:
            os.fsync(mfd)
        os.close(bfd)
        os.close(xfd)
        if mfd >= 0:
            os.close(mfd)
        bfd = -1
        xfd = -1
        mfd = -1
        os.replace(tmp_blk, blk_dst)
        os.replace(tmp_box, box_dst)
        if tmp_mbox is not None and mbox_dst is not None:
            os.replace(tmp_mbox, mbox_dst)
        _fsync_dir(blk_dst.parent)
    except Exception:
        if bfd >= 0:
            os.close(bfd)
        if xfd >= 0:
            os.close(xfd)
        if mfd >= 0:
            os.close(mfd)
        tmp_blk.unlink(missing_ok=True)
        tmp_box.unlink(missing_ok=True)
        if tmp_mbox is not None:
            tmp_mbox.unlink(missing_ok=True)
        raise

    has_uo = (not arch._sorted) and (arch._uo_pos is not None) and (arch._uo_row is not None) and (arch._uo_n > 0)
    if has_uo:
        arrays[f"{arr_prefix}_uo_pos"] = np.array(arch._uo_pos[: arch._uo_n], copy=True)
        arrays[f"{arr_prefix}_uo_row"] = np.array(arch._uo_row[: arch._uo_n], copy=True)
    if arch._wht_mu_k is not None and arch._wht_mu_v is not None:
        arrays[f"{arr_prefix}_wht_mu_k"] = arch._wht_mu_k.astype(np.float32).copy()
        arrays[f"{arr_prefix}_wht_mu_v"] = arch._wht_mu_v.astype(np.float32).copy()
    if arch._m_mu_k is not None and arch._m_mu_v is not None:
        arrays[f"{arr_prefix}_m_mu_k"] = arch._m_mu_k.astype(np.float32).copy()
        arrays[f"{arr_prefix}_m_mu_v"] = arch._m_mu_v.astype(np.float32).copy()

    gmeta: dict[str, Any] = {
        "d_h": D,
        "page_size": arch.page_size,
        "box_block_size": B,
        "box_top_blocks": arch.box_top_blocks,
        "sector_align": sector_align,
        "cold_quant": str(getattr(arch, "cold_quant", "int8")),
        "enable_moment_residual": bool(getattr(arch, "enable_moment_residual", False)),
        "moment_n_blocks": int(moment_n_blocks),
        "n_tok": int(arch.n_tok),
        "n_blocks": n_blocks,
        "tail_n": tail_n,
        "sorted": bool(arch._sorted),
        "last_pos": int(arch._last_pos),
        "has_uo": has_uo,
        "uo_sorted_dirty": bool(arch._uo_sorted_dirty),
        "blk_file": blk_rel,
        "box_file": box_rel,
    }
    if mbox_rel is not None:
        gmeta["mbox_file"] = mbox_rel
    if dst_layer_cipher is not None:
        gmeta["cipher_layer_id"] = int(dst_layer_cipher.layer_idx)
        gmeta["crypto_state"] = dst_layer_cipher.export_state()
    return gmeta


def save_gqa_session(
    caches: Sequence[Any],
    session_dir: Union[str, Path],
    *,
    model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
) -> Path:
    """Atomically persist a HorizonKV GQA or Hybrid GQA+DeltaNet (Qwen3.5/Llama/Qwen2/Qwen3) session.

    Writes all files into a fresh immutable `gen_<id>/` subdirectory on replacement saves,
    streams NVMe cold archives from pinned open FDs, supports AES-256-GCM AEAD encryption,
    and preserves non-HorizonKV hybrid layers (`ArraysCache`, `KVCache`, `RotatingKVCache`)
    losslessly for zero-prefill cold resume.
    """
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    gqa_layers = [c for c in caches if isinstance(c, HorizonGQACache)]
    if not gqa_layers:
        raise ValueError("No HorizonGQACache layers found in caches.")
    for c_chk in gqa_layers:
        if getattr(c_chk, "_io_error", None) or (
            getattr(c_chk, "_session_health", None) and c_chk._session_health[0]
        ):
            raise RuntimeError(
                "Refusing to save GQA session poisoned by an earlier I/O error: "
                f"{getattr(c_chk, '_io_error', None) or c_chk._session_health[0]}"
            )
    offsets = {int(c.offset) for c in gqa_layers}
    if len(offsets) > 1:
        raise ValueError(f"Refusing to save GQA session with skewed layer offsets: {sorted(offsets)}")

    any_enc = any(c.encrypt_l4 for c in gqa_layers)
    save_cipher: Optional[Any] = None
    owns_cipher = False
    if encryption_key is not None:
        from horizonkv.crypto import L4SessionCipher

        save_cipher = L4SessionCipher(master_key=encryption_key, ephemeral=False)
        owns_cipher = True
    elif any_enc:
        first_sc = None
        for c in gqa_layers:
            for a in getattr(c.layer_state, "l4_archives", ()):
                if a is not None and getattr(a, "_session_cipher", None) is not None:
                    first_sc = a._session_cipher
                    break
            if first_sc is not None:
                break
        if first_sc is None:
            raise RuntimeError("Encrypted GQA L4 session has already been closed / crypto-shredded.")
        if first_sc.ephemeral:
            raise ValueError(
                "Refusing to persist an ephemeral-key encrypted GQA L4 session without an explicit "
                "persistent `encryption_key`."
            )
        save_cipher = first_sc.spawn_resalted()
        owns_cipher = True

    meta_path = sdir / "meta.json"
    replacing = meta_path.exists()
    prev_root_files: list[str] = []
    if replacing:
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(prev_meta, dict):
                hf = prev_meta.get("hot_state_file")
                if isinstance(hf, str) and hf and not hf.startswith("gen_"):
                    prev_root_files.append(hf)
                for plm in prev_meta.get("layers", []):
                    if not isinstance(plm, dict):
                        continue
                    for gm in plm.get("l4_groups", []):
                        if not isinstance(gm, dict):
                            continue
                        for fk in ("blk_file", "box_file", "mbox_file"):
                            fv_p = gm.get(fk)
                            if isinstance(fv_p, str) and fv_p and not fv_p.startswith("gen_"):
                                prev_root_files.append(fv_p)
        except Exception:
            prev_root_files = []
    gen_prefix = f"gen_{uuid.uuid4().hex[:8]}" if replacing else None
    committed = False
    try:
        arrays: dict[str, np.ndarray] = {}
        encodings: dict[str, str] = {}
        layer_metas: list[dict[str, Any]] = []
        keep_rel_paths: list[str] = []

        def _put_mx(key: str, arr: mx.array) -> None:
            np_arr, enc = _mx_to_lossless_np(arr)
            arrays[key] = np_arr
            encodings[key] = enc

        for li, c in enumerate(caches):
            if isinstance(c, HorizonGQACache):
                st = c.layer_state
                l_prefix = f"L{li:03d}"
                _put_mx(f"{l_prefix}_sink_k", st.sink_k)
                _put_mx(f"{l_prefix}_sink_v", st.sink_v)
                _put_mx(f"{l_prefix}_ring_k", st.ring_k)
                _put_mx(f"{l_prefix}_ring_v", st.ring_v)
                _put_mx(f"{l_prefix}_ring_pos", st.ring_pos)
                _put_mx(f"{l_prefix}_ring_ep", st.ring_ep)
                _put_mx(f"{l_prefix}_ring_hh", st.ring_hh)
                _put_mx(f"{l_prefix}_bank_raw_k", st._bank_raw_k)
                if st._inv_freq is not None:
                    _put_mx(f"{l_prefix}_inv_freq", st._inv_freq)
                if st.prev_exit_k is not None:
                    _put_mx(f"{l_prefix}_prev_exit_k", st.prev_exit_k)
                if st.prev_k_norm is not None:
                    _put_mx(f"{l_prefix}_prev_k_norm", st.prev_k_norm)
                if st.prev_nov is not None:
                    _put_mx(f"{l_prefix}_prev_nov", st.prev_nov)
                if st.prev_inn is not None:
                    _put_mx(f"{l_prefix}_prev_inn", st.prev_inn)
                has_l4_cache = st._l4_cache is not None
                if has_l4_cache and st._l4_cache is not None:
                    for ci, carr in enumerate(st._l4_cache):
                        _put_mx(f"{l_prefix}_l4c_{ci}", carr)
                has_l4_res = (
                    st._l4_res_k is not None
                    and st._l4_res_v is not None
                    and st._l4_res_log_neff is not None
                )
                if has_l4_res:
                    _put_mx(f"{l_prefix}_l4_res_k", st._l4_res_k)
                    _put_mx(f"{l_prefix}_l4_res_v", st._l4_res_v)
                    _put_mx(f"{l_prefix}_l4_res_log_neff", st._l4_res_log_neff)

                for g in range(c.n_kv):
                    _put_mx(f"{l_prefix}_ep_k_{g}", st.ep_k[g])
                    _put_mx(f"{l_prefix}_ep_v_{g}", st.ep_v[g])
                    if st.ep_ks[g] is not None:
                        _put_mx(f"{l_prefix}_ep_ks_{g}", st.ep_ks[g])
                    if st.ep_vs[g] is not None:
                        _put_mx(f"{l_prefix}_ep_vs_{g}", st.ep_vs[g])
                    _put_mx(f"{l_prefix}_ep_pos_{g}", st.ep_pos[g])
                    _put_mx(f"{l_prefix}_ep_score_{g}", st.ep_score[g])
                    _put_mx(f"{l_prefix}_hh_k_{g}", st.hh_k[g])
                    _put_mx(f"{l_prefix}_hh_v_{g}", st.hh_v[g])
                    if st.hh_ks[g] is not None:
                        _put_mx(f"{l_prefix}_hh_ks_{g}", st.hh_ks[g])
                    if st.hh_vs[g] is not None:
                        _put_mx(f"{l_prefix}_hh_vs_{g}", st.hh_vs[g])
                    _put_mx(f"{l_prefix}_hh_pos_{g}", st.hh_pos[g])
                    _put_mx(f"{l_prefix}_hh_score_{g}", st.hh_score[g])

                group_metas: list[Optional[dict[str, Any]]] = []
                for g, arch in enumerate(st.l4_archives):
                    if arch is None:
                        group_metas.append(None)
                        continue
                    cid = li * 256 + g
                    dst_lc = save_cipher.for_layer(cid) if save_cipher is not None else None
                    rel_stem = (
                        f"{gen_prefix}/L{li:03d}_g{g:02d}" if gen_prefix else f"L{li:03d}_g{g:02d}"
                    )
                    gmeta = _export_group_l4_archive(
                        arch,
                        sdir,
                        rel_stem,
                        dst_layer_cipher=dst_lc,
                        arrays=arrays,
                        arr_prefix=f"{l_prefix}_g{g:02d}",
                    )
                    group_metas.append(gmeta)
                    for fk in ("blk_file", "box_file", "mbox_file"):
                        if isinstance(gmeta.get(fk), str):
                            keep_rel_paths.append(gmeta[fk])

                l4_cfg = c.cfg.l4_cfg
                layer_metas.append(
                    {
                        "type": "hkv_gqa",
                        "layer_idx": li,
                        "n_q": c.n_q,
                        "n_kv": c.n_kv,
                        "head_dim": c.head_dim,
                        "hot_window": int(st.W),
                        "sink": int(st.SINK),
                        "k_ep": list(st.K_ep_g),
                        "k_hh": list(st.K_hh_g),
                        "l4_mask": [a is not None for a in st.l4_archives],
                        "refresh_interval": int(l4_cfg.refresh_interval if l4_cfg is not None else 16),
                        "top_tokens": int(l4_cfg.top_tokens if l4_cfg is not None else 256),
                        "k_per_query": int(l4_cfg.k_per_query if l4_cfg is not None else 32),
                        "expand_lo": int(l4_cfg.expand_lo if l4_cfg is not None else -1),
                        "expand_hi": int(l4_cfg.expand_hi if l4_cfg is not None else 4),
                        "box_block_size": int(l4_cfg.box_block_size if l4_cfg is not None else 16),
                        "box_top_blocks": int(l4_cfg.box_top_blocks if l4_cfg is not None else 48),
                        "sector_align": bool(getattr(c, "sector_align", False)),
                        "cold_quant": str(getattr(l4_cfg, "cold_quant", "int8") if l4_cfg is not None else "int8"),
                        "value_residual": bool(getattr(l4_cfg, "value_residual", False) if l4_cfg is not None else False),
                        "state_dtype": _DTYPE_TO_NAME.get(st.sdtype, "bfloat16"),
                        "offset": int(st.t),
                        "n_sink": int(st.n_sink),
                        "has_l4_cache": has_l4_cache,
                        "l4_cache_len": len(st._l4_cache) if (has_l4_cache and st._l4_cache is not None) else 0,
                        "l4_cache_age": int(st._l4_cache_age),
                        "l4_cache_pos_sets": [sorted(ps) for ps in st._l4_cache_pos_sets],
                        "has_l4_res": has_l4_res,
                        "l4_groups": group_metas,
                    }
                )
            elif hasattr(c, "cache") and isinstance(c.cache, list):
                # ArraysCache (e.g. Qwen3.5 GatedDeltaNet recurrent conv + state)
                slot_present: list[bool] = []
                for si, arr in enumerate(c.cache):
                    if arr is not None:
                        _put_mx(f"L{li:03d}_arr_{si}", arr)
                        slot_present.append(True)
                    else:
                        slot_present.append(False)
                has_lp = getattr(c, "left_padding", None) is not None
                if has_lp:
                    _put_mx(f"L{li:03d}_arr_lp", c.left_padding)
                has_len = getattr(c, "lengths", None) is not None
                if has_len:
                    _put_mx(f"L{li:03d}_arr_len", c.lengths)
                layer_metas.append(
                    {
                        "type": "arrays_cache",
                        "layer_idx": li,
                        "size": len(c.cache),
                        "slot_present": slot_present,
                        "has_left_padding": has_lp,
                        "has_lengths": has_len,
                    }
                )
            elif hasattr(c, "keys") and hasattr(c, "values"):
                # Standard KVCache or RotatingKVCache (e.g. Gemma3 sliding layers)
                has_kv = c.keys is not None and c.values is not None
                if has_kv:
                    _put_mx(f"L{li:03d}_kv_k", c.keys)
                    _put_mx(f"L{li:03d}_kv_v", c.values)
                is_rot = hasattr(c, "max_size")
                layer_metas.append(
                    {
                        "type": "rotating_kv_cache" if is_rot else "kv_cache",
                        "layer_idx": li,
                        "offset": int(getattr(c, "offset", 0)),
                        "has_kv": has_kv,
                        "max_size": int(getattr(c, "max_size", 0)) if is_rot else None,
                        "keep": int(getattr(c, "keep", 0)) if is_rot else None,
                        "idx": int(getattr(c, "_idx", 0)) if is_rot else None,
                    }
                )
            else:
                layer_metas.append({"type": "empty", "layer_idx": li})

        # Serialize all hot arrays into a single atomic NPZ (plaintext or AES-256-GCM encrypted)
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        npz_bytes = buf.getvalue()

        hot_save_id: Optional[str] = None
        hot_sha256: Optional[str] = None
        if save_cipher is not None:
            hot_save_id = os.urandom(16).hex()
            enc_blob = save_cipher.encrypt_blob("hot_state", npz_bytes, context=hot_save_id.encode("ascii"))
            hot_sha256 = hashlib.sha256(enc_blob).hexdigest()
            hot_rel = f"{gen_prefix}/hot_state.npz.enc" if gen_prefix else "hot_state.npz.enc"
            _atomic_write_bytes(sdir / hot_rel, enc_blob)
        else:
            hot_rel = f"{gen_prefix}/hot_state.npz" if gen_prefix else "hot_state.npz"
            _atomic_write_bytes(sdir / hot_rel, npz_bytes)

        meta: dict[str, Any] = {
            "format_version": 1,
            "family": "gqa",
            "num_layers": len(caches),
            "offset": int(gqa_layers[0].offset),
            "hot_state_file": hot_rel,
            "encodings": encodings,
            "layers": layer_metas,
        }
        if model_fingerprint is not None:
            from horizonkv.handoff import normalize_model_fingerprint

            norm_fp = normalize_model_fingerprint(model_fingerprint)
            meta["model_fingerprint"] = norm_fp
            meta["model_hash"] = norm_fp["sha256"]
        if hot_save_id is not None:
            meta["hot_state_save_id"] = hot_save_id
        if hot_sha256 is not None:
            meta["hot_state_sha256"] = hot_sha256
        if save_cipher is not None:
            enc_meta = save_cipher.make_metadata()
            meta["encryption"] = enc_meta
            enc_meta["manifest_mac_hex"] = save_cipher.sign_manifest(_canonical_gqa_manifest_bytes(meta))

        _atomic_write_bytes(meta_path, json.dumps(meta, indent=2).encode("utf-8"))
        committed = True
        keep_rel_paths.append(hot_rel)
        reclaim_superseded_generations(
            sdir,
            active_gen=gen_prefix or "",
            prev_root_files=prev_root_files,
            keep_rel_paths=keep_rel_paths,
        )
        return sdir
    except Exception:
        if (not committed) and gen_prefix is not None:
            shutil.rmtree(sdir / gen_prefix, ignore_errors=True)
        raise
    finally:
        if owns_cipher and save_cipher is not None:
            save_cipher.release()


def load_gqa_session(
    session_dir: Union[str, Path],
    refresh_interval: Optional[int] = None,
    *,
    expected_model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    require_encryption: bool = False,
) -> list[Any]:
    """Cold-resume a persisted HorizonKV GQA or Hybrid Qwen3.5 session in milliseconds (zero re-prefill).

    Opens persisted `.blk`/`.box` files READ-ONLY so the saved checkpoint remains immutable;
    any subsequent appends route automatically to isolated temporary delta files.
    """
    sdir = Path(session_dir)
    meta_path = sdir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No meta.json found in {sdir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fv = meta.get("format_version")
    if type(fv) is not int or fv != 1:
        raise ValueError(
            f"Unsupported GQA session format_version={fv!r} (expected 1) in {sdir}"
        )
    if meta.get("family") != "gqa":
        raise ValueError(f"Expected family='gqa' in {sdir}, got {meta.get('family')!r}")
    from horizonkv.handoff import require_session_model_fingerprint

    require_session_model_fingerprint(meta, sdir, expected_model_fingerprint)

    enc_meta = meta.get("encryption")
    sc: Optional[Any] = None
    if enc_meta is not None:
        from horizonkv.crypto import L4IntegrityError, L4SessionCipher

        if encryption_key is None:
            raise L4IntegrityError(
                f"GQA session in {sdir} is AES-256-GCM encrypted; pass `encryption_key=...` to load_session()."
            )
        sc = L4SessionCipher.from_metadata(enc_meta, encryption_key)
    elif encryption_key is not None or require_encryption:
        from horizonkv.crypto import L4IntegrityError

        raise L4IntegrityError(
            f"GQA session in {sdir} is unencrypted, refusing downgrade "
            "(encryption_key supplied or require_encryption=True)."
        )

    caches: list[Any] = []
    loaded_gen = extract_generation_name([str(meta.get("hot_state_file", ""))])
    gen_pin: Optional[SessionGenerationPin] = SessionGenerationPin(sdir, loaded_gen)
    shared_health: list[Optional[str]] = [None]
    try:
        if sc is not None:
            sc.verify_manifest(_canonical_gqa_manifest_bytes(meta), enc_meta.get("manifest_mac_hex", ""))

        hot_path = _resolve_session_relpath(sdir, str(meta["hot_state_file"]))
        raw_hot = hot_path.read_bytes()
        if sc is not None:
            from horizonkv.crypto import L4IntegrityError

            exp_sha = meta.get("hot_state_sha256")
            if exp_sha is not None:
                actual_sha = hashlib.sha256(raw_hot).hexdigest()
                if not hmac.compare_digest(actual_sha, str(exp_sha)):
                    raise L4IntegrityError("GQA hot-state SHA-256 mismatch (possible tampering).")
            ctx = str(meta.get("hot_state_save_id", "")).encode("ascii")
            raw_hot = sc.decrypt_blob("hot_state", raw_hot, context=ctx)

        npz = np.load(io.BytesIO(raw_hot), allow_pickle=False)
        encodings: dict[str, str] = dict(meta.get("encodings", {}))

        def _get_mx(key: str) -> mx.array:
            return _lossless_np_to_mx(npz[key], encodings.get(key, "float32"))

        layer_metas = meta.get("layers", [])
        gqa_offsets = {int(lm["offset"]) for lm in layer_metas if lm.get("type") == "hkv_gqa"}
        if len(gqa_offsets) > 1:
            raise ValueError(
                f"Refusing to load inconsistent GQA session in {sdir}: layer offsets disagree ({sorted(gqa_offsets)})."
            )

        for lm in layer_metas:
            ltype = lm.get("type")
            li = int(lm["layer_idx"])
            if ltype == "hkv_gqa":
                l_prefix = f"L{li:03d}"
                eff_ri = int(lm["refresh_interval"]) if refresh_interval is None else max(1, int(refresh_interval))
                sdtype = _NAME_TO_DTYPE.get(str(lm.get("state_dtype", "bfloat16")), mx.bfloat16)
                inv_freq = _get_mx(f"{l_prefix}_inv_freq") if f"{l_prefix}_inv_freq" in npz else None
                c = HorizonGQACache(
                    n_q=int(lm["n_q"]),
                    n_kv=int(lm["n_kv"]),
                    head_dim=int(lm["head_dim"]),
                    layer_idx=li,
                    hot_window=int(lm["hot_window"]),
                    sink=int(lm["sink"]),
                    k_ep=lm["k_ep"],
                    k_hh=lm["k_hh"],
                    l4_mask=[False] * int(lm["n_kv"]),  # Attach read-only L4 archives directly below!
                    disk_dir=None,
                    refresh_interval=eff_ri,
                    top_tokens=int(lm["top_tokens"]),
                    k_per_query=int(lm["k_per_query"]),
                    expand_lo=int(lm["expand_lo"]),
                    expand_hi=int(lm["expand_hi"]),
                    box_block_size=int(lm["box_block_size"]),
                    box_top_blocks=int(lm["box_top_blocks"]),
                    sector_align=bool(lm.get("sector_align", False)),
                    value_residual=bool(lm.get("value_residual", False)),
                    cold_quant=str(lm.get("cold_quant", "int8")),
                    inv_freq=inv_freq,
                    state_dtype=sdtype,
                )
                c._gen_pin = gen_pin.retain()
                c._session_health = shared_health
                st = c.layer_state
                st.sink_k = _get_mx(f"{l_prefix}_sink_k")
                st.sink_v = _get_mx(f"{l_prefix}_sink_v")
                st.ring_k = _get_mx(f"{l_prefix}_ring_k")
                st.ring_v = _get_mx(f"{l_prefix}_ring_v")
                st.ring_pos = _get_mx(f"{l_prefix}_ring_pos")
                st.ring_ep = _get_mx(f"{l_prefix}_ring_ep")
                st.ring_hh = _get_mx(f"{l_prefix}_ring_hh")
                st._bank_raw_k = _get_mx(f"{l_prefix}_bank_raw_k")
                if f"{l_prefix}_prev_exit_k" in npz:
                    st.prev_exit_k = _get_mx(f"{l_prefix}_prev_exit_k")
                if f"{l_prefix}_prev_k_norm" in npz:
                    st.prev_k_norm = _get_mx(f"{l_prefix}_prev_k_norm")
                if f"{l_prefix}_prev_nov" in npz:
                    st.prev_nov = _get_mx(f"{l_prefix}_prev_nov")
                if f"{l_prefix}_prev_inn" in npz:
                    st.prev_inn = _get_mx(f"{l_prefix}_prev_inn")
                if bool(lm.get("has_l4_cache", False)) and int(lm.get("l4_cache_len", 0)) > 0:
                    st._l4_cache = tuple(
                        _get_mx(f"{l_prefix}_l4c_{ci}") for ci in range(int(lm["l4_cache_len"]))
                    )
                    st._l4_cache_age = int(lm.get("l4_cache_age", 0))
                    raw_ps = lm.get("l4_cache_pos_sets")
                    if isinstance(raw_ps, list) and len(raw_ps) == c.n_kv:
                        st._l4_cache_pos_sets = [set(int(x) for x in ps) for ps in raw_ps]
                if (
                    bool(lm.get("has_l4_res", False))
                    and f"{l_prefix}_l4_res_k" in npz
                    and f"{l_prefix}_l4_res_v" in npz
                    and f"{l_prefix}_l4_res_log_neff" in npz
                ):
                    st._l4_res_k = _get_mx(f"{l_prefix}_l4_res_k")
                    st._l4_res_v = _get_mx(f"{l_prefix}_l4_res_v")
                    st._l4_res_log_neff = _get_mx(f"{l_prefix}_l4_res_log_neff")
                st.t = int(lm["offset"])
                st.n_sink = int(lm["n_sink"])
                for g in range(c.n_kv):
                    st.ep_k[g] = _get_mx(f"{l_prefix}_ep_k_{g}")
                    st.ep_v[g] = _get_mx(f"{l_prefix}_ep_v_{g}")
                    if f"{l_prefix}_ep_ks_{g}" in npz:
                        st.ep_ks[g] = _get_mx(f"{l_prefix}_ep_ks_{g}")
                    if f"{l_prefix}_ep_vs_{g}" in npz:
                        st.ep_vs[g] = _get_mx(f"{l_prefix}_ep_vs_{g}")
                    st.ep_pos[g] = _get_mx(f"{l_prefix}_ep_pos_{g}")
                    st.ep_score[g] = _get_mx(f"{l_prefix}_ep_score_{g}")
                    st.hh_k[g] = _get_mx(f"{l_prefix}_hh_k_{g}")
                    st.hh_v[g] = _get_mx(f"{l_prefix}_hh_v_{g}")
                    if f"{l_prefix}_hh_ks_{g}" in npz:
                        st.hh_ks[g] = _get_mx(f"{l_prefix}_hh_ks_{g}")
                    if f"{l_prefix}_hh_vs_{g}" in npz:
                        st.hh_vs[g] = _get_mx(f"{l_prefix}_hh_vs_{g}")
                    st.hh_pos[g] = _get_mx(f"{l_prefix}_hh_pos_{g}")
                    st.hh_score[g] = _get_mx(f"{l_prefix}_hh_score_{g}")

                # Open per-group L4 archives READ-ONLY with private delta overlay support
                st.l4_archives = []
                for g, gmeta in enumerate(lm.get("l4_groups", [])):
                    if gmeta is None:
                        st.l4_archives.append(None)
                        continue
                    blk_file = _resolve_session_relpath(sdir, str(gmeta["blk_file"]))
                    box_file = _resolve_session_relpath(sdir, str(gmeta["box_file"]))
                    mbox_file = (
                        _resolve_session_relpath(sdir, str(gmeta["mbox_file"]))
                        if gmeta.get("mbox_file")
                        else None
                    )
                    cid = int(gmeta.get("cipher_layer_id", li * 256 + g))
                    lc = sc.for_layer(cid) if sc is not None else None
                    arch = GroupL4Archive(
                        d_h=int(gmeta["d_h"]),
                        page_size=int(gmeta["page_size"]),
                        disk_path=blk_file.with_suffix(""),
                        box_block_size=int(gmeta["box_block_size"]),
                        box_top_blocks=int(gmeta["box_top_blocks"]),
                        unlink_on_close=False,
                        sector_align=bool(gmeta.get("sector_align", False)),
                        enable_moment_residual=bool(gmeta.get("enable_moment_residual", False)),
                        cold_quant=str(gmeta.get("cold_quant", "int8")),
                        _session_cipher=sc,
                        _layer_cipher=lc,
                        cipher_layer_id=cid,
                        _open_existing=True,
                    )
                    if arch._layer_cipher is not None and gmeta.get("crypto_state"):
                        arch._layer_cipher.restore_state(gmeta["crypto_state"])
                    n_blocks = int(gmeta["n_blocks"])
                    moment_n_blocks = int(gmeta.get("moment_n_blocks", 0))
                    if n_blocks > 0:
                        exp_blk = n_blocks * arch._disk_blk_bytes
                        exp_box = n_blocks * arch._disk_box_bytes
                        if (not blk_file.exists()) or (not box_file.exists()) or blk_file.stat().st_size < exp_blk or box_file.stat().st_size < exp_box:
                            arch.close()
                            msg = f"Missing or truncated GQA L4 files: {blk_file} / {box_file}"
                            if sc is not None:
                                from horizonkv.crypto import L4IntegrityError

                                raise L4IntegrityError(msg)
                            raise ValueError(msg)
                    if moment_n_blocks > 0 and arch._mbox_on_disk and arch._disk_mbox_bytes > 0:
                        exp_mbox = moment_n_blocks * arch._disk_mbox_bytes
                        if (mbox_file is None) or (not mbox_file.exists()) or mbox_file.stat().st_size < exp_mbox:
                            arch.close()
                            msg = f"Missing or truncated GQA L4 mbox file: {mbox_file}"
                            if sc is not None:
                                from horizonkv.crypto import L4IntegrityError

                                raise L4IntegrityError(msg)
                            raise ValueError(msg)
                    arch._open_disk_files(
                        blk_file.with_suffix(""),
                        truncate=False,
                        readonly=True,
                        blk_file=blk_file,
                        box_file=box_file,
                        mbox_file=mbox_file,
                    )
                    arch._n_blocks = n_blocks
                    arch._base_n_blocks = n_blocks
                    arch._moment_n_blocks = moment_n_blocks
                    arch._base_moment_n_blocks = moment_n_blocks
                    arch._tail_n = int(gmeta["tail_n"])
                    arch.n_tok = int(gmeta["n_tok"])
                    arch._sorted = bool(gmeta.get("sorted", True))
                    arch._last_pos = int(gmeta.get("last_pos", -1))
                    ap = f"{l_prefix}_g{g:02d}"
                    if f"{ap}_wht_mu_k" in npz and f"{ap}_wht_mu_v" in npz:
                        arch._wht_mu_k = np.array(npz[f"{ap}_wht_mu_k"], dtype=np.float32)
                        arch._wht_mu_v = np.array(npz[f"{ap}_wht_mu_v"], dtype=np.float32)
                    if f"{ap}_m_mu_k" in npz and f"{ap}_m_mu_v" in npz:
                        arch._m_mu_k = np.array(npz[f"{ap}_m_mu_k"], dtype=np.float32)
                        arch._m_mu_v = np.array(npz[f"{ap}_m_mu_v"], dtype=np.float32)
                    if arch._tail_n > 0:
                        tn = arch._tail_n
                        arch._tail_k[:tn] = npz[f"{ap}_tk"]
                        arch._tail_v[:tn] = npz[f"{ap}_tv"]
                        arch._tail_ks[:tn] = npz[f"{ap}_tks"]
                        arch._tail_vs[:tn] = npz[f"{ap}_tvs"]
                        arch._tail_pos[:tn] = npz[f"{ap}_tpos"]
                    if bool(gmeta.get("has_uo", False)) and f"{ap}_uo_pos" in npz:
                        uo_p = npz[f"{ap}_uo_pos"]
                        uo_r = npz[f"{ap}_uo_row"]
                        arch._ensure_uo_cap(int(uo_p.size))
                        arch._uo_pos[: uo_p.size] = uo_p
                        arch._uo_row[: uo_r.size] = uo_r
                        arch._uo_n = int(uo_p.size)
                        arch._uo_sorted_dirty = bool(gmeta.get("uo_sorted_dirty", False))
                    st.l4_archives.append(arch)
                st.has_l4 = any(a is not None for a in st.l4_archives)
                if st.has_l4 and st.cfg.l4_cfg is not None:
                    st.cfg.l4_cfg.enabled = True
                    st.cfg.l4_cfg.refresh_interval = eff_ri
                st._l2_dirty = True
                caches.append(c)
            elif ltype == "arrays_cache":
                from mlx_lm.models.cache import ArraysCache

                ac = ArraysCache(int(lm["size"]))
                for si, present in enumerate(lm.get("slot_present", [])):
                    if present:
                        ac.cache[si] = _get_mx(f"L{li:03d}_arr_{si}")
                if lm.get("has_left_padding") and f"L{li:03d}_arr_lp" in npz:
                    ac.left_padding = _get_mx(f"L{li:03d}_arr_lp")
                if lm.get("has_lengths") and f"L{li:03d}_arr_len" in npz:
                    ac.lengths = _get_mx(f"L{li:03d}_arr_len")
                caches.append(ac)
            elif ltype == "rotating_kv_cache":
                from mlx_lm.models.cache import RotatingKVCache

                rc = RotatingKVCache(max_size=int(lm["max_size"]), keep=int(lm.get("keep") or 0))
                if lm.get("has_kv"):
                    rc.keys = _get_mx(f"L{li:03d}_kv_k")
                    rc.values = _get_mx(f"L{li:03d}_kv_v")
                rc.offset = int(lm.get("offset", 0))
                rc._idx = int(lm.get("idx", 0))
                caches.append(rc)
            elif ltype == "kv_cache":
                from mlx_lm.models.cache import KVCache

                kc = KVCache()
                if lm.get("has_kv"):
                    kc.keys = _get_mx(f"L{li:03d}_kv_k")
                    kc.values = _get_mx(f"L{li:03d}_kv_v")
                kc.offset = int(lm.get("offset", 0))
                caches.append(kc)
            else:
                from mlx_lm.models.cache import KVCache

                caches.append(KVCache())
        return caches
    except Exception:
        for c in caches:
            if hasattr(c, "close") and callable(c.close):
                try:
                    c.close()
                except Exception:
                    pass
        raise
    finally:
        if gen_pin is not None:
            gen_pin.release()
        if sc is not None:
            sc.release()


__all__ = [
    "HorizonGQACache",
    "HorizonGQAAttention",
    "infer_gqa_dims",
    "is_standard_gqa_attention",
    "is_qwen3_5_gated_gqa_attention",
    "is_supported_gqa_attention",
    "extract_layer_inv_freq",
    "prefill_gqa_layerwise_l4",
    "save_gqa_session",
    "load_gqa_session",
]
