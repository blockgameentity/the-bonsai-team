#!/usr/bin/env python3
"""Full PyTorch DSpine LoRA trainer for Ternary-Bonsai-2.5-27B-Uncensored.

Implements the exact DSpine architecture from Tencent/DSpine and NInfer-all
(src/models/dspine/drafter.cpp + src/ops/dspine/dspine_kernels.cu):
  - Context fusion: RMSNorm(fc(tapped_5_layers), hidden_norm) -> shared K/V per layer
  - 5-layer Qwen3 sliding-window causal block transformer (block_size=16)
  - DSpine serial selected-prefix code bridge across all 5 layers
  - Frozen target token_embd (CPU) + frozen target lm_head (GPU BF16) from Bonsai GGUF
  - LoRA (rank=16, alpha=32) on fc, all 5 layers (Q/K/V/O + gate/up/down),
    and code-bridge read/write/gate/predecessor_gate/prev projections
  - Wayfire-safe VRAM watchdog (aborts if free GPU memory < min_free_mib)
  - Clean LoRA merge back into HF safetensors for direct NInfer-all dspine_q8 conversion
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
NINFER_ALL = Path("/home/desu/proj/ninfer-all")
if str(NINFER_ALL) not in sys.path:
    sys.path.insert(0, str(NINFER_ALL))


# ---------------------------------------------------------------------------
# Hardware safety: VRAM watchdog
# ---------------------------------------------------------------------------
def get_free_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 99999


def check_vram_guard(min_free_mib: int, label: str = "") -> int:
    free = get_free_vram_mib()
    if free < min_free_mib:
        raise RuntimeError(
            f"VRAM watchdog triggered ({label}): free={free} MiB < min_free={min_free_mib} MiB"
        )
    return free


# ---------------------------------------------------------------------------
# Load cached BF16 target hidden-state taps dumped by ninfer-serve
# ---------------------------------------------------------------------------
def load_tap_sequences(tap_dir: Path, min_len: int = 48) -> list[dict[str, torch.Tensor]]:
    """Reconstruct complete sequences from chunk_NNNNNN.bin files."""
    chunks = sorted(tap_dir.glob("chunk_*.bin"))
    if not chunks:
        raise FileNotFoundError(f"No chunk_*.bin files found in {tap_dir}")

    seqs: list[dict[str, Any]] = []
    cur_toks: list[np.ndarray] = []
    cur_feats: list[np.ndarray] = []
    cur_pos_end = -1

    def flush() -> None:
        if not cur_toks:
            return
        toks = np.concatenate(cur_toks, axis=0)
        feats = np.concatenate(cur_feats, axis=0)
        if len(toks) >= min_len:
            seqs.append(
                {
                    "tokens": torch.from_numpy(toks.astype(np.int64)),
                    "features_u16": torch.from_numpy(feats),  # [T, 25600] uint16 (raw bf16)
                }
            )

    for p in chunks:
        raw = p.read_bytes()
        magic, width, feat_dim, _ = struct.unpack_from("<4i", raw, 0)
        if magic != 0x44535054:
            raise ValueError(f"Bad magic in {p}: {hex(magic)}")
        off = 16
        toks = np.frombuffer(raw, dtype=np.int32, count=width, offset=off).copy()
        off += width * 4
        pos = np.frombuffer(raw, dtype=np.int32, count=width, offset=off).copy()
        off += width * 4
        feats = (
            np.frombuffer(raw, dtype=np.uint16, count=width * feat_dim, offset=off)
            .reshape(width, feat_dim)
            .copy()
        )
        # New sequence starts when pos[0] == 0 or non-contiguous
        if pos[0] == 0 or pos[0] != cur_pos_end:
            flush()
            cur_toks = [toks]
            cur_feats = [feats]
        else:
            cur_toks.append(toks)
            cur_feats.append(feats)
        cur_pos_end = int(pos[-1]) + 1

    flush()
    return seqs


# ---------------------------------------------------------------------------
# Dequantize frozen target token_embd & output (lm_head) from Bonsai PQ2_0 GGUF
# ---------------------------------------------------------------------------
def build_hadamard_matrix(block_size: int = 1024) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    steps = int(round(math.log2(block_size)))
    for _ in range(steps):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(block_size))


def hadamard_xform(
    x: torch.Tensor, h_mat: torch.Tensor, signs: torch.Tensor, signs_after: bool
) -> torch.Tensor:
    """Apply PrismML 1024-block normalized Walsh-Hadamard transform with explicit +-1 signs."""
    sh = x.shape
    blk = h_mat.shape[0]
    n_blk = sh[-1] // blk
    xf = x.float()
    if signs_after:
        y = (xf.view(-1, n_blk, blk) @ h_mat).view(*sh) * signs
    else:
        y = ((xf * signs).view(-1, n_blk, blk) @ h_mat).view(*sh)
    return y.to(torch.bfloat16)


def load_bonsai_embed_and_head(
    gguf_path: Path, cache_dir: Path
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load [248320, 5120] BF16 token_embd (rotated), output (rotated), and 5120 Hadamard signs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache = cache_dir / "bonsai_token_embd_bf16.pt"
    head_cache = cache_dir / "bonsai_lm_head_bf16.pt"
    signs_cache = cache_dir / "bonsai_hadamard_signs_5120.pt"

    if emb_cache.exists() and head_cache.exists() and signs_cache.exists():
        print(f"Loading cached Bonsai embed/head/signs from {cache_dir} ...", flush=True)
        return (
            torch.load(emb_cache, map_location="cpu", weights_only=True),
            torch.load(head_cache, map_location="cpu", weights_only=True),
            torch.load(signs_cache, map_location="cpu", weights_only=True),
        )

    from tools.convert.sources.gguf import open_gguf
    from tools.convert.ternary import sign_vectors

    print(f"Reading PQ2_0 embed/head/signs from {gguf_path.name} ...", flush=True)
    t0 = time.monotonic()
    g = open_gguf(gguf_path)
    signs = sign_vectors(g)[5120].to(torch.float32).contiguous()
    torch.save(signs, signs_cache)

    def dequant_tensor(name: str) -> torch.Tensor:
        info = g.tensors[name]
        n_rows, k = info.shape
        out = torch.empty((n_rows, k), dtype=torch.bfloat16)
        chunk = 16384
        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            tb = g.read_ternary(name, start, end)
            w = (tb.values.astype(np.float32) * tb.scales.astype(np.float32)[:, :, None]).reshape(
                end - start, k
            )
            out[start:end] = torch.from_numpy(w).to(torch.bfloat16)
        return out

    emb = (
        torch.load(emb_cache, map_location="cpu", weights_only=True)
        if emb_cache.exists()
        else dequant_tensor("token_embd.weight")
    )
    head = (
        torch.load(head_cache, map_location="cpu", weights_only=True)
        if head_cache.exists()
        else dequant_tensor("output.weight")
    )
    if not emb_cache.exists():
        torch.save(emb, emb_cache)
    if not head_cache.exists():
        torch.save(head, head_cache)
    print(f"Prepared embed/head/signs in {time.monotonic()-t0:.1f}s", flush=True)
    return emb, head, signs


# ---------------------------------------------------------------------------
# LoRA Linear wrapper
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        out_f, in_f = weight.shape
        self.register_buffer("weight", weight.to(torch.bfloat16))
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.bfloat16))
        else:
            self.bias = None
        self.rank = rank
        self.scaling = alpha / rank
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        if self.rank > 0:
            xd = self.drop(x)
            delta = F.linear(
                F.linear(xd, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)
            )
            return base + delta * self.scaling
        return base

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        w = self.weight.float()
        if self.rank > 0:
            w = w + (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        return w.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Exact DSpine PyTorch model (matches NInfer-all src/models/dspine/drafter.cpp)
# ---------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r).to(x.dtype) * weight


def apply_rope(
    x: torch.Tensor, positions: torch.Tensor, theta: float = 10000000.0
) -> torch.Tensor:
    """Apply standard Qwen3 half-rotation RoPE.
    x: [..., seq_len, n_heads, head_dim]
    positions: [..., seq_len] (int64/float)
    """
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    )
    freqs = positions.float().unsqueeze(-1) * inv_freq  # [..., seq_len, half]
    cos = freqs.cos().unsqueeze(-2)  # [..., seq_len, 1, half]
    sin = freqs.sin().unsqueeze(-2)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


class DSpineLayer(nn.Module):
    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        idx: int,
        lora_r: int,
        lora_alpha: float,
        lora_dropout: float,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        p = f"layers.{idx}"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.eps = eps

        self.register_buffer("input_layernorm", sd[f"{p}.input_layernorm.weight"].to(torch.bfloat16))
        self.register_buffer(
            "post_attention_layernorm",
            sd[f"{p}.post_attention_layernorm.weight"].to(torch.bfloat16),
        )
        self.register_buffer("q_norm", sd[f"{p}.self_attn.q_norm.weight"].to(torch.bfloat16))
        self.register_buffer("k_norm", sd[f"{p}.self_attn.k_norm.weight"].to(torch.bfloat16))

        self.q_proj = LoRALinear(sd[f"{p}.self_attn.q_proj.weight"], lora_r, lora_alpha, lora_dropout)
        self.k_proj = LoRALinear(sd[f"{p}.self_attn.k_proj.weight"], lora_r, lora_alpha, lora_dropout)
        self.v_proj = LoRALinear(sd[f"{p}.self_attn.v_proj.weight"], lora_r, lora_alpha, lora_dropout)
        self.o_proj = LoRALinear(sd[f"{p}.self_attn.o_proj.weight"], lora_r, lora_alpha, lora_dropout)

        self.gate_proj = LoRALinear(sd[f"{p}.mlp.gate_proj.weight"], lora_r, lora_alpha, lora_dropout)
        self.up_proj = LoRALinear(sd[f"{p}.mlp.up_proj.weight"], lora_r, lora_alpha, lora_dropout)
        self.down_proj = LoRALinear(sd[f"{p}.mlp.down_proj.weight"], lora_r, lora_alpha, lora_dropout)

        read_w = (
            sd["selected_prefix_bridge.early_read_weights"][idx]
            if idx < 4
            else sd["selected_prefix_bridge.read_weight"]
        )
        write_w = sd["selected_prefix_bridge.feature_write_weights"][idx]
        self.bridge_read = LoRALinear(read_w, lora_r, lora_alpha, lora_dropout)
        self.bridge_write = LoRALinear(write_w, lora_r, lora_alpha, lora_dropout)

    def project_context_kv(
        self, context: torch.Tensor, ctx_positions: torch.Tensor, rope_theta: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # context: [1, T, H]
        T = context.shape[1]
        k = self.k_proj(context).view(1, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(context).view(1, T, self.num_kv_heads, self.head_dim)
        k = apply_rope(rms_norm(k, self.k_norm, self.eps), ctx_positions.unsqueeze(0), rope_theta)
        return k.transpose(1, 2), v.transpose(1, 2)  # [1, kv, T, d]


class DSpineLoRAModel(nn.Module):
    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        cfg: dict[str, Any],
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = int(cfg["hidden_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.eps = float(cfg["rms_norm_eps"])
        self.rope_theta = float(cfg["rope_theta"])
        bridge_cfg = cfg["dflash_config"]["selected_prefix_code_bridge"]
        self.code_size = int(bridge_cfg["code_size"])
        self.bridge_rank = int(bridge_cfg["rank"])
        self.bridge_eps = float(bridge_cfg["eps"])
        self.mask_token_id = int(cfg["dflash_config"]["mask_token_id"])

        self.fc = LoRALinear(sd["fc.weight"], lora_r, lora_alpha, lora_dropout)
        self.register_buffer("hidden_norm", sd["hidden_norm.weight"].to(torch.bfloat16))
        self.register_buffer("final_norm", sd["norm.weight"].to(torch.bfloat16))

        self.layers = nn.ModuleList(
            [
                DSpineLayer(
                    sd,
                    i,
                    lora_r,
                    lora_alpha,
                    lora_dropout,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.eps,
                )
                for i in range(self.num_layers)
            ]
        )

        # Shared bridge projections
        self.bridge_gate = LoRALinear(
            sd["selected_prefix_bridge.gate.weight"],
            lora_r,
            lora_alpha,
            lora_dropout,
            bias=sd["selected_prefix_bridge.gate.bias"],
        )
        self.bridge_pred_gate = LoRALinear(
            sd["selected_prefix_bridge.predecessor_gate.weight"],
            lora_r,
            lora_alpha,
            lora_dropout,
        )
        self.bridge_prev = LoRALinear(
            sd["selected_prefix_bridge.prev.weight"],
            lora_r,
            lora_alpha,
            lora_dropout,
        )
        # Keep frozen codebook on CPU (248320 * 1024 * 2 = 508 MiB) — scaled by sqrt(code_size)
        # matching tools/convert/dspine.py: sender_table[v] = BF16(sqrt(C) * codebook[v]) @ [pred; prev]^T
        self.codebook_cpu = (
            (sd["selected_prefix_bridge.codebook"].float() * math.sqrt(float(self.code_size)))
            .to(torch.bfloat16)
            .contiguous()
        )

    def _run_layer(
        self,
        layer_idx: int,
        residual: torch.Tensor,
        normed: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        blk_positions: torch.Tensor,
        attn_mask: torch.Tensor,
        s_anchor: torch.Tensor,
        v_anchor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self.layers[layer_idx]
        B, W, H = residual.shape
        # 1. Attention over [context, block]
        q = layer.q_proj(normed).view(B, W, self.num_heads, self.head_dim)
        k_blk = layer.k_proj(normed).view(B, W, self.num_kv_heads, self.head_dim)
        v_blk = layer.v_proj(normed).view(B, W, self.num_kv_heads, self.head_dim)

        q = apply_rope(rms_norm(q, layer.q_norm, self.eps), blk_positions, self.rope_theta).transpose(1, 2)
        k_blk = apply_rope(rms_norm(k_blk, layer.k_norm, self.eps), blk_positions, self.rope_theta).transpose(1, 2)
        v_blk = v_blk.transpose(1, 2)

        k_all = torch.cat([k_ctx.expand(B, -1, -1, -1), k_blk], dim=2)  # [B, kv, T+W, d]
        v_all = torch.cat([v_ctx.expand(B, -1, -1, -1), v_blk], dim=2)

        attended = F.scaled_dot_product_attention(
            q, k_all, v_all, attn_mask=attn_mask, enable_gqa=True
        )
        attended = attended.transpose(1, 2).contiguous().view(B, W, self.num_heads * self.head_dim)
        residual = residual + layer.o_proj(attended)

        # 2. MLP
        x = rms_norm(residual, layer.post_attention_layernorm, self.eps)
        mlp_out = layer.down_proj(F.silu(layer.gate_proj(x)) * layer.up_proj(x))
        residual = residual + mlp_out

        # 3. DSpine code bridge (exact match to dspine_kernels.cu)
        rf = residual.float()
        rms = torch.sqrt(torch.clamp(rf.pow(2).mean(dim=-1, keepdim=True), min=1.175494e-38))
        normalized = (rf / (rms + self.bridge_eps)).to(torch.bfloat16)
        proj = layer.bridge_read(normalized)  # [B, W, 1024]
        pf = proj.float()
        codes = (
            math.sqrt(float(self.code_size))
            * pf
            / (torch.linalg.vector_norm(pf, dim=-1, keepdim=True) + self.bridge_eps)
        ).to(torch.bfloat16)

        q_recv = self.bridge_gate(codes)       # [B, W, 512] (includes gate.bias!)
        s_send = self.bridge_pred_gate(codes)  # [B, W, 512]
        v_send = self.bridge_prev(codes)       # [B, W, 512]

        # Build sender [s, v] for columns 1..W-1: col 1 uses anchor, col j>=2 uses col j-1
        s_prev = torch.cat([s_anchor.unsqueeze(1), s_send[:, 1 : W - 1, :]], dim=1)  # [B, W-1, 512]
        v_prev = torch.cat([v_anchor.unsqueeze(1), v_send[:, 1 : W - 1, :]], dim=1)  # [B, W-1, 512]
        gate = torch.sigmoid((q_recv[:, 1:, :].float() + s_prev.float())).to(torch.bfloat16)
        msg_masks = gate * v_prev  # [B, W-1, 512]
        msg = torch.cat([torch.zeros_like(msg_masks[:, :1, :]), msg_masks], dim=1)  # [B, W, 512]

        delta = layer.bridge_write(msg)  # [B, W, 5120]
        # Only columns 1..W-1 receive the bridge write (anchor col 0 unchanged)
        mask_col = torch.ones((1, W, 1), device=residual.device, dtype=torch.float32)
        mask_col[:, 0, :] = 0.0
        residual = (rf + (rms * delta.float()) * mask_col).to(torch.bfloat16)

        next_norm = (
            self.final_norm
            if layer_idx + 1 == self.num_layers
            else self.layers[layer_idx + 1].input_layernorm
        )
        normed = rms_norm(residual, next_norm, self.eps)
        return residual, normed

    def forward_blocks(
        self,
        features: torch.Tensor,          # [1, T, 25600] BF16 on GPU
        block_embeds: torch.Tensor,      # [B, W, 5120] BF16 on GPU
        anchor_ids: torch.Tensor,        # [B] int64 on CPU
        anchor_positions: torch.Tensor,  # [B] int64 on GPU
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        """Returns final normed hidden states for mask positions [B, W-1, 5120]."""
        device = features.device
        T = features.shape[1]
        B, W, _ = block_embeds.shape

        ctx = rms_norm(self.fc(features), self.hidden_norm, self.eps)  # [1, T, 5120]
        ctx_pos = torch.arange(T, device=device, dtype=torch.long)

        # Anchor sender vectors from frozen codebook + LoRA pred_gate / prev
        anchor_codes = self.codebook_cpu[anchor_ids].to(device, non_blocking=True)
        s_anchor = self.bridge_pred_gate(anchor_codes)  # [B, 512]
        v_anchor = self.bridge_prev(anchor_codes)       # [B, 512]

        # Block positions [B, W]
        blk_pos = anchor_positions.unsqueeze(1) + torch.arange(W, device=device, dtype=torch.long).unsqueeze(0)

        # Causal mask [B, 1, W, T + W]:
        #   - context col c visible iff c <= anchor_pos[b] (target ring includes committed anchor frontier)
        #   - block col j visible iff j <= q_idx
        ctx_visible = ctx_pos.unsqueeze(0) <= anchor_positions.unsqueeze(1)  # [B, T]
        ctx_mask = ctx_visible[:, None, None, :].expand(B, 1, W, T)
        blk_mask = torch.tril(torch.ones((W, W), device=device, dtype=torch.bool))[None, None, :, :].expand(B, 1, W, W)
        attn_mask = torch.cat([ctx_mask, blk_mask], dim=-1)  # [B, 1, W, T+W]

        residual = block_embeds
        normed = rms_norm(residual, self.layers[0].input_layernorm, self.eps)

        for l in range(self.num_layers):
            k_ctx, v_ctx = self.layers[l].project_context_kv(ctx, ctx_pos, self.rope_theta)
            if use_checkpoint and self.training:
                residual, normed = checkpoint(
                    self._run_layer,
                    l,
                    residual,
                    normed,
                    k_ctx,
                    v_ctx,
                    blk_pos,
                    attn_mask,
                    s_anchor,
                    v_anchor,
                    use_reentrant=False,
                )
            else:
                residual, normed = self._run_layer(
                    l, residual, normed, k_ctx, v_ctx, blk_pos, attn_mask, s_anchor, v_anchor
                )

        return normed[:, 1:, :]  # [B, W-1, 5120]

    def export_merged_state_dict(self, orig_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = {k: v.clone() for k, v in orig_sd.items()}
        out["fc.weight"] = self.fc.merged_weight().cpu()
        early_reads = []
        writes = []
        for i, layer in enumerate(self.layers):
            p = f"layers.{i}"
            out[f"{p}.self_attn.q_proj.weight"] = layer.q_proj.merged_weight().cpu()
            out[f"{p}.self_attn.k_proj.weight"] = layer.k_proj.merged_weight().cpu()
            out[f"{p}.self_attn.v_proj.weight"] = layer.v_proj.merged_weight().cpu()
            out[f"{p}.self_attn.o_proj.weight"] = layer.o_proj.merged_weight().cpu()
            out[f"{p}.mlp.gate_proj.weight"] = layer.gate_proj.merged_weight().cpu()
            out[f"{p}.mlp.up_proj.weight"] = layer.up_proj.merged_weight().cpu()
            out[f"{p}.mlp.down_proj.weight"] = layer.down_proj.merged_weight().cpu()
            if i < 4:
                early_reads.append(layer.bridge_read.merged_weight().cpu())
            else:
                out["selected_prefix_bridge.read_weight"] = layer.bridge_read.merged_weight().cpu()
            writes.append(layer.bridge_write.merged_weight().cpu())

        out["selected_prefix_bridge.early_read_weights"] = torch.stack(early_reads, dim=0)
        out["selected_prefix_bridge.feature_write_weights"] = torch.stack(writes, dim=0)
        out["selected_prefix_bridge.gate.weight"] = self.bridge_gate.merged_weight().cpu()
        out["selected_prefix_bridge.predecessor_gate.weight"] = self.bridge_pred_gate.merged_weight().cpu()
        out["selected_prefix_bridge.prev.weight"] = self.bridge_prev.merged_weight().cpu()
        return out


# ---------------------------------------------------------------------------
# Batch builder & evaluation
# ---------------------------------------------------------------------------
def build_blocks_for_seq(
    seq: dict[str, torch.Tensor],
    token_embd_cpu: torch.Tensor,
    mask_token_id: int,
    block_size: int,
    n_blocks: int,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample anchor positions from a sequence and build block embeddings + targets."""
    tokens = seq["tokens"]  # [T] int64
    T = len(tokens)
    min_p = min(24, max(4, T // 8))
    max_p = T - block_size
    if max_p <= min_p:
        min_p = 1
        max_p = max(2, T - block_size)

    if deterministic:
        anchors = torch.linspace(min_p, max_p, steps=min(n_blocks, max_p - min_p + 1)).long()
    else:
        n = min(n_blocks, max_p - min_p + 1)
        anchors = torch.randint(min_p, max_p + 1, (n,), dtype=torch.long)

    B = len(anchors)
    anchor_ids = tokens[anchors]  # [B]
    # Input block IDs: [anchor, MASK, MASK, ..., MASK]
    blk_ids = torch.full((B, block_size), mask_token_id, dtype=torch.long)
    blk_ids[:, 0] = anchor_ids
    blk_embeds = token_embd_cpu[blk_ids]  # [B, W, 5120] BF16 on CPU

    # Ground-truth targets for mask positions 1..W-1
    offsets = torch.arange(1, block_size, dtype=torch.long).unsqueeze(0)
    targets = tokens[anchors.unsqueeze(1) + offsets]  # [B, W-1]
    return blk_embeds, anchor_ids, anchors, targets


@torch.no_grad()
def evaluate(
    model: DSpineLoRAModel,
    val_seqs: list[dict[str, torch.Tensor]],
    token_embd_cpu: torch.Tensor,
    lm_head_gpu: torch.Tensor,
    h_mat_gpu: torch.Tensor,
    signs_gpu: torch.Tensor,
    block_size: int,
    pos_weights: torch.Tensor,
    blocks_per_seq: int = 16,
    device: str = "cuda",
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_blocks = 0
    k = block_size - 1
    correct_at = torch.zeros(k, dtype=torch.long)
    exact_prefix_k7_sum = 0.0
    exact_prefix_k15_sum = 0.0

    for seq in val_seqs:
        feats = seq["features_u16"].view(torch.bfloat16).unsqueeze(0).to(device, non_blocking=True)
        blk_emb, anchor_ids, anchor_pos, targets = build_blocks_for_seq(
            seq, token_embd_cpu, model.mask_token_id, block_size, blocks_per_seq, deterministic=True
        )
        blk_emb = hadamard_xform(blk_emb.to(device, non_blocking=True), h_mat_gpu, signs_gpu, signs_after=True)
        anchor_pos = anchor_pos.to(device, non_blocking=True)
        targets_gpu = targets.to(device, non_blocking=True)

        hidden = model.forward_blocks(feats, blk_emb, anchor_ids, anchor_pos, use_checkpoint=False)
        logits = F.linear(
            hadamard_xform(hidden, h_mat_gpu, signs_gpu, signs_after=False), lm_head_gpu
        )  # [B, k, V]

        # Position-weighted CE loss
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            targets_gpu.reshape(-1),
            reduction="none",
        ).view(-1, k)
        w_loss = (ce * pos_weights.unsqueeze(0)).sum(dim=1) / pos_weights.sum()
        total_loss += float(w_loss.sum().item())

        preds = logits.argmax(dim=-1)  # [B, k]
        match = (preds == targets_gpu).cpu()  # [B, k] bool
        correct_at += match.sum(dim=0)

        m7 = match[:, :7].cumprod(dim=1)
        exact_prefix_k7_sum += float(m7.sum(dim=1).float().sum().item())
        m15 = match[:, :15].cumprod(dim=1)
        exact_prefix_k15_sum += float(m15.sum(dim=1).float().sum().item())
        total_blocks += len(anchor_ids)

    acc = (correct_at.float() / max(1, total_blocks)).tolist()
    return {
        "val_loss": round(total_loss / max(1, total_blocks), 4),
        "acc_pos1_7": [round(x, 4) for x in acc[:7]],
        "acc_pos8_15": [round(x, 4) for x in acc[7:15]],
        "mean_greedy_accepted_k7": round(exact_prefix_k7_sum / max(1, total_blocks), 3),
        "mean_greedy_accepted_k15": round(exact_prefix_k15_sum / max(1, total_blocks), 3),
        "n_blocks": total_blocks,
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-dir",
        default=str(ROOT / "models" / "src" / "Qwen3.8-27B-DSpine-b16"),
    )
    ap.add_argument(
        "--gguf",
        default=str(ROOT / "models" / "src" / "Ternary-Bonsai-2.5-27B-Uncensored-PQ2_0-mtp.gguf"),
    )
    ap.add_argument("--cache-dir", default=str(ROOT / "drafter" / "cache"))
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / "models" / "src" / "Bonsai2.5-27B-DSpine-LoRA-b16"),
    )
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--blocks-per-seq", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.85, help="Exponential position loss decay")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--min-free-mib", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    base_dir = Path(args.base_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)

    free0 = check_vram_guard(args.min_free_mib, "startup")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {free0} MiB", flush=True)

    cfg = json.loads((base_dir / "config.json").read_text())
    print("Loading tap sequences ...", flush=True)
    train_seqs = load_tap_sequences(cache_dir / "taps_train")
    val_seqs = load_tap_sequences(cache_dir / "taps_val")
    print(
        f"Loaded {len(train_seqs)} train seqs ({sum(len(s['tokens']) for s in train_seqs)} tok), "
        f"{len(val_seqs)} val seqs ({sum(len(s['tokens']) for s in val_seqs)} tok)",
        flush=True,
    )

    token_embd_cpu, lm_head_cpu, signs_cpu = load_bonsai_embed_and_head(Path(args.gguf), cache_dir)
    lm_head_gpu = lm_head_cpu.to("cuda", non_blocking=True)
    signs_gpu = signs_cpu.to("cuda", non_blocking=True)
    h_mat_gpu = build_hadamard_matrix(1024).to("cuda", non_blocking=True)
    del lm_head_cpu

    print(f"Loading base DSpine weights from {base_dir / 'model.safetensors'} ...", flush=True)
    orig_sd = load_file(str(base_dir / "model.safetensors"), device="cpu")
    model = DSpineLoRAModel(
        orig_sd, cfg, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout
    ).to("cuda")

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    free_after_load = check_vram_guard(args.min_free_mib, "after_model_load")
    print(
        f"Trainable LoRA params: {n_train:,} ({n_train/1e6:.2f}M) | "
        f"VRAM allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GiB | "
        f"Free VRAM: {free_after_load} MiB",
        flush=True,
    )

    k = args.block_size - 1
    pos_weights = torch.tensor(
        [args.gamma ** i for i in range(k)], device="cuda", dtype=torch.float32
    )

    # Step-0 baseline evaluation (upstream DSpine before any Bonsai LoRA update)
    base_metrics = evaluate(
        model, val_seqs, token_embd_cpu, lm_head_gpu, h_mat_gpu, signs_gpu, args.block_size, pos_weights
    )
    print(f"[Epoch 00 / BASELINE] {json.dumps(base_metrics)}", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    total_opt_steps = max(1, (args.epochs * len(train_seqs)) // args.grad_accum)
    warmup_steps = max(2, total_opt_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = base_metrics["val_loss"]
    best_lora_state = {k_: v.detach().cpu().clone() for k_, v in model.state_dict().items() if "lora_" in k_}
    history: list[dict[str, Any]] = [{"epoch": 0, **base_metrics}]

    t_start = time.monotonic()
    opt_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_seqs)))
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        n_steps = 0

        for step_i, seq_idx in enumerate(order, 1):
            seq = train_seqs[seq_idx]
            feats = seq["features_u16"].view(torch.bfloat16).unsqueeze(0).to("cuda", non_blocking=True)
            blk_emb, anchor_ids, anchor_pos, targets = build_blocks_for_seq(
                seq, token_embd_cpu, model.mask_token_id, args.block_size, args.blocks_per_seq
            )
            blk_emb = hadamard_xform(
                blk_emb.to("cuda", non_blocking=True), h_mat_gpu, signs_gpu, signs_after=True
            )
            anchor_pos = anchor_pos.to("cuda", non_blocking=True)
            targets_gpu = targets.to("cuda", non_blocking=True)

            hidden = model.forward_blocks(feats, blk_emb, anchor_ids, anchor_pos, use_checkpoint=True)
            logits = F.linear(
                hadamard_xform(hidden, h_mat_gpu, signs_gpu, signs_after=False), lm_head_gpu
            )  # [B, k, V]

            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                targets_gpu.reshape(-1),
                reduction="none",
            ).view(-1, k)
            loss = ((ce * pos_weights.unsqueeze(0)).sum(dim=1) / pos_weights.sum()).mean()
            (loss / args.grad_accum).backward()

            epoch_loss += float(loss.item())
            n_steps += 1

            if step_i % args.grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            if step_i % 20 == 0:
                check_vram_guard(args.min_free_mib, f"epoch{epoch}_step{step_i}")

        val_metrics = evaluate(
            model, val_seqs, token_embd_cpu, lm_head_gpu, h_mat_gpu, signs_gpu, args.block_size, pos_weights
        )
        train_loss = round(epoch_loss / max(1, n_steps), 4)
        cur_lr = scheduler.get_last_lr()[0]
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": round(cur_lr, 7),
            "elapsed_s": round(time.monotonic() - t_start, 1),
            **val_metrics,
        }
        history.append(rec)

        marker = ""
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            best_lora_state = {
                k_: v.detach().cpu().clone() for k_, v in model.state_dict().items() if "lora_" in k_
            }
            marker = " *BEST*"
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] train={train_loss:.4f} "
            f"val={val_metrics['val_loss']:.4f} "
            f"acc@1..3={val_metrics['acc_pos1_7'][:3]} "
            f"E[acc@7]={val_metrics['mean_greedy_accepted_k7']:.3f} "
            f"E[acc@15]={val_metrics['mean_greedy_accepted_k15']:.3f} "
            f"lr={cur_lr:.2e} ({rec['elapsed_s']:.0f}s){marker}",
            flush=True,
        )

    # Restore best LoRA checkpoint & merge into HF safetensors
    print(f"\nRestoring best LoRA checkpoint (val_loss={best_val_loss:.4f}) & merging ...", flush=True)
    sd_now = model.state_dict()
    for k_, v in best_lora_state.items():
        sd_now[k_].copy_(v)
    merged_sd = model.export_merged_state_dict(orig_sd)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_sd, str(out_dir / "model.safetensors"))
    export_cfg = dict(cfg)
    export_cfg["architectures"] = ["DFlashDraftModel"]
    (out_dir / "config.json").write_text(json.dumps(export_cfg, indent=2))

    summary = {
        "base_dir": str(base_dir),
        "out_dir": str(out_dir),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "trainable_params": n_train,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "baseline": base_metrics,
        "best_val_loss": best_val_loss,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Saved merged HF checkpoint to {out_dir} | peak VRAM: {summary['peak_vram_gib']} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
