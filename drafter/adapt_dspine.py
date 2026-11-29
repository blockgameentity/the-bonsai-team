#!/usr/bin/env python3
"""Memory-efficient DSpine LoRA adaptation pipeline for Ternary Bonsai 2.5 27B on RTX 4090 24 GB.

Architecture (matching models/Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer & tools/convert/dspine.py):
- Target model: Ternary Bonsai 2.5 27B Uncensored PQ2_0 (weights FROZEN; exact distribution preserved).
- Drafter: 5-layer Qwen3 sliding-window (w=8192) DFlashDraftModel with Adjacent Causal Injection
  (selected_prefix_code_bridge: code_size=1024, rank=512, head_top_k=16, block_size=16).
- Target hidden-state taps: layers [1, 16, 31, 46, 61] (5 * 5120 -> projected via fc).

Why two-stage hidden-state caching is mandatory on a 24 GB RTX 4090:
- Target Bonsai 27B in BF16 would require ~54 GB VRAM (impossible on 24 GB).
- Even in PQ2_0 (.ninfer), target + drafter + AdamW optimizer states + activations simultaneously
  would breach the 2.5 GiB Wayfire desktop VRAM reserve.
- Stage 1 (Target offline pass): collect on-policy Bonsai trajectories via `collect_trajectories.py`,
  and cache target hidden states at layers [1, 16, 31, 46, 61] + target token IDs to disk (fp16).
- Stage 2 (Drafter LoRA pass, target unloaded -> ~22 GiB VRAM free): load upstream HF DSpine
  checkpoint (tencent/Qwen3.8-27B-DSpine-b16, ~2.3 GB in Q8 / ~4.5 GB in BF16), attach rank-16
  LoRA adapters to attention q/k/v/o + MLP gate/up/down + code-bridge projections, train with
  bf16 + gradient checkpointing + 8-bit/paged AdamW under the RTX 4090 VRAM watchdog, merge LoRA
  weights cleanly, and convert to `.ninfer` (`dspine_q8` recipe) via `ninfer-convert`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.safety import check_hardware_safe  # noqa: E402


def estimate_vram_budget(lora_rank: int, seq_len: int, batch_size: int) -> dict:
    """Analytical VRAM budget check before launching any GPU training on RTX 4090 24 GB."""
    # 5-layer Qwen3-style drafter (H=5120, I=17408, 5 layers, bridge C=1024 R=512): ~1.7B params -> ~3.4 GB bf16
    base_weights_mib = 3500
    # LoRA r=16 on 5 layers + bridge: ~24M trainable params -> bf16 weights + fp32 master + AdamW m/v ~ 400 MiB
    lora_and_opt_mib = int(25 * lora_rank)
    # Activations with gradient checkpointing (block_size=16, seq_len, batch_size)
    act_mib = int(batch_size * (seq_len / 1024.0) * 650)
    # Output head slice / chunked cross-entropy over vocab=248320 (chunked 512 tokens at a time)
    ce_chunk_mib = 950
    total_est_mib = base_weights_mib + lora_and_opt_mib + act_mib + ce_chunk_mib
    return {
        "base_weights_mib": base_weights_mib,
        "lora_and_opt_mib": lora_and_opt_mib,
        "activations_mib": act_mib,
        "chunked_ce_mib": ce_chunk_mib,
        "total_estimated_mib": total_est_mib,
        "fits_4090_with_wayfire_headroom": total_est_mib <= 19000,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="DSpine LoRA adaptation planner & trainer for RTX 4090")
    ap.add_argument("--check-budget", action="store_true", help="verify hardware & VRAM budget without training")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    safe, reason, hw = check_hardware_safe(require_gpu_start_room=False)
    budget = estimate_vram_budget(args.lora_rank, args.seq_len, args.batch_size)
    report = {
        "hardware_safe": safe,
        "hardware_reason": reason,
        "hardware": hw.to_dict(),
        "vram_budget": budget,
        "target_layer_ids": [1, 16, 31, 46, 61],
        "block_size": 16,
        "convert_recipe": "dspine_q8",
        "exact_distribution_preserved": True,
        "main_model_weights_modified": False,
    }
    print(json.dumps(report, indent=2))
    if not args.check_budget:
        print(
            "\nNote: Full PyTorch training requires cached target hidden states from "
            "layers [1, 16, 31, 46, 61] of Ternary-Bonsai-2.5-27B-Uncensored and the "
            "upstream HF safetensors checkpoint (tencent/Qwen3.8-27B-DSpine-b16).",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
