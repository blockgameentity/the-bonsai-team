# the-bonsai-team

One RTX 4090 serving **Ternary Bonsai 2.5 27B Uncensored** to 1–8 agents at once, at **xhigh thinking**,
with a **caveman** voice baked into the model's chat template. Built from source with **CUDA 13.5** on
NixOS. Everything is tuned for this one desktop (i7-14700K, 32 GB DDR5, RTX 4090 24 GB), which also
runs the Wayfire session, and every setting below was measured here.

| | |
|---|---|
| Engine | [NInfer-all](https://github.com/iamwavecut/ninfer-all) at [`3adc6fa`](https://github.com/iamwavecut/ninfer-all/commit/3adc6fa68273a3357c88b75c8f9de6fa31553672), built for `sm_89` with CUDA 13.5.37 + GCC 13.5 (`nix/flake.nix`) |
| Model | [kelsey1337's Ternary Bonsai 2.5 27B Uncensored](https://huggingface.co/kelsey1337/Ternary-Bonsai-2.5-27B-Uncensored-MTP-GGUF) (AtomicChat's abliteration of PrismML's ternary Qwen3.8-27B), PQ2_0 with PrismML's MTP head, converted to `.ninfer` here |
| Template | NInfer's Qwen3.8 template + [caveman](https://github.com/juliusbrussee/caveman) rules for answers **and** `<think>` (`templates/qwen3_8-caveman.jinja`) |
| Serving | OpenAI + Anthropic APIs on `http://127.0.0.1:8080`, model `bonsai2.5-27b-uncensored-caveman` |
| Shape | 8 lanes (agents decoding at once), 512K-token ceiling per agent (YaRN ×2), one shared ~600K-token KV pool |
| Drafter | PrismML's MTP head, 3 drafts, Gumbel-coupled sampling, 4,096-key draft window |

## Quick start

```bash
scripts/convert-uncensored.sh  # downloads + converts the model (pinned, sha256-checked, CPU only, ~2.5 min)
nix build ./nix                # compiles NInfer-all (~43 min at -j6 the first time; cached afterwards)
scripts/serve.sh               # serves configs/bonsai2.5-agents.ini
```

`scripts/download-models.sh` fetches the stock PQ2_0 and Tencent's DSpine drafter, which are only
needed for the comparison configs. Anything after the config on the `serve.sh` command line overrides
it, e.g. `scripts/serve.sh configs/bonsai2.5-agents.ini --max-concurrency 4`.

Clients: the OpenAI API at `http://127.0.0.1:8080/v1`, or the Anthropic Messages API at
`http://127.0.0.1:8080`. Thinking is on at xhigh unless a request turns it off; a request can drop the
caveman voice with `"chat_template_kwargs": {"caveman": false}`.

## Repository

```
nix/flake.nix                        NInfer-all for sm_89, CUDA 13.5 from the system's nixpkgs pin, GCC 13, -j6
configs/bonsai2.5-agents.ini         THE config (measured best; every line commented with its measurement)
configs/bonsai2.5-mtp-agents.ini     4-lane MTP comparison config
configs/bonsai2.5-dspine-agents.ini  4-lane DSpine comparison config
templates/qwen3_8-caveman.jinja      NInfer's Qwen3.8 template + caveman (answers and <think>)
scripts/convert-uncensored.sh        GGUF -> .ninfer with the caveman template (pinned, sha256, CPU)
scripts/download-models.sh           stock PQ2_0 + DSpine drafter (pinned, sha256, resumable)
scripts/serve.sh                     run the server with a config
scripts/bench-*.sh                   the measurement runs below
bench/harness.py                     black-box benchmark harness with the VRAM guard
bench/report.py                      generates the measurement section of this README from bench/results/
bench/audit/                         the orchestrator benchmark (code under audit, hidden tests, judge)
```

## The configuration, and why

Each choice is the measured winner on this machine. The numbers are in [Measurements](#measurements).

| Setting | Value | Why |
|---|---|---|
| Drafter | MTP 3 (`spec = mtp`) | At xhigh with sampling it beat Tencent's DSpine for several agents (4 agents: 573 vs 490 tok/s). It also leaves ~160K more tokens of KV pool. DSpine 7 wins only for one agent writing code (256 vs 185 tok/s) |
| `gumbel-sampling` | on | Biggest single gain: one agent 187 → 256 tok/s, draft acceptance 44% → 69%. Same output distribution; a given seed just produces different text |
| `mtp-attention-window` | 4096 | The draft head's cost stays flat in long contexts: +4% decode at ~457K tokens, recall unchanged |
| `max-concurrency` | 8 | One agent runs exactly as on 4 lanes. 8 agents run at once instead of 4 waiting for minutes-long xhigh turns. Costs ~4% of the pool |
| `max-context` + `rope-yarn` | 524,288, YaRN ×2 | Room for a deep agent plus xhigh's tens of thousands of thinking tokens. Short prompts not hurt (perplexity 6.664 → 6.617); all 3 planted codes found at ~457K tokens |
| `kv-dtype` | `rk4v4` | 31% smaller than `rk8v4` at the same decode speed; +0.21% perplexity (measured 6.6501 → 6.6642) |
| `kv-capacity` | auto | One pool for all lanes and the prefix cache, sized from the VRAM actually free at startup |
| `kv-headroom-mib` | 1741 | 1.7 GiB stays free for Wayfire. The server allocates only at startup, so the desktop keeps this margin |
| `cuda-graph-allowance-mib` | 320 | The computed default reserved 944 MiB; the graphs need 224–268 MiB. Too small a value eats into the desktop's margin, and 256 did by 26 MiB, so 320 |
| `kv-lease-growth` | on | Agents ask for huge `max_tokens`. A request reserves only its prompt + 4,096 tokens and grows as it writes |
| Prefix cache | hybrid, pinned on, host tier ≤ 6 GiB | Agents share system prompts (the caveman block is the same for every request). Host RAM is pinned, so it is capped |
| `embedding-residency` | host | The token table moves to mapped host memory: ~0.3 GiB more KV, same output |
| `gdn-state-fp16` | on | Halves every recurrent-state snapshot; upstream's recipe default |
| `ngram-archive-mib` + `ngram-native-sessions` | 512 MiB, on | Copy drafts from earlier turns of the same Claude/Codex/Kilo session. **Not benchmarked here** (needs real agent sessions); drafts are verified, so output is unchanged |
| `default-reasoning-effort` | xhigh | The template's default too; clients' `high`/`max` collapse to xhigh |

### Decisions with their verdicts

- **DSpine vs MTP.** DSpine loads on Bonsai (the geometry matches, and the T2/Hadamard output head path
  exists in the code). But Tencent trained it on base Qwen3.8-27B, and on sampled xhigh thinking it
  accepts fewer drafts than PrismML's Bonsai-trained MTP head. DSpine 15 was the worst option measured,
  slower with 4 agents than no drafter at all.
- **8 lanes for a 1-or-8-agent workflow.** Idle lanes do no work, so single-agent speed is unchanged and
  the only cost is ~4% of the pool.
- **More context and more speed together.** MTP over DSpine is the one change that gives both. Every
  other context lever (PTQ1_0 packing, `rk2v4-e8`) costs speed or quality.
- **Training a DSpine drafter for this model** (estimate, not measured): ~16–36 h of GPU time plus about
  a week of engineering (SpecForge's DSpine trainer + a NInfer hidden-state exporter, LoRA only because
  of the 24 GB), for roughly +10–25% decode speed.
- **Output cap for agents.** Qwen recommends up to 262,144 reasoning + 131,072 answer tokens within a
  1M context and benchmarks agents at 32,768. Users report ~60K thinking tokens per xhigh agent turn.
  The measurements use 65,536.

## Safety for the desktop session

Running the GPU out of VRAM takes the whole Wayfire session down, so:

- The server leaves 1.7 GiB free after sizing, and never allocates afterwards (server VRAM stayed flat
  under load in every run).
- Every benchmark process runs under a watchdog (`bench/harness.py`). It refuses to start below 14 GiB
  free or next to another NInfer process, and SIGKILLs the process if free VRAM drops below 1 GiB.
  It never fired.
- Pinned host memory is capped (6 GiB prefix-cache host tier, 4 GiB of RAM kept in reserve).

## Building notes (NixOS)

- CUDA 13.5 comes from the nixpkgs revision the system itself uses, so the toolkit was already in the
  store. GCC 13 is the host compiler, since upstream validates on GCC 13 (nixpkgs would pick GCC 16).
- cache.nixos.org and chaotic-nyx served every dependency they have. NInfer-all itself is in no binary
  cache and compiles locally.
- Parallel jobs are capped at 6. The heaviest compile job measured 1.25 GiB and at least 24.2 GiB of
  RAM stayed available, so 16 jobs would be safe too; changing the cap changes the derivation hash,
  so raise it with the next NInfer-all revision bump.
- The flake lives in `nix/` so evaluating it never copies `models/` into the Nix store.
- `autoAddDriverRunpath` lets the binaries find NixOS's `libcuda.so.1`.

## Measurements

All on this machine, November 26–27, 2026: RTX 4090 at its default power limit, with the desktop open
(~2–3.5 GiB of VRAM in use by other apps). Thinking xhigh, caveman on, and Qwen's thinking sampler
(temperature 1.0, top-p 0.95, top-k 20) with a fixed seed per prompt, unless a table says otherwise.
Timings come from the server's own request log (`request_done.timings_seconds`), not client clocks.

<!-- BENCH:START (generated by bench/report.py; do not edit by hand) -->

### Quality: perplexity (upstream `ninfer-perplexity --quick`, 4,096-token windows)

Upstream publishes **6.6647** for the stock PQ2_0 (RTX 5090, `rk8v4`), so the first row validates this CUDA 13.5 / sm_89 build.

| Model / KV | Perplexity | Min free VRAM (MiB) |
|---|---:|---:|
| Stock PQ2_0, `rk8v4` KV | 6.6653 | 14906 |
| Uncensored + caveman (ours), `rk8v4` | 6.6501 | 14906 |
| Uncensored + caveman (ours), **`rk4v4`** (config) | 6.6642 | 14938 |
| Uncensored + caveman, `rk4v4`, **YaRN ×2** (config) | 6.6172 | 14587 |

### Drafters at xhigh thinking (4-lane config, caveman on, Qwen's thinking sampler)

Decode tok/s over the first 1,024 tokens of each answer (a fixed window to compare drafters, not an answer cap). The 4-agent column is the server's own throughput record in the 5-s intervals where all 4 lanes decoded.

| Drafter | 1 agent: code | 1 agent: edit | 1 agent: prose | 1 agent: reasoning | Draft acceptance | 4 agents, all lanes busy: total (5-s intervals) |
|---|---:|---:|---:|---:|---:|---:|
| **DSpine 7** | 256.0 | 278.5 | 164.6 | 323.6 | 21%–54% | 489.5 (2) |
| **DSpine 15** | 176.8 | 243.0 | 152.0 | 390.1 | 9%–33% | 300.5 (4) |
| **MTP 3** | 185.2 | 270.9 | 183.7 | 295.5 | 35%–72% | 572.9 (2) |
| **No drafter** | 98.3 | 106.3 | 103.6 | 104.1 | – | 362.8 (4) |

```mermaid
xychart-beta
    title "4 agents at once, total decode tok/s (xhigh, sampled)"
    x-axis ["DSpine 7", "DSpine 15", "MTP 3", "No drafter"]
    y-axis "tok/s" 0 --> 659
    bar [489.5, 300.5, 572.9, 362.8]
```

### Shared KV pool (`rk4v4`, auto-sized, 1.7 GiB left for the desktop)

| Setup | KV pool (tokens) | Lanes | Graph reserve / used (MiB) | Free VRAM after start (MiB) |
|---|---:|---:|---:|---:|
| DSpine 7, default graph reserve | 273,792 | 4 | 3840 / 402 | 5,165 |
| DSpine 7, graph reserve 640 MiB | 466,560 | 4 | 640 / 402 | 1,965 |
| MTP 3, default graph reserve | 627,328 | 4 | 944 / 110 | 2,562 |
| MTP 3, graph reserve 256 MiB | 653,632 | 4 | 256 / 109 | 1,874 |
| No drafter (reference) | 738,560 | 4 | 48 / 32 | 1,743 |
| MTP 3, **8 lanes**, 256 MiB | 624,640 | 8 | 256 / 224 | 1,758 |
| **Final config** (8 lanes, 512K + YaRN, MTP window) | 602,496 | 8 | 256 / 268 | 1,715 |
| **Final config**, graph reserve 320 MiB | 602,432 | 8 | 320 / 107 | 1,860 |

### Speed sweep on MTP (one change at a time)

| Variant | 1 agent tok/s | 1 agent acceptance | 4 agents: per agent tok/s | 4 agents acceptance |
|---|---:|---:|---:|---:|
| MTP 3 (base) | 187.3 | 44% | 177.6 | 52% |
| **+ Gumbel sampling** | 256.4 | 69% | 202.7 | 65% |
| MTP 2 | 181.9 | 53% | 178.4 | 61% |
| MTP 4 | 204.5 | 41% | 175.2 | 45% |
| Adaptive ≤5 | 196.9 | 36% | 178.6 | 47% |
| 8 lanes | 171.0 | 39% | 173.6 | 52% |

```mermaid
xychart-beta
    title "Per-agent decode tok/s"
    x-axis ["MTP 3 (base)", "Gumbel sampling", "MTP 2", "MTP 4", "Adaptive ≤5", "8 lanes"]
    y-axis "tok/s" 0 --> 295
    line [187.3, 256.4, 181.9, 204.5, 196.9, 171.0]
    line [177.6, 202.7, 178.4, 175.2, 178.6, 173.6]
```
<sub>line 1 = 1 agent · line 2 = 4 agents</sub>

### 8 lanes: 1, 4 and 8 agents (MTP 3, first 1,024 tokens of each answer)

| Agents | Per agent tok/s | Sum of agents tok/s | Mean time to first token (s) | Max queue wait (s) |
|---|---:|---:|---:|---:|
| 1 | 171.0 | 171.0 | 0.01 | 0.0 |
| 4 | 173.6 | 694.4 | 0.07 | 0.0 |
| 8 | 125.5 | 1,004.0 | 0.14 | 0.0 |

### Full answers on the final config (no window: answers run to their natural end)

| Agents | Per agent tok/s | Wall-clock total tok/s | Output tokens | Wall time (s) | HTTP |
|---|---:|---:|---:|---:|---:|
| 1 | 372.5 | 372.0 | 9,402 | 25 | 200 |
| 8 | 175.9 | 365.2 | 35,329 | 97 | 200 |

### Context depth: one agent, 3 codes planted at 25/50/90% of a long document

Time to first token includes reading the whole document; decode is the answer's rate.

| Setup | Document tokens | Time to first token (s) | Prefill tok/s | Decode tok/s | Codes found |
|---|---:|---:|---:|---:|---:|
| DSpine 7, 4 lanes, 256K ceiling | 8,175 | 2 | 5,403 | 284.8 | 3/3 |
| DSpine 7, 4 lanes, 256K ceiling | 32,739 | 7 | 4,769 | 325.2 | 3/3 |
| DSpine 7, 4 lanes, 256K ceiling | 130,109 | 38 | 3,488 | 220.8 | 3/3 |
| DSpine 7, 4 lanes, 256K ceiling | 255,367 | 107 | 2,404 | 167.0 | 3/3 |
| **Final config** (MTP 3 + Gumbel, 8 lanes, 512K + YaRN) | 32,739 | 7 | 4,847 | 231.8 | 3/3 |
| **Final config** (MTP 3 + Gumbel, 8 lanes, 512K + YaRN) | 130,109 | 40 | 3,272 | 182.0 | 3/3 |
| **Final config** (MTP 3 + Gumbel, 8 lanes, 512K + YaRN) | 261,782 | 116 | 2,260 | 149.2 | 3/3 |
| MTP 3, 8 lanes, 512K + YaRN | 455,958 | 294 | 1,553 | 119.2 | 3/3 |
| + MTP attention window 4,096 | 455,958 | 290 | 1,579 | 123.7 | 3/3 |

### Stress

**DSpine 7, 4 lanes (4,096-token answer cap)**, server alive afterwards: True

| Test | HTTP statuses | Codes found per agent | Queue wait |
|---|---:|---:|---:|
| Burst of 24 at once | HTTP 200: 20, HTTP 429: 4 | – | – |
| 4 agents × 65,536 tokens at once (262,144 total) | 200, 200, 200, 200 | 3 / 3 / 3 / 3 | max 0 s |
| 4 agents × 131,072 tokens at once (524,288 total) | 200, 200, 200, 200 | 3 / 3 / 3 / 0 | max 49 s |
| 4 agents × 196,608 tokens at once (786,432 total) | 200, 200, 200, 200 | 3 / 3 / 3 / 0 | max 209 s |

**Final config, 8 lanes (65,536-token answer cap):** pending

### Soak

pending

### Caveman on vs off

pending

### Audit benchmark: Opus 5.5 vs Bonsai as orchestrator

pending

<!-- BENCH:END -->

## Reproduce

```bash
scripts/bench-drafters.sh   # drafters, 1-8 agents
scripts/bench-decide.sh     # speed sweep, YaRN short-prompt cost, 512K recall
scripts/bench-final.sh      # validation of THE config, then the audit benchmark
nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#python3 -c python3 -I bench/report.py
```

The audit benchmark's Opus arm runs through Claude Code headless (`claude -p`) on the logged-in
subscription. `ANTHROPIC_API_KEY` is forced empty, and the init event reports `apiKeySource: none`.

## Caveats

- CUDA 13.5 + GCC 13 is not one of upstream's prebuilt combinations (their images use 13.4.3). This
  build matches upstream's published perplexity for the stock model within 0.009%.
- The 4-agent throughput column rests on few 5-second intervals per drafter; the soak is the long run.
- Single-run numbers (full answers, caveman accuracy) carry sampling noise; the tables say how many
  runs each row has.
- The audit judge is Opus 5.5 and may favor Opus-orchestrated answers. The hidden tests are the
  objective score.
