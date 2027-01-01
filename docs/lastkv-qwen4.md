# LastKV-Qwen4 on one Arc Pro B70

[LastKV-Qwen4-Preview](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) ([code](https://github.com/Zefan-Cai/LastKV))
is Qwen4-35B-A3B retrofitted so that 9 of its 10 QSA layers keep only a short window of their own K / V and read the
rest of the context from one donor layer's cache. Its `text_config` names the layout (`lastkv_donor_layers` [27],
`lastkv_consumer_to_donor` {3, 7, 11, 15, 19, 23, 31, 35, 39 -> 27}, `lastkv_chunk_size` 2048, `lastkv_sink_tokens` 1024,
`lastkv_prev_chunk_mode` `sliding_1c`, cross-head dual donor and dynamic adapters of rank 128) and the adapters ship as
`blend_params.*` (fp32) in `lastkv_alphas.safetensors`.

This port runs it in the `qwen38` engine (family `qwen4_moe`) on one card. Inference only.

## What a consumer layer computes

For a query at position p (its own q / k / v projections, norms, rope and indexer top-512 blocks as plain Qwen4), every
selected key j is in one of two zones:

- **own** (j > p - 2048 or j < 1024): score q . k_own[j], value v_own[j] (the consumer's own K / V, as base Qwen4);
- **donor** (the rest): score q_hi0 . k_d[j, 0] + q_hi1 . k_d[j, 1], value [v_d[j, 0] | v_d[j, 1]] (512 dims), where
  k_d / v_d are the donor layer's cached K / V at the same position and q_hi is the query mapped into the donor's
  heads (a rope-pair rotation for the 64 rotary dims, a 384 x 384 projection plus a rank-128 dynamic correction for the
  nope dims).

One softmax (scale 1/16) over both zones. out = bf16(out_own + o_lin + tanh(do) rms(o_lin)) with o_lin = out_don Mv and
do the dynamic output adapter, then the sigmoid gate and o_proj as base Qwen4. The rounding points follow LastKV's
reference (`_compute_adapter_q_don` / `_combine_adapter_out`, bf16 bmm outputs, fp32 softmax).

Because the own zone always covers the last 2048 positions, a consumer never needs its own K / V older than that (except
the 1024-token sink): the result is the same for any prefill piece of at most 2048 tokens.

## Memory

| per token, int8-v4 KV | base Qwen4 (10 QSA layers) | LastKV |
|---|---|---|
| K + V + scales | 10 x 808 B | 1 x 808 B (donor) |
| compressed index keys | 10 x 64 B | 10 x 64 B |
| total | 8,720 B | 1,448 B + a fixed ring per slot |

The consumers' K / V live in a ring per slot: the 16 sink pages plus 65 pages for the window (ceil((2 x 2048 - 1) / 64)
+ 1: a 2048-row prefill piece writes its rows before any of them attends), 81 pages x 9 layers x 808 B x 64 = 36 MiB
per slot, allocated at load (`qsa_lastkv_ring_table`, `QsaCache::kv_pages`). Measured on one B70 (4 slots x 262,144
tokens, int8-v4): the KV pool for 1,048,576 tokens is 1.55 GiB instead of 8.52 GiB.

KV of one request (int8-v4; LastKV = 1,448 B a token + the slot's 36 MiB ring):

| context | base Qwen4 | LastKV | saved |
|---|---|---|---|
| 32,768 tokens | 272 MiB | 81 MiB | 70 % |
| 131,072 tokens | 1,090 MiB | 217 MiB | 80 % |
| 262,144 tokens | 2,180 MiB | 398 MiB | 82 % |

## Kernels

`qsa_lastkv_attention` (kernels/attention/qsa.hpp) runs after the consumer's prep / score / select, for decode steps
and prefill batches alike:

1. `qsa_lastkv_begin`: the selection split into blocks wholly in the own zone, the block straddling the window's edge
   (at most one) and blocks wholly in the donor zone; q_hi (rope part, Mk, dynamic q; the adapters as bf16 copies made
   once by `qsa_lastkv_prepare`).
2. the base QSA attention (`attn_kv`, unchanged) over the own blocks, K / V through the ring table;
3. `qsa_lastkv_end`: the donor blocks, the fold (the partials' LSE fold, with the straddling block's tokens scored in
   place), Mv and the dynamic output adapter, the combine and the gate.

The donor attention reads each selected token's donor K / V once for all 16 q heads. Decode steps run it on bf16 XMX
(`lkv_donor`); prefill batches on integer XMX (`lkv_donor_i`, the form of `qsa_pf2`: q_hi as a 24-bit code of three int8
digits against the int8 K codes, exact in int32, one work-group of 32 items per 512 tokens with no reduction across
items). The adapters' products of a prefill batch run on XMX (`lkv_mm_x`, 2D block loads). Each of these has an
environment switch for A/B, on by default: `XEN_LKV_DONI`, `XEN_LKV_MM_XMX`, `XEN_LKV_REST_FOLD` (`=0` restores the
first version's kernel). `XEN_LKV_DON16` (bit-identical either way) picks the donor attention's work-groups: both kv
groups in one (`=1`, the default for prefill batches) or one per kv group (`=0`, the default for decode steps, whose grid
is small). Decode steps of 2 .. 4 rows multiply the adapters for every row in one work-group (`XEN_LKV_MM_DEC=0`: a
work-group per row; the same bits). The consumers' partials (the donor attention's tile-group states, read by the fold) take
`kT / tpw + 1` slots a row and kv group: 33 in decode steps, 5 in prefill batches. `XEN_LKV_DONI_G=2|4` (opt-in) lets a
donor work-group of a prefill batch walk 2 or 4 of its 512-token chunks with the softmax online across them: the fold
reads a quarter of the partials (it is bound by reading them; 140 -> 96 us a 256-row batch, cold TTFT -1.2 %), but the bits
differ at rounding level (10K prefill ppl 5.1223 -> 5.1178, KL vs the CPU oracle 0.030326 -> 0.030738), so the default
stays 1.

The positions below 3072 have no donor-zone key; there the consumer's output is bit-identical to `XEN_LASTKV=0`.

## Running

```bash
# bake (scripts/b70/bake.sh's steps; the blend_params pass through as raw fp32 tensors)
#   ple -> rtn --bits 4 -> assemble --act-bits 16 --natives optional --expert-bits 4 -> inspect
xenithium-server --model <bake> --tp 1 --card 0 --kv int8-v4 --slots 4 --context 262144 --kv-pool-tokens auto
```

The server detects the LastKV config and logs `LastKV: KV lending, the Tier-2 KV spill and drafters are off`. Limits of
this version:

- one card (`--tp 1`); split heads; 16 q / 2 kv heads; KV int8, int8-v4 or bf16;
- no MTP / DFlash drafter, no KV lending, no Tier-2 KV spill (`--kv-spill-dir`; both move pool pages only);
- prefill pieces of at most `lastkv_chunk_size` (2048) rows (the server caps `--prefill-chunk`).

The prefix cache works as for Qwen4: a snapshot also carries the slot's whole consumer ring (sink and window pages of the 9
consumers, 36 MiB at int8-v4: 99 MiB a snapshot instead of 63), restores put it back, and a fork copies only the
consumers' compressed keys' pages (their K / V come with the ring). `xenithium-probe prefix` passes bit for bit (restore
after 3,000 other tokens over the slot, fork, restore inside a chunk, restore after the slot decoded past it, live
resume) at resume points 4,096 and 10,240.

`XEN_LASTKV=0` runs the same bake as a plain Qwen4 (every QSA layer keeps its whole K / V; the adapters are unused):
the control for any comparison.

## Checks

- `xenithium-test-qsa-lastkv`: the consumer attention on synthetic caches (int8-v4, int8, bf16; decode rows before the
  donor zone, with donor keys, after the ring wrapped; a 64-row prefill batch at both tilings) against a host reference
  of LastKV's arithmetic, a control that scores the donor zone as own (must fail), run-to-run identity.
- `tools/lastkv_ref/lastkv_ref.py`: transformers' Qwen4Exp on the CPU with LastKV's consumer attention patched in
  (LastKV's own adapter code, copied), writing `xenithium-probe model --lp-ref` / `cmp-hidden` files. `--lastkv on|own|off`
  (own = the same arithmetic with every key own: LastKV's effect apart from numerics).

On a 32-layer view of the bake (7 consumers) over 4,096 and 10,240 tokens, the engine with LastKV on matches the
reference with LastKV on as closely as the two do with LastKV off (KL 0.025 / 0.030 against 0.025 / 0.029, int4
weights vs bf16), including after the ring wrapped (top-1 agreement 69.9 % on vs on, 70.5 % off vs off, 56.2 % crossed).

On the whole model (40 layers, int4 bake vs the bf16 reference, 10,240 tokens): KL 0.030 with LastKV on and 0.030 with
it off, top-1 agreement 91.3 % / 91.1 %; LastKV's own cost in ppl is the same in both (reference +2.4 %, engine +2.3 %
over `XEN_LASTKV=0`), so it is the method's, not the port's. The prefill -> decode handoff (second-half ppl after a
prefill vs after steps) is within 0.1 % at 4K to 48K tokens.

## Measured on one B70 (the whole bake, int8-v4 KV, no drafter)

`xenithium-bench run --suite standard` (31 Dec 2026, the first version of the kernels):

| | `XEN_LASTKV=0` (same bake, base attention) | LastKV |
|---|---|---|
| single-stream decode | 145 tok/s | 135 tok/s (-7 %) |
| total decode at 1 / 4 / 16 streams | 143 / 374 / 366 tok/s | 134 / 342 / 335 tok/s |
| decode at 32K / 105K tokens deep | 138 / 135 tok/s | 127 / 124 tok/s |
| agent turns 2+, TTFT | 174 ms (prefix cache) | 3,375 ms (no prefix cache in that version; now 202 ms, below) |
| answer quality (34 checkable questions) | 100 % | 100 % |
| KV pool, 16 slots x 262,144 tokens, `--kv-pool-tokens auto` | 1,256,192 tokens in 10.20 GiB (VRAM-bound) | 4,194,304 tokens (every slot's whole context) in 6.22 GiB |

Prefill, `xenithium-bench run --scenario decode,deep-decode` (1 Jan 2027, 4 slots x 131,072, cold TTFT of the document;
the first version's kernels and the current ones on the same binary by the switches, B / C / B):

| cold TTFT | `XEN_LASTKV=0` | LastKV, first kernels | LastKV, XMX kernels | LastKV, + 256-row batches |
|---|---|---|---|---|
| 31,365 tokens | 3,318 ms (9,455 tok/s) | 5,743 ms (58 %) | 4,066 ms (82 %) | 3,924 ms (85 %) |
| 105,006 tokens | 11,459 ms (9,166 tok/s) | 20,367 ms (56 %) | 14,222 ms (81 %) | 13,570 ms (84 %) |

The last column: LastKV's prefill attention runs 256-row batches (the base's default stays 64; `XEN_QSA_PF_BATCH`
overrides both). A consumer adds ~10 launches a batch (q_hi, the adapters, the donor attention, the fold), so the small
batches cost it more than the base; the partials take ~1.6 MB a row (~0.4 GB of scratch at 256 rows). The same bits (10K
prefill ppl 5.1223, KL 0.030326); the same card the same day at 64 rows: 4,131 / 14,366 ms.

Decode is the same with either kernel set (134 tok/s single stream, 126 / 123 tok/s at 32K / 109K deep; `XEN_LASTKV=0`
144 / 137 / 135). Of the remaining prefill gap about 4 points are LastKV's piece size: its prefill pieces stay at 2048
rows (a consumer reads the donor's K / V of earlier pieces only), the base's default is 4096 (`XEN_LASTKV=0` at 2048 rows:
8,004 instead of 8,307 tok/s at 128K).

Decode steps after the 1 Jan 2027 decode changes (the fold's loops unrolled, the donor attention a work-group per kv
group in decode steps; the same bits: 10K ppl 5.1334, KL vs the CPU oracle 0.030978, unchanged):

| | `XEN_LASTKV=0` | LastKV before | LastKV now |
|---|---|---|---|
| `xenithium-probe` 1-row graph step at 10K | 7.14 ms | 7.80 ms | 7.72 ms |
| server decode at 32K deep (`deep-decode`) | 137 tok/s (7.27 ms) | 126 tok/s (7.95 ms) | 127 tok/s (7.90 ms) |
| server decode at 109K deep | 135 tok/s (7.43 ms) | 123 tok/s (8.14 ms) | 124 tok/s (8.09 ms) |

Tried and dropped (slower): one wide launch for the adapters' products of a step (7.79 / 8.00 ms), and the adapters and
the donor attention on a second queue beside the base attention inside the step graph (8.27 ms: the graph with two
branches costs more than the overlap saves). What remains is chains of small dependent launches per consumer layer
(the adapters' products ~40 us, the donor attention ~12 us, the fold ~7 us a step).

LastKV adds work (q_hi and the output adapters, 512-dim keys and values in the donor zone, whose share of the
selection grows with the context: ~1/3 at 10K, most of it at 128K); it saves KV memory, not time per request. At 16
slots x 256K the base fits 4 whole-context requests at once, LastKV all 16 with VRAM to spare (~7M tokens would fit).

Prefix cache (`xenithium-bench run --scenario turns,deep-decode`, 1 Jan 2027, prefix cache on with its defaults, 8 GiB):

| | `XEN_LASTKV=0` | LastKV |
|---|---|---|
| agent session (16K document, 6 turns), TTFT of turns 2+ (median) | 173 ms | 202 ms |
| the same 31K / 105K document again (cache hit), TTFT | 38.7 / 52.4 ms | 42.7 / 58.0 ms |
| snapshots in the store | 129 of 63.4 MiB | 82 of 99.3 MiB |

Remaining work:

- **Decode** (-7.5 % at 10K, -8 % at 109K deep): chains of small dependent launches per consumer layer. The
  bit-identical changes left are worth ~0.2-0.3 % each; closing most of the gap needs one fused consumer kernel per
  step (a larger rewrite).
- **Prefill** (15-16 %): at 32K, per prefill, the donor attention ~325 ms, the fold ~145 ms (bound by reading the
  partials), the adapters' products ~155 ms, the q_hi / gate / code kernels ~120 ms; ~4 points are the 2048-row
  pieces.
- KV lending and the Tier-2 spill for the ring; later, more than one card, and drafters.
