# LastKV-Qwen4 on one Arc Pro B70 (preview)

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

## Kernels

`qsa_lastkv_attention` (kernels/attention/qsa.hpp) runs after the consumer's prep / score / select, for decode steps
and prefill batches alike:

1. `qsa_lastkv_begin`: q_hi (rope part, Mk, dynamic q; the adapters as bf16 copies made once by
   `qsa_lastkv_prepare`) and the selection split into blocks wholly in the own zone, the block straddling the window's
   edge, and blocks wholly in the donor zone.
2. the base QSA attention (`attn_kv`, ESIMD / XMX, unchanged) over the own blocks, K / V through the ring table;
3. `qsa_lastkv_end`: the donor blocks on XMX (`lkv_donor`, b-line's attention reshaped for 512-dim keys and values),
   the straddling block in SIMT, the LSE fold of the three partial sets, Mv and the dynamic output adapter, the gate.

The positions below 3072 have no donor-zone key; there the consumer's output is bit-identical to `XEN_LASTKV=0`.

## Running

```bash
# bake (scripts/b70/bake.sh's steps; the blend_params pass through as raw fp32 tensors)
#   ple -> rtn --bits 4 -> assemble --act-bits 16 --natives optional --expert-bits 4 -> inspect
xenithium-server --model <bake> --tp 1 --card 0 --kv int8-v4 --slots 4 --context 262144 --kv-pool-tokens auto
```

The server detects the LastKV config and logs `LastKV: prefix cache, KV lending and drafters are off`. Limits of this
version:

- one card (`--tp 1`); split heads; 16 q / 2 kv heads; KV int8, int8-v4 or bf16;
- no MTP / DFlash drafter, no prefix-cache snapshots, no KV lending or spill (the ring is position-bound);
- prefill pieces of at most `lastkv_chunk_size` (2048) rows (the server caps `--prefill-chunk`).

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

## Measured on one B70 (the whole bake, int8-v4 KV, no drafter, `xenithium-bench run --suite standard`)

| | `XEN_LASTKV=0` (same bake, base attention) | LastKV |
|---|---|---|
| single-stream decode | 145 tok/s | 135 tok/s (-7 %) |
| total decode at 1 / 4 / 16 streams | 143 / 374 / 366 tok/s | 134 / 342 / 335 tok/s |
| prefill at 2K / 32K / 128K tokens | 8,831 / 9,467 / 9,130 tok/s | 7,060 / 5,493 / 5,114 tok/s (80 / 58 / 56 %) |
| decode at 32K / 105K tokens deep | 138 / 135 tok/s | 127 / 124 tok/s |
| agent turns 2+, TTFT | 174 ms (prefix cache) | 3,375 ms (no prefix cache) |
| answer quality (34 checkable questions) | 100 % | 100 % |
| KV pool, 16 slots x 262,144 tokens, `--kv-pool-tokens auto` | 1,256,192 tokens in 10.20 GiB (VRAM-bound) | 4,194,304 tokens (every slot's whole context) in 6.22 GiB |

LastKV adds work (q_hi and the output adapters, 512-dim keys and values in the donor zone, whose share of the
selection grows with the context: ~1/3 at 10K, most of it at 128K); it saves KV memory, not time per request. At 16
slots x 256K the base fits 4 whole-context requests at once, LastKV all 16 with VRAM to spare (~7M tokens would fit).

Planned: the prefill (prefill pieces of 4096 with the window rule kept per 2048, the donor attention and the adapters as
larger XMX GEMMs; target ~90 % of the base), the decode (fewer, fused launches per consumer; target within ~3 %), and
prefix-cache snapshots (a slot's ring pages with the donor's and the compressed keys' pages).
