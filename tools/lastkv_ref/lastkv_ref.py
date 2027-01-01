#!/usr/bin/env python3
# Apache-2.0 (see LICENSE, NOTICE). LastKV-Qwen4 reference for the B-Line port (docs/lastkv-qwen4.md).
"""LastKV-Qwen4 (ZefanCai/LastKV-Qwen4-Preview) reference: transformers' Qwen4Exp on the CPU with the LastKV consumer
attention patched in, teacher-forced over token chunks, written in the formats of tools/qwen4_ref (XLP1 log-probs for
`xenithium-probe model --lp-ref`, XMH1 hidden states for `cmp-hidden`).

  ref --model DIR --tokens tok.bin --lp ref.xlp [--hidden ref.xmh] [--lastkv on|off] [--layers-out 3,27,31 --layer-out x.npz]
      --lastkv on (default): the 9 consumer QSA layers attend as LastKV's `sliding_1c` (below); own: the same code with
      every selected key in the own zone (on vs own = LastKV's effect alone, the same arithmetic); off: transformers' own
      QSA attention (the checkpoint as a plain Qwen4, bf16 eager numerics).
  tokens / cmp-hidden / truncate: tools/qwen4_ref/qwen4_ref.py's (same file formats).

The consumer attention (layer c, query position p, its own indexer's selection S, scale 256^-0.5), as LastKV's
qwen4_multizone_fp32_reference (lastkv/models/qwen4/qwen4_lastkv_modes.py) with prev_chunk_mode sliding_1c:
  own zone   j >= p - chunk + 1  or  j < sink   (chunk = lastkv_chunk_size 2048, sink = lastkv_sink_tokens 1024)
             score q . k_own[j], value v_own[j] (the q head's kv head), as base Qwen4
  donor zone the other j in S: score q_hi0 . k_don[j, kv 0] + q_hi1 . k_don[j, kv 1], values [v_don[j,0] | v_don[j,1]] (512)
             k_don / v_don = the donor layer's (27) cached K (normed + roped) / V at the same position
  one softmax over S; out = out_own + o_lin(out_don) + dyn(out_don, q), then the sigmoid gate and o_proj as base Qwen4.
q_hi and the output combine are LastKV's own _compute_adapter_q_don / _combine_adapter_out, copied verbatim below.
The sequence runs in chunk-aligned pieces (positions [k chunk, (k+1) chunk)) through one cache, as LastKV is trained and
served: a consumer before the donor sees the donor's K / V of earlier pieces only, and in sliding_1c every position of the
current piece is inside the own window, so no donor-zone key is ever missing (asserted).

Needs: transformers >= 5.26 with qwen4_exp, torch (CPU is enough), safetensors, numpy. Run with `python3 -I`.
"""
import argparse
import math
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "qwen4_ref"))
import qwen4_ref  # noqa: E402  (read_chunks, write_xlp, write_xmh, the other subcommands)


# ---- copied verbatim from LastKV lastkv/models/qwen4/qwen4_lastkv_modes.py (MIT), the xhdual + dyn branches ----
def _compute_adapter_q_don(q_bshd, layer_idx, blend_params, g_slice=None):
    import torch

    B, Q, Hq_loc, D = q_bshd.shape
    idx = blend_params.layer_to_idx[layer_idx]
    H = int(blend_params.num_kv_heads)
    G_loc = Hq_loc // H
    dt = q_bshd.dtype
    rope_d = int(blend_params.rope_dim)
    half_r = rope_d // 2
    nope_d = D - rope_d

    q_g = q_bshd.view(B, Q, H, G_loc, D).float()
    if getattr(blend_params, "k_norm_gain", None) is not None:
        q_eff = q_g * blend_params.k_norm_gain[idx].float().view(1, 1, H, 1, 1)
    else:
        q_eff = q_g
    q0, q1 = q_eff[..., :half_r], q_eff[..., half_r:rope_d]
    ah_oi = blend_params.mk_rope_a_hi[idx].float().transpose(0, 1).view(1, 1, H, 1, H, half_r)
    bh_oi = blend_params.mk_rope_b_hi[idx].float().transpose(0, 1).view(1, 1, H, 1, H, half_r)
    qp0 = q0.unsqueeze(4) * ah_oi + q1.unsqueeze(4) * bh_oi
    qp1 = -q0.unsqueeze(4) * bh_oi + q1.unsqueeze(4) * ah_oi
    mkn4 = blend_params.mk_nope_hi[idx].view(H, nope_d, H, nope_d)
    mkn_bmm = mkn4.permute(2, 3, 0, 1).reshape(H, nope_d, H * nope_d).to(dt)
    qn_in = q_eff[..., rope_d:].to(dt).permute(2, 0, 1, 3, 4).reshape(H, B * Q * G_loc, nope_d)
    qn_flat = (
        torch.bmm(qn_in, mkn_bmm).view(H, B, Q, G_loc, H * nope_d).permute(1, 2, 0, 3, 4).reshape(B, Q, Hq_loc, H * nope_d).float()
    )
    if getattr(blend_params, "use_dyn_adapter", False) and getattr(blend_params, "dynq_w2", None) is not None:
        q_nope_raw = q_bshd[..., rope_d:]
        qn_u = q_nope_raw * torch.rsqrt(q_nope_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)
        w1 = blend_params.dynq_w1[idx].to(dt)
        w3 = blend_params.dynq_w3[idx].to(dt)
        w2 = blend_params.dynq_w2[idx].to(dt)
        qn_u_b = qn_u.permute(2, 0, 1, 3).reshape(Hq_loc, B * Q, nope_d)
        h13 = torch.bmm(qn_u_b, torch.cat([w1, w3], dim=-1))
        h1_b, h3_b = h13.chunk(2, dim=-1)
        dq = torch.bmm(torch.nn.functional.silu(h1_b) * h3_b, w2).view(Hq_loc, B, Q, H * nope_d).permute(1, 2, 0, 3).float()
        qn_rms = torch.sqrt(qn_flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        qn_flat = qn_flat + torch.tanh(dq) * qn_rms
    qp_nope = qn_flat.view(B, Q, H, G_loc, H, nope_d)
    q_hi = torch.cat([qp0, qp1, qp_nope], dim=-1).reshape(B, Q, Hq_loc, H, D).to(dt)
    return q_hi[:, :, :, 0, :].contiguous(), q_hi[:, :, :, 1, :].contiguous(), True


def _combine_adapter_out(out_own, out_don0, out_don1, q_bshd, layer_idx, blend_params, is_xhdual, g_slice=None):
    import torch

    B, Q, Hq_loc, D = out_own.shape
    dt = out_own.dtype
    idx = blend_params.layer_to_idx[layer_idx]
    H = int(blend_params.num_kv_heads)
    G_loc = Hq_loc // H
    out_hi = torch.cat([out_don0, out_don1], dim=-1)
    mv_bmm = blend_params.mv_hi[idx].view(H * D, H, D).permute(1, 0, 2).to(dt)
    oh_in = out_hi.to(dt).view(B, Q, H, G_loc, H * D).permute(2, 0, 1, 3, 4).reshape(H, B * Q * G_loc, H * D)
    o_lin = torch.bmm(oh_in, mv_bmm).view(H, B, Q, G_loc, D).permute(1, 2, 0, 3, 4).reshape(B, Q, Hq_loc, D).float()
    comb = out_own.float() + o_lin
    if getattr(blend_params, "use_dyn_adapter", False) and getattr(blend_params, "dyno_w2", None) is not None:
        oh_u = out_hi * torch.rsqrt(out_hi.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)
        qn_raw = q_bshd[..., int(blend_params.rope_dim):]
        qn_u = qn_raw * torch.rsqrt(qn_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)
        w1 = blend_params.dyno_w1[idx].to(dt)
        wq = blend_params.dyno_wq[idx].to(dt)
        w2 = blend_params.dyno_w2[idx].to(dt)
        g1 = torch.nn.functional.silu(torch.bmm(oh_u.permute(2, 0, 1, 3).reshape(Hq_loc, B * Q, H * D), w1))
        gq = torch.bmm(qn_u.permute(2, 0, 1, 3).reshape(Hq_loc, B * Q, qn_u.size(-1)), wq)
        do = torch.bmm(g1 * gq, w2).view(Hq_loc, B, Q, D).permute(1, 2, 0, 3).float()
        ol_rms = torch.sqrt(o_lin.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        comb = comb + torch.tanh(do) * ol_rms
    return comb.to(dt)
# ---- end of the verbatim copy ----


def load_blend_params(model_dir, tcfg):
    from safetensors.torch import load_file

    path = os.path.join(model_dir, getattr(tcfg, "lastkv_alphas_path", "lastkv_alphas.safetensors"))
    t = {k.removeprefix("blend_params."): v for k, v in load_file(path).items()}
    consumers = sorted(int(c) for c in tcfg.lastkv_consumer_to_donor)
    bp = types.SimpleNamespace(**t)
    bp.layer_to_idx = {layer: i for i, layer in enumerate(consumers)}
    bp.num_kv_heads = tcfg.num_key_value_heads
    bp.num_q_heads = tcfg.num_attention_heads
    prf = getattr(tcfg, "partial_rotary_factor", None)
    if prf is None:
        prf = (getattr(tcfg, "rope_parameters", None) or {}).get("partial_rotary_factor")
    bp.rope_dim = int(round(tcfg.head_dim * float(prf)))
    bp.k_norm_gain = t.get("k_norm_gain")
    bp.use_cross_head_dual_donor = True
    bp.use_dyn_adapter = bool(getattr(tcfg, "lastkv_use_dyn_adapter", True))
    return bp, consumers


def consumer_attention(q, k_own, v_own, k_don, v_don, sel, p0, layer, bp, chunk, sink, scale, force_own=False):
    """q [B, Hq, Q, D] (positions p0..p0+Q-1), k_own / v_own [B, Hkv, KV, D] (positions 0..KV-1), k_don / v_don
    [B, Hkv, Kd, D] (the donor's cached positions 0..Kd-1), sel [B, 1, Q, KV] bool (the indexer's selection, causal).
    Returns the combined attention output [B, Q, Hq, D] before the gate (LastKV's sliding_1c, fp32 softmax)."""
    import torch

    B, Hq, Q, D = q.shape
    H, KV = k_own.shape[1], k_own.shape[2]
    G = Hq // H
    kd = k_don.shape[2]
    dev = q.device
    qpos = torch.arange(p0, p0 + Q, device=dev).view(1, 1, Q, 1)
    kpos = torch.arange(KV, device=dev).view(1, 1, 1, KV)
    own = (kpos >= qpos - chunk + 1) | (kpos < sink)
    if force_own:  # --lastkv own: the same arithmetic with every key in the own zone (the numerics control)
        own = torch.ones_like(own)
    far = sel & ~own
    if bool((far & (kpos >= kd)).any()):
        raise RuntimeError(f"layer {layer}: a donor-zone key past the donor's {kd} cached positions (pieces not chunk-aligned?)")
    q_bshd = q.transpose(1, 2)  # [B, Q, Hq, D]
    q_don0, q_don1, _ = _compute_adapter_q_don(q_bshd, layer, bp)
    kdz = torch.zeros((B, H, KV, D), dtype=torch.float32, device=dev)
    vdz = torch.zeros((B, H, KV, D), dtype=torch.float32, device=dev)
    kdz[:, :, :kd] = k_don.float()
    vdz[:, :, :kd] = v_don.float()
    s_own = torch.matmul(q.float(), k_own.float().repeat_interleave(G, dim=1).transpose(-1, -2))
    s_don = torch.matmul(q_don0.transpose(1, 2).float(), kdz[:, 0:1].transpose(-1, -2)) + torch.matmul(
        q_don1.transpose(1, 2).float(), kdz[:, 1:2].transpose(-1, -2))
    scores = torch.where(own, s_own, s_don) * scale
    scores = scores.masked_fill(~sel, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(sel, probs, torch.zeros_like(probs))
    p_own = torch.where(own, probs, torch.zeros_like(probs))
    p_don = torch.where(own, torch.zeros_like(probs), probs)
    dt = q.dtype
    out_own = torch.matmul(p_own, v_own.float().repeat_interleave(G, dim=1)).transpose(1, 2).to(dt)
    out_d0 = torch.matmul(p_don, vdz[:, 0:1]).transpose(1, 2).to(dt)
    out_d1 = torch.matmul(p_don, vdz[:, 1:2]).transpose(1, 2).to(dt)
    return _combine_adapter_out(out_own, out_d0, out_d1, q_bshd, layer, bp, True), int(far.sum()), int(sel.sum())


def patch_consumers(model, bp, consumers, donor, chunk, sink, stats, force_own=False):
    """Replace the forward of the consumer layers' Qwen4ExpTextAttention (transformers 5.27's body, the attention
    swapped for consumer_attention)."""
    import torch
    from transformers.masking_utils import build_attention_mask_from_topk
    from transformers.models.qwen4_exp import modeling_qwen4_exp as mq

    def fwd(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, gate = torch.chunk(self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = mq.apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
        topk_indices = self.indexer(hidden_states=hidden_states, position_embeddings=position_embeddings,
                                    attention_mask=attention_mask, cache=cache, **kwargs)
        mask = build_attention_mask_from_topk(self.config, topk_indices=topk_indices, query_states=query_states,
                                              kv_length=key_states.shape[-2])
        sel = mask if mask.dtype == torch.bool else torch.isfinite(mask) & (mask == 0)
        if sel.dim() == 3:
            sel = sel.unsqueeze(1)
        Q, KV = query_states.shape[2], key_states.shape[2]
        p0 = KV - Q
        dl = cache.layers[donor]
        k_don, v_don = (dl.keys, dl.values) if getattr(dl, "keys", None) is not None else (None, None)
        if k_don is None:
            k_don = key_states[:, :, :0]
            v_don = value_states[:, :, :0]
        out, nfar, nsel = consumer_attention(query_states, key_states, value_states, k_don, v_don, sel[:, :1], p0,
                                             self.layer_idx, bp, chunk, sink, self.scaling, force_own)
        stats[self.layer_idx] = (stats.get(self.layer_idx, (0, 0))[0] + nfar, stats.get(self.layer_idx, (0, 0))[1] + nsel)
        attn_output = out.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output), None

    layers = next(m for n, m in model.named_modules() if n.endswith("language_model.layers"))
    present = [c for c in consumers if c < len(layers)]  # a truncated view (qwen4_ref truncate) keeps the first N layers
    for c in present:
        layers[c].self_attn.forward = types.MethodType(fwd, layers[c].self_attn)
    return present


def cmd_ref(a):
    import numpy as np
    import torch
    from transformers import DynamicCache
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

    torch.set_grad_enabled(False)
    if a.threads:
        torch.set_num_threads(a.threads)
    model = Qwen4ExpForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map=None).eval()
    cfg = model.config
    tcfg = cfg.text_config
    hc, H = tcfg.hc_count, tcfg.hidden_size
    chunk, sink, donor = int(tcfg.lastkv_chunk_size), int(getattr(tcfg, "lastkv_sink_tokens", 0)), int(tcfg.lastkv_donor_layers[0])
    stats = {}
    if a.lastkv in ("on", "own"):
        bp, consumers = load_blend_params(a.model, tcfg)
        if donor >= tcfg.num_hidden_layers:
            sys.exit(f"--lastkv on: the donor layer {donor} is not in this {tcfg.num_hidden_layers}-layer view")
        present = patch_consumers(model, bp, consumers, donor, chunk, sink, stats, force_own=a.lastkv == "own")
        print(f"LastKV {a.lastkv}: donor {donor}, consumers {present} (of {consumers}), chunk {chunk}, sink {sink}")
    else:
        print("LastKV off: every QSA layer reads its own whole K / V (the full-KV control)")
    mixer = next(m for n, m in model.named_modules() if n.endswith("language_model.hyper_connection_mixer"))
    layers = next(m for n, m in model.named_modules() if n.endswith("language_model.layers"))
    want_layers = [int(x) for x in a.layers_out.split(",")] if a.layers_out else []
    cap = {}
    mixer.register_forward_pre_hook(lambda mod, args: cap.setdefault("pre_mixer", []).append(args[0].detach()))
    for li in want_layers:
        layers[li].register_forward_hook(
            lambda mod, args, out, li=li: cap.setdefault(f"layer{li}", []).append((out[0] if isinstance(out, tuple) else out).detach()))
    chunks = qwen4_ref.read_chunks(a.tokens)
    k = 32
    lp_rows, xmh, npz = [], [], {}
    piece = a.piece or chunk
    if piece % chunk and chunk % piece:
        sys.exit(f"--piece {piece}: must divide or be a multiple of lastkv_chunk_size {chunk}")
    for ci, toks in enumerate(chunks):
        cap.clear()
        cache = DynamicCache(config=cfg.get_text_config() if hasattr(cfg, "get_text_config") else tcfg)
        logits_parts = []
        for s in range(0, len(toks), piece):
            ids = torch.tensor([toks[s:s + piece]])
            out = model(input_ids=ids, cache=cache, use_cache=True)
            logits_parts.append(out.logits[0].float())
            cache = out.past_key_values if getattr(out, "past_key_values", None) is not None else cache
        logits = torch.cat(logits_parts, dim=0)
        lps = torch.log_softmax(logits, dim=-1)
        top_v, top_i = torch.topk(lps, k, dim=-1)
        picks = torch.argmax(logits, dim=-1).tolist()
        rows = []
        for j in range(len(toks)):
            target = toks[j + 1] if j + 1 < len(toks) else picks[j]
            rows.append((target, float(lps[j, target]), top_i[j].tolist(), top_v[j].tolist()))
        lp_rows.append(rows)
        h = torch.cat([x[0] for x in cap["pre_mixer"]], dim=0)
        if h.shape[-1] != hc * H:
            sys.exit(f"ref: the mixer's input is {tuple(h.shape)}, expected [T, {hc * H}]")
        xmh.append((toks, picks, h.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)))
        for li in want_layers:
            npz[f"chunk{ci}_layer{li}"] = torch.cat([x[0] for x in cap[f"layer{li}"]], dim=0).float().cpu().numpy()
        nll = -sum(r[1] for r in rows[:-1]) / max(1, len(rows) - 1)
        far = ", ".join(f"L{l} {f / max(1, n):.1%}" for l, (f, n) in sorted(stats.items()))
        print(f"chunk {ci}: {len(toks)} tokens in pieces of {piece}, ppl {float(np.exp(nll)):.4f}" + (f"; donor-zone share of selected keys: {far}" if far else ""), flush=True)
        stats.clear()
    qwen4_ref.write_xlp(a.lp, k, lp_rows)
    print(f"{a.lp}: top-{k} log-probs")
    if a.hidden:
        qwen4_ref.write_xmh(a.hidden, hc * H, xmh)
        print(f"{a.hidden}: the multi-stream state before the final mixer")
    if a.layer_out and npz:
        np.savez(a.layer_out, **npz)
        print(f"{a.layer_out}: layers {want_layers}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ref")
    s.add_argument("--model", required=True)
    s.add_argument("--tokens", required=True)
    s.add_argument("--lp", required=True)
    s.add_argument("--hidden")
    s.add_argument("--lastkv", choices=["on", "own", "off"], default="on",
                   help="on: LastKV; own: the consumers' arithmetic with every key own (numerics control); off: transformers' QSA")
    s.add_argument("--piece", type=int, default=0, help="tokens per forward (default lastkv_chunk_size; must divide it or be a multiple)")
    s.add_argument("--layers-out", default="")
    s.add_argument("--layer-out")
    s.add_argument("--threads", type=int, default=0)
    s.set_defaults(fn=cmd_ref)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
