// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).

#include "xenithium/arch/qwen38/dense_hint.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/arch/qwen38/qsa.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace xenithium::arch::qwen38 {

QsaSet QsaSet::from(const load::DenseStore &dense, const Config &cfg, int cards, kernels::QsaKv kv, kernels::QsaKvSplit split) {
  if (cfg.head_dim != kernels::kQsaDim || cfg.idx_head_dim != kernels::kQsaIdxDim || cfg.idx_heads != kernels::kQsaIdxHeads ||
      cfg.idx_kv_heads != 1 || cfg.idx_compress != kernels::kQsaCompress || cfg.idx_budget != kernels::kQsaTopBlocks * kernels::kQsaCompress ||
      static_cast<int>(cfg.partial_rotary * cfg.head_dim + 0.5) != kernels::kQsaRot || cfg.output_gate != "sigmoid")
    throw std::runtime_error("qwen38 qsa: the kernels are built for head_dim 256, rotary 64, indexer 4 x 128 / compress 4 / budget 2048, "
                             "sigmoid output gate");
  const bool lkv = cfg.lastkv_on();
  if (lkv && (cards != 1 || split != kernels::QsaKvSplit::heads || cfg.q_heads != 16 || cfg.kv_heads != 2))
    throw std::runtime_error("qwen38 qsa: LastKV (donor layer " + std::to_string(cfg.lastkv.donor) + ", " + std::to_string(cfg.lastkv.consumers.size()) +
                             " consumers) runs on one card with 16 q / 2 kv heads in this build; XEN_LASTKV=0 runs the checkpoint as a "
                             "plain Qwen4 (every QSA layer keeps its whole K / V)");
  if (lkv && kv != kernels::QsaKv::i8v4 && kv != kernels::QsaKv::i8 && kv != kernels::QsaKv::bf16)
    throw std::runtime_error("qwen38 qsa: LastKV reads int8, int8-v4 or bf16 KV");
  QsaSet g;
  g.shape = kernels::QsaShape{cfg.hidden, cfg.q_heads, cfg.kv_heads, cards, 0, static_cast<float>(cfg.rms_eps), kv, split};
  // XEN_KV_FP4_QAT=1 (qwen4_moe only: the checkpoint trained with QAT NVFP4 K / V) = the FP4 round-trip in prep before
  // the store, for the target's layers and the MTP layer (mtp_shape copies this shape). Off by default until a KL A/B on
  // the cards; refused on a qwen4_exp checkpoint (not trained that way).
  if (const char *e = std::getenv("XEN_KV_FP4_QAT"); e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0)) {
    if (cfg.family != Family::qwen4_moe) throw std::runtime_error("qwen38 qsa: XEN_KV_FP4_QAT=1 is for Qwen4 (qwen4_moe) checkpoints, trained with QAT NVFP4 K / V");
    g.shape.fp4_qat = true;
  }
  for (int c = 0; c < cards; ++c)
    if (!kernels::qsa_heads_built(g.shape_of(c)))
      throw std::runtime_error("qwen38 qsa: " + std::to_string(cfg.q_heads) + " q / " + std::to_string(cfg.kv_heads) + " kv heads on " +
                               std::to_string(cards) + " card(s)" + (split == kernels::QsaKvSplit::tokens ? " with the KV split by tokens" : "") +
                               ": no attention kernel instance (built: 12 q per kv head on 1 / 2 / 4 cards, 8 q per kv head on 1 / 2 cards)");
  g.w.assign(static_cast<size_t>(cards), std::vector<kernels::QsaWeights>(static_cast<size_t>(cfg.layers)));
  for (int l = 0; l < cfg.layers; ++l) {
    if (!cfg.full_attention[l]) continue;
    g.layers.push_back(l);
    for (int c = 0; c < cards; ++c) {
      const auto s = g.shape_of(c);
      const std::string L = std::string(kPrefix) + "layers." + std::to_string(l) + ".self_attn.";
      auto raw = [&](const std::string &t) { return reinterpret_cast<const kernels::qsa_bf16 *>(dense.at(c, L + t).ptr); };
      kernels::QsaWeights w;
      // read once a step among the other layers' weights: their 1-8-row loads past L2 (kernels::DenseL2; on an
      // integrated GPU the large ones through L2: streamed_for, dense_hint.hpp)
      const bool igpu = card_integrated(dense.fabric().ze_device(static_cast<size_t>(c)));
      w.qkv = streamed_for(dense.at(c, L + "q_proj.weight").dense(), igpu);
      w.idx = streamed_for(dense.at(c, L + "indexer.index_qk_proj.weight").dense(), igpu);
      w.o = streamed_for(dense.at(c, L + "o_proj.weight").dense(), igpu);
      w.q_norm = raw("q_norm.weight");
      w.k_norm = raw("k_norm.weight");
      w.iq_norm = raw("indexer.q_layernorm.weight");
      w.ik_norm = raw("indexer.k_layernorm.weight");
      if (dense.at(c, L + "q_proj.weight").rows != s.qkv_n() || w.qkv.n != s.qkv_n() || w.idx.n != s.idx_n() ||
          w.idx.kind != kernels::DenseKind::bf16 || w.o.n != s.hidden || w.o.k != s.o_k())
        throw std::runtime_error("qwen38 qsa: unexpected shapes for layer " + std::to_string(l) + " (q_proj needs k and v appended)");
      g.w[c][l] = w;
    }
  }
  if (lkv) {  // the consumers' adapters: blend_params.<name>[consumer index], fp32 as stored (replicated, raw)
    const auto &k = cfg.lastkv;
    g.lastkv = std::make_shared<std::vector<std::vector<kernels::QsaLastKv>>>(static_cast<size_t>(cards),
                                                                            std::vector<kernels::QsaLastKv>(static_cast<size_t>(cfg.layers)));
    g.lastkv_donor = k.donor;
    const int Q = cfg.q_heads, R = k.dyn_rank, D = cfg.head_dim, rot = kernels::kQsaRot, nope = D - rot;
    for (int c = 0; c < cards; ++c)
      for (size_t ci = 0; ci < k.consumers.size(); ++ci) {
        const int l = k.consumers[ci];
        if (l >= cfg.layers) continue;  // a truncated view
        auto at = [&](const char *name, size_t per) {
          return reinterpret_cast<const float *>(dense.at(c, std::string("blend_params.") + name).ptr) + ci * per;
        };
        kernels::QsaLastKv &x = (*g.lastkv)[static_cast<size_t>(c)][static_cast<size_t>(l)];
        x.rope_a = at("mk_rope_a_hi", 2 * 2 * (rot / 2));
        x.rope_b = at("mk_rope_b_hi", 2 * 2 * (rot / 2));
        x.mk_nope = at("mk_nope_hi", static_cast<size_t>(2 * nope) * 2 * nope);
        x.mv = at("mv_hi", static_cast<size_t>(2 * D) * 2 * D);
        x.dynq_w1 = at("dynq_w1", static_cast<size_t>(Q) * nope * R);
        x.dynq_w3 = at("dynq_w3", static_cast<size_t>(Q) * nope * R);
        x.dynq_w2 = at("dynq_w2", static_cast<size_t>(Q) * R * 2 * nope);
        x.dyno_w1 = at("dyno_w1", static_cast<size_t>(Q) * 2 * D * R);
        x.dyno_wq = at("dyno_wq", static_cast<size_t>(Q) * nope * R);
        x.dyno_w2 = at("dyno_w2", static_cast<size_t>(Q) * R * D);
        x.rank = R;
        x.window = k.chunk;
        x.sink = k.sink;
        g.w[c][l].lastkv = &x;
      }
  }
  return g;
}

void QsaSet::set_lastkv_donor(int card, const kernels::QsaCache &donor) const {
  if (!lastkv) return;
  for (auto &x : (*lastkv)[static_cast<size_t>(card)])
    if (x.rank > 0) x.donor = donor;
}

}  // namespace xenithium::arch::qwen38
