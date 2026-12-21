#include "xenithium/arch/nemochonk/serve.hpp"
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/host_mem.hpp"
#include <sycl/sycl.hpp>
#include "placement.hpp"
#include "experts.hpp"
#include "prefill.hpp"
#include "staging.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include <cstdio>
#include <filesystem>
#include "gdp.hpp"
#include "mtp_experts.hpp"
namespace xenithium::arch::nemochonk {
namespace {
constexpr double snapshot_gib(bool mtp) {
  return ::xenithium::nemochonk::snapshot_floats(mtp) * sizeof(float) / 1073741824.;
}
KvMode parse_kv(const std::string &kv) {
  if (kv == "int4")
    return KvMode::int4;
  if (kv == "int8-v4")
    return KvMode::int8_v4;
  return KvMode::fp16;
}
int snapshots(const serve::Options &o) {
  if (!o.prefix_cache)
    return 0;
  const double size = snapshot_gib(!o.mtp.empty());
  if (!(o.prefix_cache_gib >= size))
    throw serve::OptionError("NemoChonk needs at least 31 MiB for a snapshot");
  return int(std::min(128., o.prefix_cache_gib / size));
}
std::string resolve_mtp_dir(const serve::Options &o) {
  if (!o.mtp.empty())
    return o.mtp;
  if (o.drafter != 0) {
    const auto cand = std::filesystem::path(o.model_dir) / "mtp";
    if (std::filesystem::exists(cand / "mtp-dense.safetensors") &&
        std::filesystem::exists(cand / "mtp-experts-mxfp4.safetensors"))
      return cand.string();
  }
  return {};
}

void check(const serve::Options &o) {
  if ((o.tp != 2 && o.tp != 4) || o.card != 0)
    throw serve::OptionError("NemoChonk requires --tp 2 or --tp 4 with --card 0");
  if (o.kv != "fp16" && o.kv != "int8-v4" && o.kv != "int4")
    throw serve::OptionError("NemoChonk supports --kv fp16, int8-v4 or int4");
  if (o.slots < 1 || o.slots > kMaxSlots || !context_supported(o.context, 128))
    throw serve::OptionError("NemoChonk needs --slots 1..8 and --context 128..1048576");
  if (o.slots > 1 && o.graphs)
    throw serve::OptionError("NemoChonk multi-slot (--slots > 1) requires --graphs 0");
  if (!resolve_mtp_dir(o).empty() && (o.mtp_depth < 1 || o.mtp_depth > 3 || o.lookup))
    throw serve::OptionError("NemoChonk MTP needs --mtp-depth 1..3 --lookup 0");
  if ((o.drafter != 0 && o.drafter != 1) || !o.drafter_model.empty() || o.prefill_graphs ||
      (o.prefill_chunk && o.prefill_chunk != 128 && o.prefill_chunk != 1024 && o.prefill_chunk != 4096))
    throw serve::OptionError("NemoChonk supports --drafter 0|1 --prefill-chunk 128, 1024 or 4096, plus optional --vision / "
                             "--vision-cpu, --kv-spill-dir, --copy-lookup. No external drafter.");
  if (o.kv_pool_tokens > 0 && o.kv_pool_tokens != o.context * o.slots)
    throw serve::OptionError("NemoChonk has fixed per-slot KV caches of --context * --slots tokens");
}
class Backend final : public serve::Backend {
  ::xenithium::nemochonk::Model model_;
  std::unique_ptr<PixtralVisionStore> vision_store_;
  std::unique_ptr<PixtralMediaHook> media_hook_;

public:
  explicit Backend(const serve::Options &o)
      : model_(o.model_dir, int(o.context), snapshots(o), o.graphs, resolve_mtp_dir(o),
               resolve_mtp_dir(o).empty() ? 0 : o.mtp_depth, parse_kv(o.kv), o.prefill_chunk, o.slots,
               o.copy_lookup != 0, o.tp) {
    if (!o.kv_spill_dir.empty()) {
      const uint64_t cap = o.kv_spill_gib > 0 ? static_cast<uint64_t>(o.kv_spill_gib * 1073741824.) : 0;
      std::string err;
      if (!model_.spill_init(o.kv_spill_dir, cap, &err))
        throw serve::OptionError("NemoChonk --kv-spill-dir failed: " + err);
      std::fprintf(stderr, "NemoChonk Tier-2 %s spill enabled: dir=%s cap=%.2f GiB (record@ctx=%.2f MiB)\n",
                   model_.spill_ephemeral() ? "RAM" : "NVMe", o.kv_spill_dir.c_str(), o.kv_spill_gib,
                   double(model_.spill_record_bytes(o.context)) / 1048576.);
    }
    if (o.vision != 0 || o.vision_cpu != 0) {
      const bool cpu_offload = (o.vision_cpu != 0);
      const std::string pack_dir = resolve_vision_pack_dir(o.vision_model, o.model_dir);
      auto enc = std::make_unique<PixtralVisionEncoder>(cpu_offload ? nullptr : model_.card0_queue(), pack_dir,
                                                        cpu_offload, o.threads);
      const PixtralStats vst = enc->stats();
      const int64_t max_pix = o.vision_max_pixels > 0 ? o.vision_max_pixels : int64_t(1540) * 1540;
      vision_store_ = std::make_unique<PixtralVisionStore>(std::move(enc), model_.vocab(), max_pix, o.vision_images);
      media_hook_ = std::make_unique<PixtralMediaHook>(*vision_store_);
      model_.set_vision_store(vision_store_.get());
      constexpr double G = 1073741824.0;
      std::fprintf(stderr,
                   "server: nemochonk pixtral vision %s (%d layers, %d bf16 + %d q8, GPU Card0 %.3f GiB, host RAM %.3f GiB, store %lld rows, pack %s, load %.2f s)\n",
                   cpu_offload ? "CPU offload" : "GPU card 0", vst.layers, vst.bf16_modules, vst.q8_modules,
                   vst.gpu_bytes / G, vst.host_bytes / G, static_cast<long long>(vision_store_->capacity_rows()),
                   pack_dir.c_str(), vst.load_seconds);
    }
  }
  ~Backend() override {
    // Detach & destroy GPU vision allocations BEFORE model_ destroys Card 0 SYCL queue.
    model_.set_vision_store(nullptr);
    media_hook_.reset();
    vision_store_.reset();
  }
  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 0.; }
  server::MediaHook *media() override { return media_hook_.get(); }
  bool layer_split() const { return true; }
  std::string drafter() const override { return model_.draft_depth(1) ? "mtp" : "none"; }
  std::vector<server::Device> devices() const override {
    std::vector<server::Device> result;
    for (auto &d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
      auto bytes = d.get_info<sycl::info::device::global_mem_size>();
      result.push_back(
          {d.get_info<sycl::info::device::name>(), bytes, 24, {}, d.get_info<sycl::info::device::driver_version>()});
    }
    return result;
  }
  void start(core::BatchEngine &engine, const text::Tokenizer &, bool warm) override {
    engine.set_warmup_pending(true);
    if (warm) {
      core::WarmRequest r;
      r.prompt = {1, 1};
      r.params.temperature = 0;
      r.params.max_tokens = 2;
      r.params.ignore_eos = true;
      engine.warm_up({{r}});
    }
    engine.set_warmup_pending(false);
  }
};
std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  check(o);
  constexpr double gib = 1073741824.;
  const std::string mtp_dir = resolve_mtp_dir(o);
  if (std::filesystem::exists(std::filesystem::path(cfg.dir()) / "trunk.safetensors")) {
    const KvMode kv_mode = parse_kv(o.kv);
    const double kv_per_tok = double(8 * cache_bytes(kv_mode));
    serve::MemPlan p;
    p.arch = "nemochonk";
    p.exact = false;
    p.cards = o.tp;
    p.slots = o.slots;
    p.card_gib = util::plan_free_gib();
    p.context = o.context;
    p.weights_gib = 49.8 / double(o.tp) + (mtp_dir.empty() ? 0.0 : 1.72 / double(o.tp)) +
                    (o.vision != 0 && o.vision_cpu == 0 ? 1.75 : 0.0);
    p.kv_gib = double(o.slots) * double(o.context) * kv_per_tok / gib +
               (mtp_dir.empty() ? 0.0 : double(o.slots) * double(o.context) * double(cache_bytes(kv_mode)) / gib);
    p.state_gib = double(o.slots) * snapshot_gib(false) / double(o.tp);
    p.scratch_gib = std::max(0.5, o.reserve_gib) + 0.65;
    p.prefix_gib = snapshots(o) * (snapshot_gib(!mtp_dir.empty()) + double(o.context) * kv_per_tok / (4. * gib));
    const auto host = util::host_mem();
    p.host_total_gib = host.total / gib;
    p.host_available_gib = host.available / gib;
    return serve::plan_json(p);
  }
  const auto placement = ::xenithium::nemochonk::plan_placement(cfg.dir(), mtp_dir);
  const int gpu = placement.gpu_blocks;
  const int cpu = 14 - gpu;
  serve::MemPlan p;
  p.arch = "nemochonk";
  p.exact = false;
  const KvMode kv_mode = parse_kv(o.kv);
  p.cards = 2;
  p.slots = o.slots;
  p.card_gib = util::plan_free_gib();
  p.context = o.context;
  p.kv_tokens = o.context * o.slots;
  p.weights_gib = std::max(placement.dense[0], placement.dense[1]) / gib;
  p.hot_experts = 2 * gpu * 512 + placement.hot[0] + placement.hot[1];
  p.experts_total = 28 * 512;
  p.moe_layers = 28;
  p.hot_gib = 2. * gpu * 792. / 1024 + std::max(placement.hot[0], placement.hot[1]) * (1632. / 512 / 1024);
  const double layer_kv = double(cache_bytes(kv_mode)) * double(o.context) * double(o.slots) / gib;
  p.kv_gib = 4 * layer_kv;
  p.state_gib = double(o.slots) * 16. * (24 * 64 * 128 + 3 * 16896) * 4 / gib;
  const int rows = std::max(kPrefillRows, ::xenithium::nemochonk::configured_prefill_rows());
  const bool shared = rows > kPrefillRows;
  const int expert_buffers = shared ? 1 : gpu;
  const int keep = ::xenithium::nemochonk::configured_stage_keep();
  const bool exchange = ::xenithium::nemochonk::configured_expert_switch();
  const int wide_ranks = placement.tp_experts && !exchange ? 2 : 1;
  p.scratch_gib = std::max(0.5, o.reserve_gib) + device_scratch(1, o.context, 4, gpu, cpu, 2, rows) / gib;
  // Count the prefill-only cache separately from always-resident decode experts.
  p.scratch_gib += cpu * ::xenithium::nemochonk::PrefillStage::cache_bytes(rows, keep) / gib;
  const int window = ::xenithium::nemochonk::configured_chunk(o.prefill_chunk);
  if (window >= 1024 && rows < window)
    p.scratch_gib += rows * 3. * 3072 * sizeof(float) / gib;
  if (cpu && ::xenithium::nemochonk::prefill_option("XEN_NEMO_STAGE"))
    p.scratch_gib += ::xenithium::nemochonk::PrefillStage::scratch(rows) / gib;
  if (::xenithium::nemochonk::prefill_option("XEN_NEMO_DENSE_A8"))
    p.scratch_gib += (shared ? 1. : 20.) * (placement.tp ? 2 : 1) *
                     (rows * 12288 + ((rows + 15) / 16 * 16) * 96 * sizeof(float)) / gib;
  if (::xenithium::nemochonk::prefill_option("XEN_NEMO_EXPERT_A8"))
    p.scratch_gib += expert_buffers * double(wide_ranks) * rows * 10 *
                     (4096 + 32 * sizeof(float)) / gib;
  if (::xenithium::nemochonk::prefill_option("XEN_NEMO_GDP_CHUNK"))
    p.scratch_gib += (shared ? 1. : 16.) * ::xenithium::nemochonk::gram_floats(rows) * sizeof(float) / gib;
  const int bin_rows = ::xenithium::nemochonk::configured_bin_rows();
  p.scratch_gib += expert_buffers * double(wide_ranks) * rows * 10 * (bin_rows - 4) * sizeof(int) / gib;
  if (exchange) {
    // One exchange tile and a four-row peer workspace per INT4 layer.
    const int activation = ::xenithium::nemochonk::prefill_option("XEN_NEMO_EXPERT_A8") ? 4096 + 128 : 0;
    const int route_bytes = 4096 * 6 + 768 * 4 + bin_rows * 4 + 4 + activation;
    const int peer_bytes = 4 * 10 * route_bytes + 4 * 768 * 4 + 4;
    p.scratch_gib += (::xenithium::nemochonk::Experts::exchange_tile + gpu * peer_bytes) / gib;
  } else {
    if (placement.tp_experts)
      p.scratch_gib += expert_buffers * 4. / 1024 * rows / kPrefillRows;
    if (placement.whole_experts)
      p.scratch_gib += expert_buffers * double(rows) * 10 * (4096 + 768 / 2) * sizeof(float) / gib;
  }
  const int remote_rows = placement.split_prefill ? 4 : rows;
  if (placement.tp)
    p.scratch_gib += (shared ? 1. : 20.) * (rows * 12288 * 4 + remote_rows * (6144 * 4 + 12288 * 2)) / gib;
  if (placement.tp_gdp) {
    // Wide stages keep one GDP pair alongside the normal projection pair.
    const double extra = shared ? rows * 18432 + remote_rows * 9216
                                : 16 * (rows * (18432 - 12288) + remote_rows * (9216 - 6144));
    p.scratch_gib += extra * sizeof(float) / gib;
  }
  p.scratch_gib += std::max(placement.hot_scratch[0], placement.hot_scratch[1]) / gib;
  // Host expert and embedding files are demand-paged rather than pinned.
  // Allow for loader staging, two CPU expert workspaces and pipeline transfers.
  p.host_other_gib = 2. * cpu * 2 * 816. / 1024 + 1.5 + 0.125;
  if (cpu && ::xenithium::nemochonk::prefill_option("XEN_NEMO_STAGE"))
    p.cold_gib += 4. * ::xenithium::nemochonk::PrefillStage::slab_bytes(rows) / gib;
  if (!o.mtp.empty()) {
    // Conservative maxima on card 1, plus three rollback prefixes per card.
    using ::xenithium::nemochonk::MtpExperts;
    if (MtpExperts::enabled()) {
      p.weights_gib += 2. * MtpExperts::stack_bytes / gib;
      p.scratch_gib += MtpExperts::scratch_bytes / gib;
    }
    // Both placements stage the full sidecar for checksum verification.
    p.kv_gib += layer_kv;
    p.state_gib += 1.5 * snapshot_gib(false);
    p.host_other_gib += 1872648192. / gib;
    // The draft reuses the owner's attention and block slots in wide
    // mode. Its embedding, concat, residual and history remain private.
    p.scratch_gib += shared ? (rows * 3072. * 18 + 2 * 3072 * sizeof(float)) / gib
                            : 0.0625 * rows / kPrefillRows;
  }
  if (o.vision != 0 && o.vision_cpu == 0) {
    p.weights_gib += 1.75;  // Card 0 Pixtral Q8-g128 + BF16 outlier locks
  }
  p.prefix_gib = snapshots(o) * snapshot_gib(!o.mtp.empty());
  const auto host = util::host_mem();
  p.host_total_gib = host.total / gib;
  p.host_available_gib = host.available / gib;
  return serve::plan_json(p);
}
} // namespace
serve::BackendEntry serve_entry() {
  return {"nemochonk",
          {"nemochonk"},
          [](const serve::Options &o, const model::ModelConfig &, std::string_view) -> std::unique_ptr<serve::Backend> {
            check(o);
            std::fprintf(stderr, "NemoChonk: %s indexer, FP32 recurrence, signed INT4 target overlays (slots=%d, kv=%s, ctx=%lld)\n",
                         o.kv == "int4" ? "FP8 E4M3" : "FP16", o.slots, o.kv.c_str(), static_cast<long long>(o.context));
            return std::make_unique<Backend>(o);
          },
          plan,
          {}};
}
} // namespace xenithium::arch::nemochonk
