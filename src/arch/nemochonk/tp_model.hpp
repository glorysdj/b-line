#pragma once
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/core/batch_engine.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace sycl {
inline namespace _V1 {
class queue;
}
} // namespace sycl

namespace xenithium::arch::nemochonk {
class PixtralVisionStore;
}

namespace xenithium::nemochonk {

struct TpConfig {
  std::string dir;
  int tp = 2;
  int context = 16384;
  int snapshots = 0;
  bool graphs = false;
  std::string mtp;
  int mtp_depth = 0;
  arch::nemochonk::KvMode kv = arch::nemochonk::KvMode::int8_v4;
  int chunk = 0;
  int slots = 1;
  bool copy_lookup = false;
};

class TpStepModel : public core::StepModel {
public:
  virtual void set_vision_store(const arch::nemochonk::PixtralVisionStore *store) = 0;
  virtual sycl::queue *card0_queue() = 0;
  virtual bool spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) = 0;
  virtual uint64_t spill_cap_bytes() const = 0;
  virtual size_t spill_record_bytes(int64_t tokens) const = 0;
  virtual void set_depth(int depth) = 0;
  virtual double draft_seconds() const = 0;
};

std::unique_ptr<TpStepModel> make_tp_model(const TpConfig &cfg);

} // namespace xenithium::nemochonk
