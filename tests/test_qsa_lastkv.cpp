// Gate for the LastKV-Qwen4 consumer attention (kernels/attention/qsa.hpp "LastKV consumers", qsa_lastkv.cpp,
// docs/lastkv-qwen4.md): qsa_lastkv_attention on synthetic caches against a host reference of LastKV's sliding_1c
// consumer (lastkv/models/qwen4/qwen4_lastkv_modes.py's fp32 reference with its bf16 rounding points, as
// tools/lastkv_ref/lastkv_ref.py runs it):
//   own zone   j > p - window or j < sink: q . k_own[j] (the consumer's K / V, read through the ring table)
//   donor zone the rest of the selection: q_hi0 . k_don[j, 0] + q_hi1 . k_don[j, 1], values [v_don0 | v_don1]
//   one softmax, out = bf16(out_own + o_lin + tanh(do) rms(o_lin)) x bf16(sigmoid(gate))
// Cases (each KV dtype: int8-v4, int8, bf16): decode rows (one launch per row, the base attention one tile per work-group)
// before the donor zone exists, with donor keys, and after the consumer's ring wrapped; a 64-row prefill batch with the
// base attention's prefill tiling (kQsaPfTiles) and with one tile. The selection always holds blocks of the sink, the
// window, the donor zone and the block straddling the window's edge. Bound: 3e-2 of max(|ref|, rms) per output row (bf16
// rounding chains, fp32 sums in another order, P as bf16 hi + lo on XMX). A control (the donor zone scored as own) must
// miss the bound, so the gate sees the donor path. Also: run-to-run bit-identical.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/kernels/attention/qsa.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }
float silu(float v) { return v / (1.f + std::exp(-v)); }
const char *kv_name(k::QsaKv kv) { return kv == k::QsaKv::i8 ? "int8" : kv == k::QsaKv::i8v4 ? "int8-v4" : "bf16"; }

constexpr int D = 256, HQ = 16, HKV = 2, G = 8, ROT = 64, NOPE = 192, QN = 384, OD = 512, R = 128;
constexpr int WIN = 2048, SINK = 1024, PAGE = 64, MAXPOS = 9216;

template <typename T>
T *dev(sycl::queue &q, const std::vector<T> &h) {
  T *p = sycl::malloc_device<T>(std::max<size_t>(h.size(), 1), q);
  if (!h.empty()) q.memcpy(p, h.data(), h.size() * sizeof(T)).wait();
  return p;
}
template <typename T>
T *zeros(sycl::queue &q, size_t n) {
  T *p = sycl::malloc_device<T>(std::max<size_t>(n, 1), q);
  q.memset(p, 0, std::max<size_t>(n, 1) * sizeof(T)).wait();
  return p;
}

// One layer's K / V per position and kv head in the stored form of a KV dtype, with the dequantised values.
struct KvData {
  k::QsaKv kv;
  std::vector<uint8_t> kraw, vraw;  // per (pos, h): kv_elem x 256 K bytes; V row bytes
  std::vector<float> ks, vs;        // per (pos, h): K scale; V scale (int8) or 8 bf16 group scales as floats (int8-v4)
  std::vector<float> kf, vf;        // dequantised [pos][h][256]
  size_t kb() const { return kv == k::QsaKv::bf16 ? 2 * D : D; }
  size_t vb() const { return kv == k::QsaKv::i8v4 ? D / 2 : kv == k::QsaKv::bf16 ? 2 * D : D; }
  void make(k::QsaKv t, std::mt19937 &g) {
    kv = t;
    const size_t n = static_cast<size_t>(MAXPOS) * HKV;
    kraw.assign(n * kb(), 0), vraw.assign(n * vb(), 0), ks.assign(n, 1.f), vs.assign(n * 8, 1.f), kf.assign(n * D, 0), vf.assign(n * D, 0);
    std::uniform_int_distribution<int> c8(-127, 127), c4(-8, 7);
    std::uniform_real_distribution<float> sk(0.004f, 0.012f), sv(0.01f, 0.1f);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t e = 0; e < n; ++e) {
      if (kv == k::QsaKv::bf16) {
        for (int d = 0; d < D; ++d) {
          const float kv1 = bfr(nd(g) * 0.7f), vv = bfr(nd(g));
          const uint16_t kbits = k::bf16_bits(kv1), vbits = k::bf16_bits(vv);
          std::memcpy(&kraw[e * kb() + 2 * d], &kbits, 2);
          std::memcpy(&vraw[e * vb() + 2 * d], &vbits, 2);
          kf[e * D + d] = kv1, vf[e * D + d] = vv;
        }
        continue;
      }
      ks[e] = sk(g);
      for (int d = 0; d < D; ++d) {
        const int c = c8(g);
        kraw[e * kb() + d] = static_cast<uint8_t>(static_cast<int8_t>(c));
        kf[e * D + d] = static_cast<float>(c) * ks[e];
      }
      if (kv == k::QsaKv::i8) {
        vs[e * 8] = sv(g) * 0.1f;  // (int8: one scale per (pos, head), kept in group 0)
        for (int d = 0; d < D; ++d) {
          const int c = c8(g);
          vraw[e * vb() + d] = static_cast<uint8_t>(static_cast<int8_t>(c));
          vf[e * D + d] = static_cast<float>(c) * vs[e * 8];
        }
      } else {  // int8-v4: two's complement nibbles (even dim low), a bf16 scale per 32 dims
        for (int gi = 0; gi < 8; ++gi) vs[e * 8 + gi] = bfr(sv(g));
        for (int d = 0; d < D; d += 2) {
          const int lo = c4(g), hi = c4(g);
          vraw[e * vb() + d / 2] = static_cast<uint8_t>((lo & 15) | ((hi & 15) << 4));
          vf[e * D + d] = static_cast<float>(lo) * vs[e * 8 + d / 32];
          vf[e * D + d + 1] = static_cast<float>(hi) * vs[e * 8 + (d + 1) / 32];
        }
      }
    }
  }
  // the cache's pools for `pages` physical pages with logical page lp of positions [0, upto) at phys(lp) (later positions
  // overwrite earlier ones, as a ring does)
  template <class Phys>
  void store(sycl::queue &q, int pages, int upto, Phys phys, k::QsaCache &c) const {
    std::vector<uint8_t> K(static_cast<size_t>(pages) * HKV * PAGE * kb(), 0), V(static_cast<size_t>(pages) * HKV * PAGE * vb(), 0);
    const size_t vsn = kv == k::QsaKv::i8v4 ? 4 : 1;  // floats per slot (int8-v4: 8 bf16)
    std::vector<float> KS(static_cast<size_t>(pages) * HKV * PAGE, 1.f), VS(static_cast<size_t>(pages) * HKV * PAGE * vsn, 1.f);
    for (int p = 0; p < upto; ++p)
      for (int h = 0; h < HKV; ++h) {
        const size_t e = static_cast<size_t>(p) * HKV + h, slot = (static_cast<size_t>(phys(p / PAGE)) * HKV + h) * PAGE + p % PAGE;
        std::memcpy(&K[slot * kb()], &kraw[e * kb()], kb());
        std::memcpy(&V[slot * vb()], &vraw[e * vb()], vb());
        KS[slot] = ks[e];
        if (kv == k::QsaKv::i8v4) {
          uint16_t b[8];
          for (int gi = 0; gi < 8; ++gi) b[gi] = k::bf16_bits(vs[e * 8 + gi]);
          std::memcpy(&VS[slot * 4], b, 16);
        } else {
          VS[slot] = vs[e * 8];
        }
      }
    c.k = dev(q, K), c.v = dev(q, V), c.ks = dev(q, KS), c.vs = dev(q, VS);
  }
};

struct Adapters {
  std::vector<float> ra, rb, mk, mv, q1, q3, q2, o1, oq, o2;
  void make(std::mt19937 &g) {
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float> &v, size_t n, float s) {
      v.resize(n);
      for (auto &x : v) x = nd(g) * s;
    };
    fill(ra, 2 * 2 * 32, 0.6f), fill(rb, 2 * 2 * 32, 0.6f);
    fill(mk, static_cast<size_t>(QN) * QN, 1.f / std::sqrt(192.f)), fill(mv, static_cast<size_t>(OD) * OD, 1.f / std::sqrt(512.f));
    fill(q1, static_cast<size_t>(HQ) * NOPE * R, 0.08f), fill(q3, static_cast<size_t>(HQ) * NOPE * R, 0.08f);
    fill(q2, static_cast<size_t>(HQ) * R * QN, 0.08f), fill(o1, static_cast<size_t>(HQ) * OD * R, 0.05f);
    fill(oq, static_cast<size_t>(HQ) * NOPE * R, 0.08f), fill(o2, static_cast<size_t>(HQ) * R * D, 0.08f);
  }
};

// The host reference of one row's attention (16 heads x 256) for position p over the selection `toks`.
std::vector<float> reference(int p, const std::vector<int> &toks, const float *q, const float *gate, const KvData &own, const KvData &don,
                             const Adapters &A, bool donor_as_own) {
  std::vector<float> out(static_cast<size_t>(HQ) * D);
  for (int hd = 0; hd < HQ; ++hd) {
    const int o = hd / G;
    const float *qh = q + static_cast<size_t>(hd) * D;
    // q_hi (as _compute_adapter_q_don)
    float qhi[2][D];
    for (int i = 0; i < 2; ++i)
      for (int d = 0; d < 32; ++d) {
        const float a = A.ra[(i * 2 + o) * 32 + d], b = A.rb[(i * 2 + o) * 32 + d];
        qhi[i][d] = bfr(qh[d] * a + qh[32 + d] * b);
        qhi[i][32 + d] = bfr(-qh[d] * b + qh[32 + d] * a);
      }
    double ss = 0;
    for (int kk = 0; kk < NOPE; ++kk) ss += static_cast<double>(qh[ROT + kk]) * qh[ROT + kk];
    const float inv = bfr(static_cast<float>(1.0 / std::sqrt(ss / NOPE + 1e-6)));
    float qnu[NOPE], qn[QN], a13[R];
    for (int kk = 0; kk < NOPE; ++kk) qnu[kk] = bfr(qh[ROT + kk] * inv);
    for (int f = 0; f < QN; ++f) {
      double acc = 0;
      for (int kk = 0; kk < NOPE; ++kk) acc += static_cast<double>(bfr(A.mk[static_cast<size_t>(f) * QN + o * NOPE + kk])) * qh[ROT + kk];
      qn[f] = bfr(static_cast<float>(acc));
    }
    for (int c = 0; c < R; ++c) {
      double h1 = 0, h3 = 0;
      for (int kk = 0; kk < NOPE; ++kk) {
        h1 += static_cast<double>(qnu[kk]) * bfr(A.q1[(static_cast<size_t>(hd) * NOPE + kk) * R + c]);
        h3 += static_cast<double>(qnu[kk]) * bfr(A.q3[(static_cast<size_t>(hd) * NOPE + kk) * R + c]);
      }
      a13[c] = bfr(bfr(silu(bfr(static_cast<float>(h1)))) * bfr(static_cast<float>(h3)));
    }
    double sq = 0;
    for (int f = 0; f < QN; ++f) sq += static_cast<double>(qn[f]) * qn[f];
    const float rms = static_cast<float>(std::sqrt(sq / QN + 1e-6));
    for (int f = 0; f < QN; ++f) {
      double dq = 0;
      for (int c = 0; c < R; ++c) dq += static_cast<double>(a13[c]) * bfr(A.q2[(static_cast<size_t>(hd) * R + c) * QN + f]);
      qhi[f / NOPE][ROT + f % NOPE] = bfr(qn[f] + std::tanh(bfr(static_cast<float>(dq))) * rms);
    }
    // the scores, one softmax, the zones' outputs
    std::vector<double> sc(toks.size());
    std::vector<char> isown(toks.size());
    double mx = -1e300;
    for (size_t t = 0; t < toks.size(); ++t) {
      const int j = toks[t];
      isown[t] = donor_as_own || j > p - WIN || j < SINK;
      double s = 0;
      if (isown[t]) {
        const float *kr = &own.kf[(static_cast<size_t>(j) * HKV + o) * D];
        for (int d = 0; d < D; ++d) s += static_cast<double>(qh[d]) * kr[d];
      } else {
        const float *k0 = &don.kf[(static_cast<size_t>(j) * HKV + 0) * D], *k1 = &don.kf[(static_cast<size_t>(j) * HKV + 1) * D];
        for (int d = 0; d < D; ++d) s += static_cast<double>(qhi[0][d]) * k0[d] + static_cast<double>(qhi[1][d]) * k1[d];
      }
      sc[t] = s / 16.0;
      mx = std::max(mx, sc[t]);
    }
    double L = 0;
    for (auto &s : sc) L += (s = std::exp(s - mx));
    double oo[D] = {}, od[OD] = {};
    for (size_t t = 0; t < toks.size(); ++t) {
      const int j = toks[t];
      const double pj = sc[t] / L;
      if (isown[t]) {
        const float *vr = &own.vf[(static_cast<size_t>(j) * HKV + o) * D];
        for (int d = 0; d < D; ++d) oo[d] += pj * vr[d];
      } else {
        for (int i = 0; i < 2; ++i) {
          const float *vr = &don.vf[(static_cast<size_t>(j) * HKV + i) * D];
          for (int d = 0; d < D; ++d) od[i * D + d] += pj * vr[d];
        }
      }
    }
    // _combine_adapter_out
    float own_o[D], oh[OD], ohu[OD], ol[D], gg[R];
    for (int d = 0; d < D; ++d) own_o[d] = bfr(static_cast<float>(oo[d]));
    double so = 0;
    for (int e = 0; e < OD; ++e) so += static_cast<double>(oh[e] = bfr(static_cast<float>(od[e]))) * oh[e];
    const float invo = bfr(static_cast<float>(1.0 / std::sqrt(so / OD + 1e-6)));
    for (int e = 0; e < OD; ++e) ohu[e] = bfr(oh[e] * invo);
    double sl = 0;
    for (int d = 0; d < D; ++d) {
      double acc = 0;
      for (int e = 0; e < OD; ++e) acc += static_cast<double>(oh[e]) * bfr(A.mv[static_cast<size_t>(e) * OD + o * D + d]);
      ol[d] = bfr(static_cast<float>(acc));
      sl += static_cast<double>(ol[d]) * ol[d];
    }
    const float olr = static_cast<float>(std::sqrt(sl / D + 1e-6));
    for (int c = 0; c < R; ++c) {
      double g1 = 0, gq = 0;
      for (int e = 0; e < OD; ++e) g1 += static_cast<double>(ohu[e]) * bfr(A.o1[(static_cast<size_t>(hd) * OD + e) * R + c]);
      for (int kk = 0; kk < NOPE; ++kk) gq += static_cast<double>(qnu[kk]) * bfr(A.oq[(static_cast<size_t>(hd) * NOPE + kk) * R + c]);
      gg[c] = bfr(bfr(silu(bfr(static_cast<float>(g1)))) * bfr(static_cast<float>(gq)));
    }
    for (int d = 0; d < D; ++d) {
      double dov = 0;
      for (int c = 0; c < R; ++c) dov += static_cast<double>(gg[c]) * bfr(A.o2[(static_cast<size_t>(hd) * R + c) * D + d]);
      const float comb = bfr(own_o[d] + ol[d] + std::tanh(bfr(static_cast<float>(dov))) * olr);
      const float gt = bfr(gate[hd * 2 * D + D + d]);
      const float sg = bfr(1.f / (1.f + std::exp(-gt)));
      out[static_cast<size_t>(hd) * D + d] = bfr(comb * sg);
    }
  }
  return out;
}

// the worst |dev - ref| / max(|ref|, rms(ref row of a head)) over rows x heads
double worst(const std::vector<float> &dev_out, const std::vector<std::vector<float>> &refs) {
  double w = 0;
  for (size_t r = 0; r < refs.size(); ++r)
    for (int hd = 0; hd < HQ; ++hd) {
      const float *rf = &refs[r][static_cast<size_t>(hd) * D];
      const float *dv = &dev_out[(r * HQ + hd) * D];
      double ss = 0;
      for (int d = 0; d < D; ++d) ss += static_cast<double>(rf[d]) * rf[d];
      const double rms = std::sqrt(ss / D);
      for (int d = 0; d < D; ++d) w = std::max(w, std::fabs(static_cast<double>(dv[d]) - rf[d]) / std::max({std::fabs(static_cast<double>(rf[d])), rms, 1e-30}));
    }
  return w;
}

void run_dtype(sycl::queue &q, k::QsaKv kv) {
  std::mt19937 g(1234 + static_cast<int>(kv));
  KvData own, don;
  own.make(kv, g);
  don.make(kv, g);
  Adapters A;
  A.make(g);
  const k::QsaShape s{2048, HQ, HKV, 1, 0, 1e-6f, kv, k::QsaKvSplit::heads};
  const int slot_pages = MAXPOS / PAGE;
  // adapters on the card, then their bf16 copies
  std::vector<void *> mem;
  k::QsaLastKv lk;
  lk.rope_a = dev(q, A.ra), lk.rope_b = dev(q, A.rb), lk.mk_nope = dev(q, A.mk), lk.mv = dev(q, A.mv);
  lk.dynq_w1 = dev(q, A.q1), lk.dynq_w3 = dev(q, A.q3), lk.dynq_w2 = dev(q, A.q2);
  lk.dyno_w1 = dev(q, A.o1), lk.dyno_wq = dev(q, A.oq), lk.dyno_w2 = dev(q, A.o2);
  lk.rank = R, lk.window = WIN, lk.sink = SINK;
  k::qsa_lastkv_prepare(q, lk, [&](size_t b) {
    void *p = sycl::malloc_device(b, q);
    mem.push_back(p);
    return p;
  });
  // the donor's cache: every position on a permuted page table
  std::vector<int32_t> dperm(static_cast<size_t>(slot_pages));
  for (int i = 0; i < slot_pages; ++i) dperm[static_cast<size_t>(i)] = i;
  std::shuffle(dperm.begin(), dperm.end(), g);
  k::QsaCache dc;
  don.store(q, slot_pages, MAXPOS, [&](int lp) { return dperm[static_cast<size_t>(lp)]; }, dc);
  dc.pages = dev(q, dperm), dc.slot_pages = slot_pages, dc.max_tokens = MAXPOS;
  lk.donor = dc;
  const std::vector<int32_t> ring = k::qsa_lastkv_ring_table(1, slot_pages, WIN, SINK);
  const int ring_pages = k::qsa_lastkv_ring_pages(WIN, SINK);
  int32_t *ring_d = dev(q, ring);

  // a case: rows at positions pos[], the consumer's ring filled up to the last row (later rows' K / V are in the cache
  // before any row attends: the prefill's order; decode rows are one per case)
  auto run_case = [&](const std::string &name, const std::vector<int> &pos, int tpw) {
    const int rows = static_cast<int>(pos.size());
    const int upto = *std::max_element(pos.begin(), pos.end()) + 1;
    k::QsaCache c;
    own.store(q, ring_pages, upto, [&](int lp) { return ring[static_cast<size_t>(lp)]; }, c);
    c.pages = ring_d, c.kv_pages = ring_d, c.slot_pages = slot_pages, c.max_tokens = MAXPOS, c.tree_row0 = -1;
    // per row: q, the gate, the selection (sink, window, donor and the straddling block always in)
    std::normal_distribution<float> nd(0.f, 1.f);
    const int ldy = s.qkv_n();
    std::vector<bf16> qh(static_cast<size_t>(rows) * HQ * D);
    std::vector<float> qf(qh.size()), y(static_cast<size_t>(rows) * ldy, 0.f);
    std::vector<int32_t> sel(static_cast<size_t>(rows) * k::kQsaTopBlocks, 0), sel_n(static_cast<size_t>(rows), 0), rec(static_cast<size_t>(rows));
    std::vector<std::vector<int>> toks(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      const int p = pos[static_cast<size_t>(r)];
      rec[static_cast<size_t>(r)] = p;
      for (size_t e = 0; e < static_cast<size_t>(HQ) * D; ++e) {
        qh[static_cast<size_t>(r) * HQ * D + e] = bf16(nd(g));
        qf[static_cast<size_t>(r) * HQ * D + e] = static_cast<float>(qh[static_cast<size_t>(r) * HQ * D + e]);
      }
      for (int hd = 0; hd < HQ; ++hd)
        for (int d = 0; d < D; ++d) y[static_cast<size_t>(r) * ldy + hd * 2 * D + D + d] = nd(g);
      const int nblk = (p + 1) / 4;
      std::vector<int> blocks;
      if (nblk > k::kQsaTopBlocks) {
        std::vector<int> all(static_cast<size_t>(nblk));
        for (int b = 0; b < nblk; ++b) all[static_cast<size_t>(b)] = b;
        std::shuffle(all.begin(), all.end(), g);
        const int edge = (p - WIN + 1) / 4;  // the block of the window's first position (straddling unless aligned)
        std::vector<int> must = {0, SINK / 4 - 1, nblk - 1, std::max(0, edge), std::max(0, edge - 1)};
        if (p - WIN > SINK) must.push_back((SINK + (p - WIN)) / 8);  // a donor block
        for (int b : must) blocks.push_back(b);
        for (int b : all)
          if (static_cast<int>(blocks.size()) < k::kQsaTopBlocks && std::find(must.begin(), must.end(), b) == must.end()) blocks.push_back(b);
        std::sort(blocks.begin(), blocks.end());
        blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
        while (static_cast<int>(blocks.size()) > k::kQsaTopBlocks) blocks.erase(blocks.begin() + 1);
        sel_n[static_cast<size_t>(r)] = static_cast<int32_t>(blocks.size());
        for (size_t b = 0; b < blocks.size(); ++b) sel[static_cast<size_t>(r) * k::kQsaTopBlocks + b] = blocks[b];
      } else {
        for (int b = 0; b < nblk; ++b) blocks.push_back(b);
      }
      for (int b : blocks)
        for (int t = 0; t < 4; ++t) toks[static_cast<size_t>(r)].push_back(b * 4 + t);
      for (int j = nblk * 4; j <= p; ++j) toks[static_cast<size_t>(r)].push_back(j);
    }
    k::QsaScratch sc;
    sc.q = dev(q, qh), sc.y = dev(q, y), sc.sel = dev(q, sel), sc.sel_n = dev(q, sel_n);
    sc.part = zeros<float>(q, std::max(k::qsa_part_floats(s, rows), k::qsa_part_floats_tiles(s, rows, k::kQsaPfTiles)));
    sc.attn = zeros<bf16>(q, static_cast<size_t>(rows) * HQ * D);
    sc.lkv_q = zeros<bf16>(q, k::qsa_lastkv_q_elems(s, rows));
    sc.lkv_part = zeros<float>(q, k::qsa_lastkv_part_floats(s, rows));
    int32_t *rec_d = dev(q, rec);
    auto run = [&] {
      k::qsa_lastkv_attention(q, s, rows, ldy, c, rec_d, 1, 1, sc, lk, tpw);
      q.wait();
      std::vector<bf16> o(static_cast<size_t>(rows) * HQ * D);
      q.memcpy(o.data(), sc.attn, o.size() * 2).wait();
      std::vector<float> f(o.size());
      for (size_t i = 0; i < o.size(); ++i) f[i] = static_cast<float>(o[i]);
      return f;
    };
    const std::vector<float> a = run(), b = run();
    std::vector<std::vector<float>> ref, ctl;
    for (int r = 0; r < rows; ++r) {
      const float *qr = &qf[static_cast<size_t>(r) * HQ * D], *yr = &y[static_cast<size_t>(r) * ldy];
      ref.push_back(reference(pos[static_cast<size_t>(r)], toks[static_cast<size_t>(r)], qr, yr, own, don, A, false));
      ctl.push_back(reference(pos[static_cast<size_t>(r)], toks[static_cast<size_t>(r)], qr, yr, own, don, A, true));
    }
    const double w = worst(a, ref), wc = worst(a, ctl);
    const bool has_donor = pos.back() - WIN >= SINK + 4;
    char msg[256];
    std::snprintf(msg, sizeof msg, "%s %s (%d rows from %d, tpw %d): worst %.2e of max(|ref|, rms)%s", kv_name(kv), name.c_str(), rows, pos.front(),
                  tpw, w, has_donor ? "" : " (no donor zone yet)");
    expect(w <= 3e-2, msg);
    if (has_donor) {
      std::snprintf(msg, sizeof msg, "%s %s: the control (donor zone as own) misses: worst %.2e", kv_name(kv), name.c_str(), wc);
      expect(wc > 3e-2, msg);
    }
    expect(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, std::string(kv_name(kv)) + " " + name + ": run-to-run bit-identical");
    for (void *p : {static_cast<void *>(c.k), static_cast<void *>(c.v), static_cast<void *>(c.ks), static_cast<void *>(c.vs), static_cast<void *>(sc.q),
                    static_cast<void *>(sc.y), static_cast<void *>(sc.sel), static_cast<void *>(sc.sel_n), static_cast<void *>(sc.part),
                    static_cast<void *>(sc.attn), static_cast<void *>(sc.lkv_q), static_cast<void *>(sc.lkv_part), static_cast<void *>(rec_d)})
      sycl::free(p, q);
  };
  run_case("decode, before the donor zone", {3000}, 1);
  run_case("decode, donor keys", {4700}, 1);
  run_case("decode, the ring wrapped", {9100}, 1);
  std::vector<int> batch(64);
  for (int r = 0; r < 64; ++r) batch[static_cast<size_t>(r)] = 7001 + r;
  run_case("prefill batch", batch, k::kQsaPfTiles);
  run_case("prefill batch", batch, 1);
  for (void *p : mem) sycl::free(p, q);
}

}  // namespace

int main() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  for (k::QsaKv kv : {k::QsaKv::i8v4, k::QsaKv::i8, k::QsaKv::bf16}) run_dtype(q, kv);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
