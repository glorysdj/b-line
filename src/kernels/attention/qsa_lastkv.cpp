// Apache-2.0 (see LICENSE, NOTICE). LastKV-Qwen4 consumer attention for the B-Line port (qsa.hpp "LastKV consumers",
// docs/lastkv-qwen4.md), after a consumer layer's prep / score / select:
//   qsa_lastkv_begin  the selection split (LkvSplitK: own blocks / the block straddling the window's edge / donor
//                     blocks), q_hi [row][head][2][256] (LkvPreK rope rotation, lkv_mm Mk and the dynamic q, LkvQfinK)
//   (qsa.cpp)         the base QSA attention over the own blocks, K / V through the consumer's ring
//   qsa_lastkv_end    the donor blocks (decode: lkv_donor, bf16 XMX; prefill batches: lkv_donor_i, integer XMX), the
//                     fold (LkvFoldK: the partials' LSE fold, the straddling block's <= 4 tokens scored in place), Mv and
//                     the dynamic output adapter (lkv_mm), the combine and the sigmoid gate (LkvOutK) -> sc.attn
// SYCL and ESIMD (XMX); the rounding points of LastKV's reference (bf16 bmm outputs, fp32 softmax and combine). Switches
// for A/B, each on by default: XEN_LKV_MM_XMX (adapter products of row batches on XMX), XEN_LKV_DON16 (one donor
// work-group for both kv groups), XEN_LKV_REST_FOLD (the straddling block in the fold), XEN_LKV_DONI (the integer donor
// kernel for prefill batches).
#include "xenithium/kernels/attention/qsa.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

using bf16 = qsa_bf16;
constexpr int kD = kQsaDim, kTile = kQsaTile, kT = kQsaTiles;
constexpr int kRot = kQsaRot, kHalf = kRot / 2, kNope = kD - kRot;  // 64, 32, 192
constexpr int kG = 8;    // q heads per kv head (qwen4_moe)
constexpr int kKv = 2;   // kv heads = donor heads
constexpr int kHq = kG * kKv;
constexpr int kQn = kKv * kNope;    // 384: the donor-aligned nope of both donor heads
constexpr int kOd = kKv * kD;       // 512: o donor
constexpr int kMaxRank = 128;
constexpr int kPS = kQsaLkvPart;    // 16 + 768

inline float bfr(float v) { return static_cast<float>(bf16(v)); }
inline float silu(float v) { return v / (1.f + sycl::exp(-v)); }

template <QsaKv KV>
inline float k_at(const uint8_t *k, const float *ks, size_t slot, int d) {
  if constexpr (KV == QsaKv::bf16) return static_cast<float>(reinterpret_cast<const bf16 *>(k)[slot * kD + d]);
  else return static_cast<float>(reinterpret_cast<const int8_t *>(k)[slot * kD + d]) * ks[slot];
}
template <QsaKv KV>
inline float v_at(const uint8_t *v, const float *vs, size_t slot, int d) {
  if constexpr (KV == QsaKv::bf16) {
    return static_cast<float>(reinterpret_cast<const bf16 *>(v)[slot * kD + d]);
  } else if constexpr (KV == QsaKv::i8v4) {
    const uint8_t b = v[slot * (kD / 2) + d / 2];
    const int nib = (d & 1) ? (b >> 4) : (b & 0xF);
    const int code = (nib ^ 8) - 8;
    return static_cast<float>(code) * static_cast<float>(reinterpret_cast<const bf16 *>(vs)[slot * kQsaV4Scales + d / kQsaV4Group]);
  } else {
    return static_cast<float>(reinterpret_cast<const int8_t *>(v)[slot * kD + d]) * vs[slot];
  }
}

// The row's selection: count and the position of its lt-th token (as qsa.cpp's attn: every block below 513, else sel).
struct RowSel {
  int p, nblk, nsel, ntok;
  bool every;
};
inline RowSel row_sel(int p, const int32_t *sel_n, int r) {
  RowSel s;
  s.p = p;
  s.nblk = (p + 1) / kQsaCompress;
  s.every = s.nblk <= kQsaTopBlocks;
  s.nsel = s.every ? s.nblk : sel_n[r];
  s.ntok = s.nsel * kQsaCompress + (p + 1 - s.nblk * kQsaCompress);
  return s;
}
inline int sel_tok(const RowSel &s, const int32_t *sel, int r, int lt) {
  if (s.every) return lt;
  if (lt < s.nsel * kQsaCompress) return sel[r * kQsaTopBlocks + lt / kQsaCompress] * kQsaCompress + (lt % kQsaCompress);
  return s.nblk * kQsaCompress + (lt - s.nsel * kQsaCompress);
}

template <QsaKv KV>
class LkvAttnK;
class LkvPreK;
template <bool PAIR, int MMR, int KS>
class LkvMmK;
class LkvQfinK;
template <QsaKv KV>
class LkvFoldK;
class LkvOutK;
class LkvCvtK;
class LkvSplitK;
class LkvMkTK;

// The adapters' work rows (floats), per (row, q head): q nope | qn_u | qn | a (dyn q) | dq | out own | out don | its unit-rms
// copy | o_lin | g (dyn o) | do
constexpr int kWX = 0, kWU = kWX + kNope, kWQN = kWU + kNope, kWA = kWQN + kQn, kWDQ = kWA + kMaxRank, kWOWN = kWDQ + kQn,
              kWOH = kWOWN + kD, kWOHU = kWOH + kOd, kWOL = kWOHU + kOd, kWG = kWOL + kD, kWDO = kWG + kMaxRank, kWs = kWDO + kD;

// one operand of a per-head matmul: x = the work rows' [k] at xoff; w = bf16 [k][ldw] of head hd's block (hd / wdiv) at
// w + (hd / wdiv) w_head
struct MmOp {
  int xoff, k;
  const bf16 *w;
  size_t w_head;
  int ldw, wdiv;
};
constexpr int kMmN = 64;
// q_hi's integer code image per row (lkv_donor_i): [donor head 2][part 3][dim group 8][q head 16][32] int8, then the 16
// heads' scales s / 65536 / 16 (fp32)
constexpr int kImgCodes = kKv * 3 * 8 * kHq * 32;  // 24,576 bytes
constexpr int kImgRow = kImgCodes + kHq * 4;

}  // namespace

size_t qsa_lastkv_q_elems(const QsaShape &s, int rows) { return static_cast<size_t>(rows) * s.hq() * kOd; }
size_t qsa_lastkv_part_floats(const QsaShape &s, int rows) {
  return static_cast<size_t>(rows) * s.hkv() * (kT + 1) * kG * kPS + static_cast<size_t>(rows) * s.hq() * kWs +
         static_cast<size_t>(rows) * (3 * kQsaTopBlocks + 3) +  // + the split selection (int32)
         static_cast<size_t>(rows) * (kImgRow / 4) + 32;        // + q_hi's code image (lkv_donor_i) and the partials, 64-byte aligned
}

void qsa_lastkv_prepare(sycl::queue &q, QsaLastKv &lk, const std::function<void *(size_t)> &alloc) {
  const int R = lk.rank;
  auto cvt = [&](const float *src, size_t n) {
    auto *d = static_cast<bf16 *>(alloc(n * 2));
    q.parallel_for<LkvCvtK>(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] = bf16(src[i]); });
    return static_cast<const bf16 *>(d);
  };
  auto *mt = static_cast<bf16 *>(alloc(static_cast<size_t>(kKv) * kNope * kQn * 2));
  const float *mk = lk.mk_nope;
  q.parallel_for<LkvMkTK>(sycl::range<2>(static_cast<size_t>(kKv) * kNope, kQn), [=](sycl::id<2> id) {
    const int od = static_cast<int>(id[0]), n = static_cast<int>(id[1]);  // mk_t[(o, d)][n] = mk[n][(o, d)]
    mt[static_cast<size_t>(od) * kQn + n] = bf16(mk[static_cast<size_t>(n) * kQn + od]);
  });
  lk.mk_t = mt;
  lk.mv_b = cvt(lk.mv, static_cast<size_t>(kOd) * kOd);
  lk.q1_b = cvt(lk.dynq_w1, static_cast<size_t>(kHq) * kNope * R);
  lk.q3_b = cvt(lk.dynq_w3, static_cast<size_t>(kHq) * kNope * R);
  lk.q2_b = cvt(lk.dynq_w2, static_cast<size_t>(kHq) * R * kQn);
  lk.o1_b = cvt(lk.dyno_w1, static_cast<size_t>(kHq) * kOd * R);
  lk.oq_b = cvt(lk.dyno_wq, static_cast<size_t>(kHq) * kNope * R);
  lk.o2_b = cvt(lk.dyno_w2, static_cast<size_t>(kHq) * R * kD);
  q.wait();
}

namespace {
// y[r][hd][n] (work rows at yoff) = x A (+ PAIR: the silu-and-product of two: bf16(bf16(silu(bf16 xA)) bf16(x2 B))),
// else bf16(x A): a work-group per (8 rows, head, 64 columns), the rows' inputs in SLM, a column per item
template <bool PAIR, int kMmRows, int KS>  // rows per work-group, k slices per work-group (summed through SLM)
sycl::event lkv_mm_k(sycl::queue &q, sycl::event dep, int rows, int n, float *ws, MmOp a, MmOp b, int yoff) {
  return q.submit([&](sycl::handler &h) {
    h.depends_on(dep);
    sycl::local_accessor<float, 1> xa(sycl::range<1>(kMmRows * kOd), h), xb(sycl::range<1>(PAIR ? kMmRows * kOd : 1), h);
    sycl::local_accessor<float, 1> red(sycl::range<1>((PAIR ? 2 : 1) * KS * kMmRows * kMmN), h);
    const size_t rt = static_cast<size_t>((rows + kMmRows - 1) / kMmRows);
    h.parallel_for<LkvMmK<PAIR, kMmRows, KS>>(sycl::nd_range<3>({rt, static_cast<size_t>(kHq) * KS, static_cast<size_t>(n)}, {1, KS, kMmN}),
                                 [=](sycl::nd_item<3> it) {
      const int r0 = static_cast<int>(it.get_group(0)) * kMmRows, hd = static_cast<int>(it.get_group(1));
      const int ks = static_cast<int>(it.get_local_id(1)), lc = static_cast<int>(it.get_local_id(2)), li = ks * kMmN + lc;
      const int col = static_cast<int>(it.get_group(2)) * kMmN + lc;
      auto load = [&](const MmOp &m, const sycl::local_accessor<float, 1> &xs) {
        for (int e = li; e < kMmRows * m.k; e += KS * kMmN) {
          const int rr = e / m.k, kk = e - rr * m.k;
          xs[e] = r0 + rr < rows ? ws[(static_cast<size_t>(r0 + rr) * kHq + hd) * kWs + m.xoff + kk] : 0.f;
        }
      };
      load(a, xa);
      if constexpr (PAIR) load(b, xb);
      sycl::group_barrier(it.get_group());
      auto dot = [&](const MmOp &m, const sycl::local_accessor<float, 1> &xs, int slot) {
        const bf16 *w = m.w + static_cast<size_t>(hd / m.wdiv) * m.w_head + col;
        float acc[kMmRows];
        #pragma unroll
        for (int rr = 0; rr < kMmRows; ++rr) acc[rr] = 0.f;
        const int kq = m.k / KS, k0 = ks * kq;
        #pragma unroll 8
        for (int kk = k0; kk < k0 + kq; ++kk) {
          const float wv = static_cast<float>(w[static_cast<size_t>(kk) * m.ldw]);
          #pragma unroll
          for (int rr = 0; rr < kMmRows; ++rr) acc[rr] += xs[rr * m.k + kk] * wv;
        }
        #pragma unroll
        for (int rr = 0; rr < kMmRows; ++rr) red[((slot * KS + ks) * kMmRows + rr) * kMmN + lc] = acc[rr];
      };
      dot(a, xa, 0);
      if constexpr (PAIR) dot(b, xb, 1);
      sycl::group_barrier(it.get_group());
      // the KS slices of row ks, ks + KS (in order: the same bits for any row count)
      for (int rr = ks; rr < kMmRows; rr += KS) {
        if (r0 + rr >= rows) break;
        float s1 = 0.f, s2 = 0.f;
        for (int j = 0; j < KS; ++j) {
          s1 += red[((0 * KS + j) * kMmRows + rr) * kMmN + lc];
          if constexpr (PAIR) s2 += red[((1 * KS + j) * kMmRows + rr) * kMmN + lc];
        }
        float y = bfr(s1);
        if constexpr (PAIR) y = bfr(bfr(silu(y)) * bfr(s2));
        ws[(static_cast<size_t>(r0 + rr) * kHq + hd) * kWs + yoff + col] = y;
      }
    });
  });
}
// The same products on XMX for row batches (prefill): an ESIMD thread per (head, 16 columns, kMmXR rows), the k loop in
// steps of 16 on DPAS (bf16 x bf16 -> fp32; the work rows' inputs are bf16 values, so their conversion is exact), the
// weights' 16 x 16 tile read once per k step by a 2D block load in VNNI form and used for all the thread's rows. Only the
// summation order differs from lkv_mm_k; the roundings after it are the same.
template <bool PAIR>
class LkvMmXK;
constexpr int kMmXR = 32;  // rows per thread (kMmXR / 8 DPAS tiles)
constexpr int kMmXG = kMmXR / 8;
template <bool PAIR>
sycl::event lkv_mm_x(sycl::queue &q, sycl::event dep, int rows, int n, float *ws, MmOp a, MmOp b, int yoff) {
  namespace esimd = sycl::ext::intel::esimd;
  namespace xmx = esimd::xmx;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(dep);
    const size_t rt = static_cast<size_t>((rows + kMmXR - 1) / kMmXR);
    h.parallel_for<LkvMmXK<PAIR>>(sycl::nd_range<3>({rt, static_cast<size_t>(kHq), static_cast<size_t>(n / 16)}, {1, 1, 1}),
                                  [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
      const int r0 = static_cast<int>(it.get_group(0)) * kMmXR, hd = static_cast<int>(it.get_group(1));
      const int c0 = static_cast<int>(it.get_group(2)) * 16;
      // the head's work rows as a 2D surface: row r at wsh + r kHq kWs floats
      const float *wsh = ws + static_cast<size_t>(hd) * kWs;
      constexpr uint32_t kWsB = kWs * 4, kWsPitch = kHq * kWs * 4;
      auto prod = [&](const MmOp &m) SYCL_ESIMD_FUNCTION {
        esimd::simd<float, 128 * kMmXG> acc(0.f);  // [row group][8 rows][16]
        const bf16 *w = m.w + static_cast<size_t>(hd / m.wdiv) * m.w_head;
        const uint32_t wb = static_cast<uint32_t>(m.ldw * 2);
#pragma unroll 2
        for (int k0 = 0; k0 < m.k; k0 += 16) {
          const esimd::simd<bf16, 256> bv = esimd::load_2d<bf16, 16, 16, 1, false, true>(w, wb - 1, static_cast<uint32_t>(m.k) - 1, wb - 1, c0, k0);
#pragma unroll
          for (int g = 0; g < kMmXG; ++g) {
            // [8 rows][16 k] of this head's work rows: one 2D block load (rows past `rows` read as 0)
            const esimd::simd<float, 128> xf =
                esimd::load_2d<float, 16, 8, 1, false, false>(wsh, kWsB - 1, static_cast<uint32_t>(rows) - 1, kWsPitch - 1, m.xoff + k0, r0 + g * 8);
            const esimd::simd<bf16, 128> av = xf;
            esimd::simd<float, 128> c = acc.template select<128, 1>(g * 128);
            c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bv, av);
            acc.template select<128, 1>(g * 128) = c;
          }
        }
        return acc;
      };
      using V = esimd::simd<float, 128 * kMmXG>;
      using B = esimd::simd<bf16, 128 * kMmXG>;
      V y = V(B(prod(a)));
      if constexpr (PAIR) {
        const V s2 = V(B(prod(b)));
        const V sl = V(B(y / (1.f + esimd::exp(-y))));
        y = V(B(sl * s2));
      }
#pragma unroll
      for (int i = 0; i < kMmXR; ++i) {
        if (r0 + i >= rows) break;
        esimd::block_store<float, 16>(ws + (static_cast<size_t>(r0 + i) * kHq + hd) * kWs + yoff + c0, y.template select<16, 1>(i * 16));
      }
    });
  });
}
// XEN_LKV_MM_XMX=0: the SIMT products for row batches too (A/B)
inline bool lkv_mm_xmx() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_LKV_MM_XMX");
    return !e || std::string(e) != "0";
  }();
  return on;
}
// decode steps (fewer than 8 rows): a row per work-group, 16 k slices (the weights' loads spread); row batches on XMX
// (lkv_mm_x; XEN_LKV_MM_XMX=0: 8 rows, 4 slices in SIMT)
// XEN_LKV_MM_DEC=0: decode steps of 2 .. 4 rows a work-group per row (each row reads the weights again) (A/B)
inline bool lkv_mm_dec() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_LKV_MM_DEC");
    return !e || std::string(e) != "0";
  }();
  return on;
}
template <bool PAIR>
sycl::event lkv_mm(sycl::queue &q, sycl::event dep, int rows, int n, float *ws, MmOp a, MmOp b, int yoff) {
  // decode steps of 2 .. 4 rows: every row in one work-group, the weights read once (the same sums per row: each row's
  // k slices in the same order; 5 .. 7 rows: the SLM of 8 rows x 16 slices would not fit)
  if (rows > 1 && rows <= 4 && lkv_mm_dec()) return lkv_mm_k<PAIR, 4, 16>(q, dep, rows, n, ws, a, b, yoff);
  if (rows < 8) return lkv_mm_k<PAIR, 1, 16>(q, dep, rows, n, ws, a, b, yoff);
  if (lkv_mm_xmx()) return lkv_mm_x<PAIR>(q, dep, rows, n, ws, a, b, yoff);
  return lkv_mm_k<PAIR, 8, 4>(q, dep, rows, n, ws, a, b, yoff);
}
}  // namespace

int qsa_lastkv_ring_pages(int window, int sink) {
  // a step of up to `window` rows at p0 .. p0 + window - 1 reads its own zones' positions >= p0 - window + 1 and writes
  // up to p0 + window - 1: 2 window - 1 positions, at most ceil((2 window - 1) / 64) + 1 pages
  return sink / kQsaPage + (2 * window - 1 + kQsaPage - 1) / kQsaPage + 1;
}
std::vector<int32_t> qsa_lastkv_ring_table(int slots, int slot_pages, int window, int sink) {
  const int sp = sink / kQsaPage, rp = qsa_lastkv_ring_pages(window, sink), wp = rp - sp;
  std::vector<int32_t> t(static_cast<size_t>(slots) * slot_pages);
  for (int s = 0; s < slots; ++s)
    for (int lp = 0; lp < slot_pages; ++lp) t[static_cast<size_t>(s) * slot_pages + lp] = s * rp + (lp < sp ? lp : sp + (lp - sp) % wp);
  return t;
}

namespace {
// the consumer's scratch carved from lkv_part for a call of `rows` rows
struct LkvBufs {
  float *part, *ws;
  // [rows][512] / [rows]: the selected blocks wholly in the own zone (the base attention), straddling the window's edge
  // (rest: at most one block, the SIMT tiles), wholly in the donor zone (don: the XMX donor attention)
  int32_t *own, *own_n, *rest, *rest_n, *don, *don_n;
  uint8_t *img;  // [rows][kImgRow]
};
// the partials' slots per (row, kv group): the rest's tiles (slot 0), then the donor attention's tile groups (1 .. kT / tpw,
// the last at slot kT / tpw); last in the scratch, so the other pieces' places do not depend on the tiling
inline int lkv_ns(int tpw) { return (kT + tpw - 1) / tpw + 1; }
inline LkvBufs lkv_bufs(const QsaScratch &sc, int rows) {
  LkvBufs b;
  b.ws = sc.lkv_part;
  b.own = reinterpret_cast<int32_t *>(b.ws + static_cast<size_t>(rows) * kHq * kWs);
  b.own_n = b.own + static_cast<size_t>(rows) * kQsaTopBlocks;
  b.rest = b.own_n + rows;
  b.rest_n = b.rest + static_cast<size_t>(rows) * kQsaTopBlocks;
  b.don = b.rest_n + rows;
  b.don_n = b.don + static_cast<size_t>(rows) * kQsaTopBlocks;
  const uintptr_t ia = reinterpret_cast<uintptr_t>(b.don_n + rows);
  b.img = reinterpret_cast<uint8_t *>((ia + 63) & ~static_cast<uintptr_t>(63));
  const uintptr_t pa = reinterpret_cast<uintptr_t>(b.img + static_cast<size_t>(rows) * kImgRow);
  b.part = reinterpret_cast<float *>((pa + 63) & ~static_cast<uintptr_t>(63));
  return b;
}
void lkv_check(const QsaShape &s, const QsaCache &c, const QsaScratch &sc, const QsaLastKv &lk) {
  if (s.hq() != kHq || s.hkv() != kKv || s.kv_ways() != 1 || s.cards != 1)
    throw std::invalid_argument("qsa_lastkv: one card, 16 q / 2 kv heads (qwen4_moe)");
  if (lk.rank < 1 || lk.rank > kMaxRank || lk.rank % kMmN || !lk.rope_a || !lk.mk_t || !lk.q2_b || !lk.o2_b || !lk.donor.k || !c.kv_pages)
    throw std::invalid_argument("qsa_lastkv: the adapters (qsa_lastkv_prepare), the donor's cache and the ring table (rank a multiple of 64 up to 128)");
  if (!sc.lkv_q || !sc.lkv_part) throw std::invalid_argument("qsa_lastkv: scratch lkv_q / lkv_part");
}
}  // namespace

namespace {
// ---- the donor attention on XMX (b-line's attn<KV, 8, TPW> reshaped for LastKV's donor zone): a work-group of 32 items
// per (row, kv group o, tile group); item i owns dims [16 (i % 16), +16) of donor kv head i / 16, i.e. of q_hi's and
// o donor's 512. Scores = q_hi0 . k_d0 + q_hi1 . k_d1 (bf16 DPAS on K codes widened exactly, fp32 sums, each half x its
// token's K scale), softmax online over the group's tiles, P V on DPAS (P as bf16 hi + lo, V widened exactly, its scale
// folded into P) into o donor. States to part[r][o][1 + tile group][head] (max, sum | o donor at 16 + 256).
// NO = kv groups per work-group: 2 (the default) scores and accumulates both groups' 16 heads against one read of the
// donor's K / V (the two groups select the same tokens); 1 = a work-group per group (XEN_LKV_DON16=0). The same bits. ----
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
template <QsaKv KV, int TPW, int NO>
class LkvDonK;

template <QsaKv KV, int TPW, int NO>
sycl::event lkv_donor(sycl::queue &q, const std::vector<sycl::event> &dep, int rows, const QsaLastKv &lk, const int32_t *rec, int stride, int seg_rows,
                      const bf16 *qhi, const int32_t *don, const int32_t *don_n, float *part) {
  constexpr bool I8 = KV != QsaKv::bf16;
  constexpr bool V4 = KV == QsaKv::i8v4;
  constexpr int kI = 32, kE = I8 ? 1 : 2;
  constexpr int kTokOff = 0, kKs0 = 64, kKs1 = 128, kVs0 = 192, kVs1 = 256, kSpOff = 320;  // floats / ints
  constexpr int kH = NO * kG;  // heads per work-group
  constexpr int kScOff = kSpOff + kI * kH * 16, kPvOff = kScOff + kH * kTile, kAlOff = kPvOff + kH * kTile;
  static_assert(kH <= 16 && NO * 16 <= kI, "the alpha slots and the score reduction's items");
  constexpr int kSlm = (kAlOff + 16) * 4;
  constexpr int kTG = (kT + TPW - 1) / TPW, kNs = kTG + 1;  // lkv_ns(TPW)
  const uint8_t *kp = lk.donor.k, *vp = lk.donor.v;
  const float *ksp = lk.donor.ks, *vsp = lk.donor.vs;
  const int32_t *pages0 = lk.donor.pages;
  const int slot_pages = lk.donor.slot_pages;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(dep);
    h.parallel_for<LkvDonK<KV, TPW, NO>>(
        sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(kKv / NO), static_cast<size_t>(kTG) * kI}, {1, 1, kI}),
        [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlm>();
          const int r = static_cast<int>(it.get_group(0)), o0 = static_cast<int>(it.get_group(1)) * NO, tg = static_cast<int>(it.get_group(2));
          const int i = static_cast<int>(it.get_local_id(2)), half = i / 16, d16 = i % 16;
          const SegRow srw = seg_row(rec, stride, seg_rows, r);
          const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
          const int ntok = nblk <= kQsaTopBlocks ? 0 : don_n[r] * kQsaCompress;
          if (tg * TPW * kTile >= ntok) return;
          const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
          auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
          // the A operand: q_hi of the group's 8 heads, this item's 16 dims [head][16]
          esimd::simd<bf16, kH * 16> qa;
#pragma unroll
          for (int hh = 0; hh < kH; ++hh)
            qa.template select<16, 1>(hh * 16) =
                esimd::block_load<bf16, 16>(qhi + (static_cast<size_t>(r) * kHq + o0 * kG + hh) * kOd + half * kD + d16 * 16);
          // 16 tokens' rows (slots sl + half 64), this item's 16 dims, widened exactly to bf16: [token][16]
          auto tile16 = [&](const uint8_t *base, esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
            esimd::simd<bf16, 256> out;
            if constexpr (I8) {
              esimd::simd<uint8_t, 256> raw;
#pragma unroll
              for (int tl = 0; tl < 16; ++tl)
                raw.template select<16, 1>(tl * 16) = esimd::block_load<uint8_t, 16>(base + static_cast<size_t>(sl[tl]) * kD + d16 * 16);
              const esimd::simd<int8_t, 256> sb = raw.template bit_cast_view<int8_t>();
              const esimd::simd<float, 256> f = sb;
              out = f;
            } else {
#pragma unroll
              for (int tl = 0; tl < 16; ++tl)
                out.template select<16, 1>(tl * 16) =
                    esimd::block_load<bf16, 16>(reinterpret_cast<const bf16 *>(base + (static_cast<size_t>(sl[tl]) * kD + d16 * 16) * kE));
            }
            return out;
          };
          auto tile16v = [&](esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
            if constexpr (V4) {
              esimd::simd<uint32_t, 32> off;
              const esimd::simd<uint32_t, 16> rb = esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kD / 2) + static_cast<uint32_t>(d16 * 8);
              off.template select<16, 2>(0) = rb;
              off.template select<16, 2>(1) = rb + 4u;
              esimd::simd<uint32_t, 32> raw = esimd::gather<uint32_t, 32>(reinterpret_cast<const uint32_t *>(vp), off);
              const esimd::simd<int8_t, 128> sb = raw.template bit_cast_view<int8_t>();
              const esimd::simd<int32_t, 128> w = sb;
              const esimd::simd<int32_t, 128> l4 = w & 0xF;
              const esimd::simd<float, 128> lo = l4 - ((l4 & 8) << 1), hi = w >> 4;
              esimd::simd<bf16, 256> out;
              out.template select<128, 2>(0) = esimd::simd<bf16, 128>(lo);
              out.template select<128, 2>(1) = esimd::simd<bf16, 128>(hi);
              return out;
            } else {
              return tile16(vp, sl);
            }
          };
          const float kmul = 1.f / 16.f;
          esimd::simd<float, 128 * NO> o8(0.f);
          float Mrun = -INFINITY, Lrun = 0.f;
#pragma unroll 1
          for (int tt = 0; tt < TPW; ++tt) {
            const int t0 = (tg * TPW + tt) * kTile;
            if (t0 >= ntok) break;
            const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
            if (tt > 0) esimd::barrier();
            // the tile's token slots (kv head 0's; head 1 = + 64) and scales; dead slots repeat the last token
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              int t = i * 2 + j;
              t = t < nt ? t : nt - 1;
              const int lt = t0 + t;
              const int tok = don[static_cast<size_t>(r) * kQsaTopBlocks + lt / kQsaCompress] * kQsaCompress + lt % kQsaCompress;
              const int slot = (pages[tok / kQsaPage] * kKv) * kQsaPage + tok % kQsaPage;
              esimd::slm_scalar_store<int32_t>(so(kTokOff + i * 2 + j), slot);
              if constexpr (I8) {
                esimd::slm_scalar_store<float>(so(kKs0 + i * 2 + j), ksp[slot]);
                esimd::slm_scalar_store<float>(so(kKs1 + i * 2 + j), ksp[slot + kQsaPage]);
                if constexpr (!V4) {
                  esimd::slm_scalar_store<float>(so(kVs0 + i * 2 + j), vsp[slot]);
                  esimd::slm_scalar_store<float>(so(kVs1 + i * 2 + j), vsp[slot + kQsaPage]);
                }
              }
            }
            esimd::barrier();
            // ---- scores, 16 tokens at a time ----
#pragma unroll 1
            for (int sub = 0; sub < kTile / 16; ++sub) {
              if (sub * 16 >= nt) break;
              const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16)) + half * kQsaPage;
              esimd::simd<bf16, 256> kb = tile16(kp, sl);
              esimd::simd<uint32_t, 128> bd;
              {
                esimd::simd<uint32_t, 128> kd = kb.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
              }
              const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
#pragma unroll
              for (int oo = 0; oo < NO; ++oo) {
                esimd::simd<float, 128> c8(0.f);
                c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk, esimd::simd<bf16, 128>(qa.template select<128, 1>(oo * 128)));
                esimd::slm_block_store<float, 128>(so(kSpOff + (i * NO + oo) * 128), c8);
              }
              esimd::barrier();
              if (i < 16 * NO) {  // outputs [8 ii, 8 ii + 8) of group oo = head ii / 2, tokens 8 (ii % 2) ..: both halves' dim groups in order
                const int oo = i / 16, ii = i % 16;
                esimd::simd<float, 8> a0(0.f), a1(0.f);
#pragma unroll
                for (int dg = 0; dg < 16; ++dg) a0 += esimd::slm_block_load<float, 8>(so(kSpOff + (dg * NO + oo) * 128 + ii * 8));
#pragma unroll
                for (int dg = 16; dg < 32; ++dg) a1 += esimd::slm_block_load<float, 8>(so(kSpOff + (dg * NO + oo) * 128 + ii * 8));
                const int hh = oo * kG + ii / 2, tl0 = (ii % 2) * 8;
                esimd::simd<float, 8> sv;
                if constexpr (I8)
                  sv = (a0 * esimd::slm_block_load<float, 8>(so(kKs0 + sub * 16 + tl0)) + a1 * esimd::slm_block_load<float, 8>(so(kKs1 + sub * 16 + tl0))) * kmul;
                else
                  sv = (a0 + a1) * kmul;
                esimd::slm_block_store<float, 8>(so(kScOff + hh * kTile + sub * 16 + tl0), sv);
              }
              esimd::barrier();
            }
            // ---- softmax per head over the tile (online over the group's tiles) ----
            if (i < kH) {
              esimd::simd<float, kTile> sv = esimd::slm_block_load<float, kTile>(so(kScOff + i * kTile));
              esimd::simd<int32_t, kTile> ti(0, 1);
              sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
              const float mx = esimd::hmax<float>(sv);
              esimd::simd<float, kTile> pe = esimd::exp(sv - mx);
              pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
              const float l = esimd::reduce<float>(pe, std::plus<>());
              if constexpr (TPW > 1) {
                const float Mn = Mrun > mx ? Mrun : mx;
                esimd::simd<float, 2> d2;
                d2[0] = Mrun - Mn;
                d2[1] = mx - Mn;
                const esimd::simd<float, 2> e2 = esimd::exp(d2);
                const float al = e2[0], be = e2[1];
                pe *= be;
                Lrun = Lrun * al + l * be;
                Mrun = Mn;
                esimd::slm_scalar_store<float>(so(kAlOff + i), al);
              } else {
                Mrun = mx;
                Lrun = l;
              }
              esimd::slm_block_store<float, kTile>(so(kPvOff + i * kTile), pe);
            }
            esimd::barrier();
            if constexpr (TPW > 1) {
              const esimd::simd<float, 16> al = esimd::slm_block_load<float, 16>(so(kAlOff));
#pragma unroll
              for (int hh = 0; hh < kH; ++hh) o8.template select<16, 1>(hh * 16) *= al[hh];
            }
            // ---- P V on DPAS: o (8 heads x this item's 16 dims) += P (8 x 16 tokens) . V (16 tokens x 16 dims) ----
#pragma unroll 1
            for (int sub = 0; sub < kTile / 16; ++sub) {
              if (sub * 16 >= nt) break;
              const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16)) + half * kQsaPage;
              esimd::simd<bf16, 256> vb = tile16v(sl);
              esimd::simd<bf16, 256> bv;
#pragma unroll
              for (int qq = 0; qq < 8; ++qq) {
                bv.template select<16, 2>(qq * 32) = vb.template select<16, 1>(2 * qq * 16);
                bv.template select<16, 2>(qq * 32 + 1) = vb.template select<16, 1>((2 * qq + 1) * 16);
              }
              esimd::simd<float, 128 * NO> pw;
#pragma unroll
              for (int hh = 0; hh < kH; ++hh) pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + hh * kTile + sub * 16));
              if constexpr (V4) {
                const int gi = d16 / 2;  // this item's 16 dims: one 32-dim scale group
                const esimd::simd<uint32_t, 16> so4 =
                    (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kQsaV4Scales / 2) + static_cast<uint32_t>(gi / 2)) * 4u;
                const esimd::simd<uint32_t, 16> dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
                esimd::simd<uint32_t, 16> fb = (gi & 1 ? dw >> 16 : dw & 0xFFFFu) << 16;
                const esimd::simd<float, 16> vsg = fb.template bit_cast_view<float>();
#pragma unroll
                for (int hh = 0; hh < kH; ++hh) pw.template select<16, 1>(hh * 16) *= vsg;
              } else if constexpr (I8) {
                const esimd::simd<float, 16> vsg = esimd::slm_block_load<float, 16>(so((half ? kVs1 : kVs0) + sub * 16));
#pragma unroll
                for (int hh = 0; hh < kH; ++hh) pw.template select<16, 1>(hh * 16) *= vsg;
              }
              esimd::simd<bf16, 128 * NO> ph = pw;
              esimd::simd<bf16, 128 * NO> pl = pw - esimd::simd<float, 128 * NO>(ph);
#pragma unroll
              for (int oo = 0; oo < NO; ++oo) {
                esimd::simd<float, 128> c = o8.template select<128, 1>(oo * 128);
                c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bv, esimd::simd<bf16, 128>(ph.template select<128, 1>(oo * 128)));
                c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bv, esimd::simd<bf16, 128>(pl.template select<128, 1>(oo * 128)));
                o8.template select<128, 1>(oo * 128) = c;
              }
            }
          }
          auto pbo = [&](int oo) SYCL_ESIMD_FUNCTION { return part + ((static_cast<size_t>(r) * kKv + o0 + oo) * kNs + 1 + tg) * kG * kPS; };
          if (i < kH) {
            esimd::simd<float, 2> ml;
            ml[0] = Mrun;
            ml[1] = Lrun;
            esimd::block_store<float, 2>(pbo(i / kG) + (i % kG) * kPS, ml);
          }
#pragma unroll
          for (int hh = 0; hh < kH; ++hh)
            esimd::block_store<float, 16>(pbo(hh / kG) + (hh % kG) * kPS + 16 + kD + half * kD + d16 * 16, o8.template select<16, 1>(hh * 16));
        });
  });
}
// ---- the donor attention on integer XMX for prefill batches (XEN_LKV_DONI, on by default; int8 / int8-v4 KV, the
// base's tiles per work-group = kQsaPfTiles): qsa_pf2's form. q_hi (bf16) as a 24-bit code per (row, q head) over its 512
// dims (Q = rne(q 65536 / s), s = the smallest power of two >= amax / 127, balanced base-256 digits hi | mid | lo, made
// once per row by LkvQCodeK), against the donor's int8 K codes on s8 x s8 DPAS, (hi . k << 8) + mid . k exact in int32,
// lo . k apart; score = sum over the two donor heads of (hm 256 + lo) x that head's K scale, x s / 65536 / 16.
// A work-group of 32 items per (row, tile group of 512 tokens), all 16 q heads (both kv groups select the same tokens):
//  A. item i scores tokens 16 i .. 16 i + 15 for the 16 heads (no reduction across items), scores -> SLM [head][512];
//  B. items 0 .. 15: the softmax of head i over the 512 scores (one pass: no running rescale), P -> SLM, max / sum -> part;
//  C. item i: o donor dims [16 (i % 16), +16) of donor head i / 16, 16 heads, P V on bf16 DPAS as lkv_donor.
// States as lkv_donor's. The q code moves q's value by at most amax 2^-24 (exact for every element >= amax 2^-15). ----
class LkvQCodeK;
template <QsaKv KV, int G>
class LkvDonIK;

sycl::event lkv_qcode(sycl::queue &q, const std::vector<sycl::event> &dep, int rows, const bf16 *qhi, uint8_t *img) {
  return q.parallel_for<LkvQCodeK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kHq)}, {1, 1}), dep,
                                   [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_group(0)), hd = static_cast<int>(it.get_group(1));
    const esimd::simd<float, kOd> qf = esimd::block_load<bf16, kOd>(qhi + (static_cast<size_t>(r) * kHq + hd) * kOd);
    const float am = esimd::hmax<float>(esimd::abs<float>(qf));
    const float s0 = am > 1e-30f ? am / 127.f : 1.f;
    const float sc = sycl::bit_cast<float>((sycl::bit_cast<uint32_t>(s0) + 0x007FFFFFu) & 0x7F800000u);
    const esimd::simd<int32_t, kOd> Q = esimd::rnde<float>(qf * (65536.f / sc));
    const esimd::simd<int32_t, kOd> lo = ((Q + 128) & 255) - 128;
    const esimd::simd<int32_t, kOd> q1 = (Q - lo) >> 8;
    const esimd::simd<int32_t, kOd> mid = ((q1 + 128) & 255) - 128;
    const esimd::simd<int32_t, kOd> hi = (q1 - mid) >> 8;
    esimd::simd<int8_t, kOd> part8[3];
    part8[0] = hi;
    part8[1] = mid;
    part8[2] = lo;
    uint8_t *row = img + static_cast<size_t>(r) * kImgRow;
#pragma unroll
    for (int h = 0; h < kKv; ++h)
#pragma unroll
      for (int pt = 0; pt < 3; ++pt)
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          esimd::simd<int8_t, 32> cg = part8[pt].template select<32, 1>(h * kD + g * 32);
          esimd::block_store<uint32_t, 8>(reinterpret_cast<uint32_t *>(row + (((h * 3 + pt) * 8 + g) * kHq + hd) * 32),
                                          cg.template bit_cast_view<uint32_t>().read());
        }
    const esimd::simd<float, 1> sv = sc * (1.f / 1048576.f);
    esimd::scatter<float, 1>(reinterpret_cast<float *>(row + kImgCodes), esimd::simd<uint32_t, 1>(static_cast<uint32_t>(hd * 4)), sv);
  });
}

// G: 512-token chunks a work-group, in order, softmax online across them (o rescaled by exp(m_old - m_new) before a chunk's
// P V; G = 1, the default: one chunk, a partials' slot per 512 tokens, the fold's LSE across them). The fold reads G times
// fewer partials (it is bound by reading them).
template <QsaKv KV, int G>
sycl::event lkv_donor_i(sycl::queue &q, const std::vector<sycl::event> &dep, int rows, const QsaLastKv &lk, const int32_t *rec, int stride,
                        int seg_rows, const uint8_t *img, const int32_t *don, const int32_t *don_n, float *part) {
  static_assert(KV != QsaKv::bf16, "integer K codes");
  constexpr bool V4 = KV == QsaKv::i8v4;
  constexpr int kI = 32, kWG = kQsaPfTiles * kTile;  // items, tokens per work-group (512)
  constexpr int kTG = (kT + kQsaPfTiles * G - 1) / (kQsaPfTiles * G), kNs = kTG + 1;  // lkv_ns(kQsaPfTiles G)
  // bytes: slots [512], scores / P [16][512], the chunk's rescale per head [16]
  constexpr int kSlOff = 0, kScOff = kSlOff + kWG * 4, kAlB = kScOff + kHq * kWG * 4, kSlm = kAlB + kHq * 4;
  const uint32_t *kp = reinterpret_cast<const uint32_t *>(lk.donor.k);
  const uint8_t *vp = lk.donor.v;
  const float *ksp = lk.donor.ks, *vsp = lk.donor.vs;
  const int32_t *pages0 = lk.donor.pages;
  const int slot_pages = lk.donor.slot_pages;
  return q.parallel_for<LkvDonIK<KV, G>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kTG) * kI}, {1, kI}), dep, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int r = static_cast<int>(it.get_group(0)), tg = static_cast<int>(it.get_group(1));
        const int i = static_cast<int>(it.get_local_id(1)), half = i / 16, d16 = i % 16;
        const SegRow srw = seg_row(rec, stride, seg_rows, r);
        const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
        const int ntok = nblk <= kQsaTopBlocks ? 0 : don_n[r] * kQsaCompress;
        if (tg * kWG * G >= ntok) return;
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const uint8_t *row = img + static_cast<size_t>(r) * kImgRow;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
        const esimd::simd<int32_t, 16> lane(0, 1);
        esimd::simd<float, 128 * kKv> o(0.f);  // [head 16][16 dims]
        float m_run = -INFINITY, l_run = 0.f;  // head i's (i < 16)
#pragma unroll 1
        for (int cg = 0; cg < G; ++cg) {
        const int t_lo = (tg * G + cg) * kWG;
        if (t_lo >= ntok) break;
        const int t_hi = ntok < t_lo + kWG ? ntok : t_lo + kWG;
        if (cg > 0) esimd::barrier();  // the previous chunk's P V read the slots / P
        // this item's 16 tokens: slots (kv head 0's row; head 1 = + 64); past t_hi: the last token
        const int my0 = t_lo + 16 * i;
        esimd::simd<int32_t, 16> lt = lane + my0;
        lt.merge(esimd::simd<int32_t, 16>(t_hi - 1), lt >= t_hi);
        const esimd::simd<int32_t, 16> blk = esimd::gather<int32_t, 16>(don + static_cast<size_t>(r) * kQsaTopBlocks, esimd::simd<uint32_t, 16>(lt / kQsaCompress) * 4u);
        const esimd::simd<int32_t, 16> tok = blk * kQsaCompress + lt % kQsaCompress;
        const esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(pages, esimd::simd<uint32_t, 16>(tok / kQsaPage) * 4u);
        const esimd::simd<int32_t, 16> slot = pg * (kKv * kQsaPage) + tok % kQsaPage;
        esimd::slm_block_store<int32_t, 16>(so(kSlOff / 4 + 16 * i), slot);
        // ---- A: scores ----
        {
          const esimd::simd_mask<16> dead = (lane + my0) >= t_hi;
          const esimd::simd<float, kHq> qsc = esimd::block_load<float, kHq>(reinterpret_cast<const float *>(row + kImgCodes));
#pragma unroll
          for (int oo = 0; oo < kKv; ++oo) {
            esimd::simd<float, 128> scf(0.f);  // [head of group oo][token]
            if (my0 < t_hi) {
#pragma unroll
              for (int h = 0; h < kKv; ++h) {
                const esimd::simd<uint32_t, 16> sl = esimd::simd<uint32_t, 16>(slot + h * kQsaPage);
                const esimd::simd<float, 16> kst = esimd::gather<float, 16>(ksp, sl * 4u);
                const esimd::simd<uint32_t, 16> kofs = sl * static_cast<uint32_t>(kD);
                esimd::simd<int32_t, 128> ah(0), amd(0), alo(0);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                  esimd::simd<uint32_t, 128> bd = esimd::gather<uint32_t, 128, 8>(kp + g * 8, kofs);
                  const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
                  auto acode = [&](int pt) SYCL_ESIMD_FUNCTION {
                    esimd::simd<uint32_t, 64> a = esimd::block_load<uint32_t, 64>(
                        reinterpret_cast<const uint32_t *>(row + (((h * 3 + pt) * 8 + g) * kHq + oo * kG) * 32));
                    return esimd::simd<int8_t, 256>(a.template bit_cast_view<int8_t>());
                  };
                  ah = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(ah, bb, acode(0));
                  amd = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(amd, bb, acode(1));
                  alo = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(alo, bb, acode(2));
                }
                const esimd::simd<int32_t, 128> hm = (ah << 8) + amd;
                esimd::simd<float, 128> f = esimd::simd<float, 128>(hm) * 256.f + esimd::simd<float, 128>(alo);
#pragma unroll
                for (int hh = 0; hh < kG; ++hh) scf.template select<16, 1>(hh * 16) += f.template select<16, 1>(hh * 16) * kst;
              }
            }
#pragma unroll
            for (int hh = 0; hh < kG; ++hh) {
              esimd::simd<float, 16> v = scf.template select<16, 1>(hh * 16) * static_cast<float>(qsc[oo * kG + hh]);
              v.merge(esimd::simd<float, 16>(-INFINITY), dead);
              esimd::slm_block_store<float, 16>(so(kScOff / 4 + (oo * kG + hh) * kWG + 16 * i), v);
            }
          }
        }
        esimd::barrier();
        // ---- B: softmax of head i over the work-group's tokens (one pass) ----
        if (i < kHq) {
          const int n = t_hi - t_lo;
          float mx = -INFINITY;
          for (int c = 0; c < n; c += 128) {
            const esimd::simd<float, 128> sv = esimd::slm_block_load<float, 128>(so(kScOff / 4 + i * kWG + c));
            const float m = esimd::hmax<float>(sv);
            mx = mx > m ? mx : m;
          }
          const float mn = m_run > mx ? m_run : mx;  // (mx finite: the chunk has a token)
          float l = 0.f;
          for (int c = 0; c < kWG; c += 128) {
            esimd::simd<float, 128> pe(0.f);
            if (c < n) pe = esimd::exp(esimd::slm_block_load<float, 128>(so(kScOff / 4 + i * kWG + c)) - mn);  // (dead: exp(-inf) = 0)
            l += esimd::reduce<float>(pe, std::plus<>());
            esimd::slm_block_store<float, 128>(so(kScOff / 4 + i * kWG + c), pe);
          }
          if (cg > 0) {
            const float al = esimd::exp(esimd::simd<float, 1>(m_run - mn))[0];
            l_run = l_run * al + l;
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kAlB + i * 4), al);
          } else {
            l_run = l;
          }
          m_run = mn;
        }
        esimd::barrier();
        // ---- C: P V, this item's 16 dims of o donor, 16 heads (after the earlier chunks' o rescaled) ----
        if (cg > 0) {
          const esimd::simd<float, kHq> al = esimd::slm_block_load<float, kHq>(static_cast<uint32_t>(kAlB));
#pragma unroll
          for (int hd = 0; hd < kHq; ++hd) o.template select<16, 1>(hd * 16) *= al[hd];
        }
#pragma unroll 1
        for (int sub = 0; sub < kWG / 16; ++sub) {
          if (t_lo + sub * 16 >= t_hi) break;
          const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kSlOff / 4 + sub * 16)) + half * kQsaPage;
          esimd::simd<bf16, 256> vb;  // [token][16 dims], widened exactly
          if constexpr (V4) {
            esimd::simd<uint32_t, 32> off;
            const esimd::simd<uint32_t, 16> rb = esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kD / 2) + static_cast<uint32_t>(d16 * 8);
            off.template select<16, 2>(0) = rb;
            off.template select<16, 2>(1) = rb + 4u;
            esimd::simd<uint32_t, 32> raw = esimd::gather<uint32_t, 32>(reinterpret_cast<const uint32_t *>(vp), off);
            const esimd::simd<int8_t, 128> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<int32_t, 128> w = sb;
            const esimd::simd<int32_t, 128> l4 = w & 0xF;
            const esimd::simd<float, 128> lo = l4 - ((l4 & 8) << 1), hi = w >> 4;
            vb.template select<128, 2>(0) = esimd::simd<bf16, 128>(lo);
            vb.template select<128, 2>(1) = esimd::simd<bf16, 128>(hi);
          } else {
            esimd::simd<uint8_t, 256> raw;
#pragma unroll
            for (int tl = 0; tl < 16; ++tl)
              raw.template select<16, 1>(tl * 16) = esimd::block_load<uint8_t, 16>(vp + static_cast<size_t>(sl[tl]) * kD + d16 * 16);
            const esimd::simd<int8_t, 256> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<float, 256> f = sb;
            vb = f;
          }
          esimd::simd<bf16, 256> bv;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) {
            bv.template select<16, 2>(qq * 32) = vb.template select<16, 1>(2 * qq * 16);
            bv.template select<16, 2>(qq * 32 + 1) = vb.template select<16, 1>((2 * qq + 1) * 16);
          }
          esimd::simd<float, 16> vsg;
          if constexpr (V4) {
            const int gi = d16 / 2;
            const esimd::simd<uint32_t, 16> so4 =
                (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kQsaV4Scales / 2) + static_cast<uint32_t>(gi / 2)) * 4u;
            const esimd::simd<uint32_t, 16> dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
            esimd::simd<uint32_t, 16> fb = (gi & 1 ? dw >> 16 : dw & 0xFFFFu) << 16;
            vsg = fb.template bit_cast_view<float>();
          } else {
            vsg = esimd::gather<float, 16>(vsp, esimd::simd<uint32_t, 16>(sl) * 4u);
          }
#pragma unroll
          for (int oo = 0; oo < kKv; ++oo) {
            esimd::simd<float, 128> pw;
#pragma unroll
            for (int hh = 0; hh < kG; ++hh)
              pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kScOff / 4 + (oo * kG + hh) * kWG + sub * 16)) * vsg;
            const esimd::simd<bf16, 128> ph = pw;
            const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
            esimd::simd<float, 128> c = o.template select<128, 1>(oo * 128);
            c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bv, ph);
            c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bv, pl);
            o.template select<128, 1>(oo * 128) = c;
          }
        }
        }  // the chunks
        if (i < kHq) {
          esimd::simd<float, 2> ml;
          ml[0] = m_run;
          ml[1] = l_run;
          esimd::block_store<float, 2>(part + ((static_cast<size_t>(r) * kKv + i / kG) * kNs + 1 + tg) * kG * kPS + (i % kG) * kPS, ml);
        }
#pragma unroll
        for (int hd = 0; hd < kHq; ++hd)
          esimd::block_store<float, 16>(part + ((static_cast<size_t>(r) * kKv + hd / kG) * kNs + 1 + tg) * kG * kPS + (hd % kG) * kPS + 16 + kD + half * kD + d16 * 16,
                                        o.template select<16, 1>(hd * 16));
      });
}
// XEN_LKV_DONI_G: 512-token chunks a donor work-group in prefill batches: 1 (the default), 2 or 4. 4: the fold reads a
// quarter of the partials (LkvFoldK 140 -> 96 us a 256-row batch, cold TTFT -1.2 % on a B70), but the softmax across a
// work-group's chunks is online, so the bits differ at rounding level (10K prefill ppl 5.1223 -> 5.1178); opt-in.
inline int lkv_doni_g() {
  static const int g = [] {
    const char *e = std::getenv("XEN_LKV_DONI_G");
    const int v = e ? std::atoi(e) : 1;
    return v == 2 || v == 4 ? v : 1;
  }();
  return g;
}
// XEN_LKV_DONI=0: the bf16 donor kernel (lkv_donor) for prefill batches too (A/B)
inline bool lkv_doni() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_LKV_DONI");
    return !e || std::string(e) != "0";
  }();
  return on;
}
// XEN_LKV_REST_FOLD=0: the straddling block as SIMT tiles (LkvAttnK) instead of in the fold (A/B)
inline bool lkv_rest_fold() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_LKV_REST_FOLD");
    return !e || std::string(e) != "0";
  }();
  return on;
}
// XEN_LKV_DON16: 1 = both kv groups in a work-group (NO = 2), 0 = a work-group per kv group (NO = 1); default: NO = 2 for
// prefill batches (kQsaPfTiles tiles a work-group), NO = 1 for decode steps (a tile a work-group: twice the work-groups of a
// small grid, 7.72 vs 7.76 ms a 1-row step at 10K). The same bits.
inline int lkv_don16() {
  static const int v = [] {
    const char *e = std::getenv("XEN_LKV_DON16");
    return !e ? -1 : std::string(e) != "0" ? 1 : 0;
  }();
  return v;
}
template <QsaKv KV, int TPW>
sycl::event lkv_donor_t(sycl::queue &q, const std::vector<sycl::event> &dep, int rows, const QsaLastKv &lk, const int32_t *rec, int stride, int seg_rows,
                        const bf16 *qhi, const int32_t *don, const int32_t *don_n, float *part) {
  const int m = lkv_don16();
  return (m < 0 ? TPW != 1 : m == 1) ? lkv_donor<KV, TPW, 2>(q, dep, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part)
                                     : lkv_donor<KV, TPW, 1>(q, dep, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
}
}  // namespace

QsaLkvSel qsa_lastkv_sel(const QsaScratch &sc, int rows) {
  const LkvBufs b = lkv_bufs(sc, rows);
  return {b.own, b.own_n};
}

sycl::event qsa_lastkv_begin(sycl::queue &q, const QsaShape &s, int rows, const QsaCache &c, const int32_t *rec, int stride, int seg_rows,
                             const QsaScratch &sc, const QsaLastKv &lk) {
  lkv_check(s, c, sc, lk);
  const LkvBufs B = lkv_bufs(sc, rows);
  const bf16 *qb = sc.q;
  bf16 *qhi = sc.lkv_q;
  float *ws = B.ws;
  const int R = lk.rank, win = lk.window, sink = lk.sink;
  const int32_t *sel = sc.sel, *sel_n = sc.sel_n;
  int32_t *own = B.own, *own_n = B.own_n, *rest = B.rest, *rest_n = B.rest_n, *don = B.don, *don_n = B.don_n;

  // the selection split: a selected block wholly in the own zone goes to the base attention's list, the rest (donor or
  // straddling the window's edge) to the donor tiles (rows of <= 512 blocks: every block, all own; base reads no list)
  auto e_split = q.submit([&](sycl::handler &h) {
    h.parallel_for<LkvSplitK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kQsaTopBlocks)}, {1, kQsaTopBlocks}), [=](sycl::nd_item<2> it) {
      const int r = static_cast<int>(it.get_group(0)), b = static_cast<int>(it.get_local_id(1));
      const int p = seg_row(rec, stride, seg_rows, r).pos, nblk = (p + 1) / kQsaCompress;
      const int nsel = nblk <= kQsaTopBlocks ? 0 : sel_n[r];
      const int blk = b < nsel ? sel[static_cast<size_t>(r) * kQsaTopBlocks + b] : 0;
      const bool ob = b < nsel && (blk * kQsaCompress + kQsaCompress - 1 < sink || blk * kQsaCompress > p - win);
      const bool db = b < nsel && !ob && blk * kQsaCompress >= sink && blk * kQsaCompress + kQsaCompress - 1 <= p - win;
      const bool rb = b < nsel && !ob && !db;
      const int po = sycl::exclusive_scan_over_group(it.get_group(), ob ? 1 : 0, sycl::plus<int>());
      const int pr = sycl::exclusive_scan_over_group(it.get_group(), rb ? 1 : 0, sycl::plus<int>());
      const int pd = sycl::exclusive_scan_over_group(it.get_group(), db ? 1 : 0, sycl::plus<int>());
      if (ob) own[static_cast<size_t>(r) * kQsaTopBlocks + po] = blk;
      if (rb) rest[static_cast<size_t>(r) * kQsaTopBlocks + pr] = blk;
      if (db) don[static_cast<size_t>(r) * kQsaTopBlocks + pd] = blk;
      if (b == kQsaTopBlocks - 1) own_n[r] = po + (ob ? 1 : 0), rest_n[r] = pr + (rb ? 1 : 0), don_n[r] = pd + (db ? 1 : 0);
    });
  });

  // ---- q_hi: the rope part, q nope and its unit-rms copy (a work-group of 256 per (row, head)), then Mk, dyn q ----
  const float *ra = lk.rope_a, *rb = lk.rope_b;
  auto e_pre = q.submit([&](sycl::handler &h) {
    h.depends_on(e_split);
    h.parallel_for<LkvPreK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kHq) * kD}, {1, kD}), [=](sycl::nd_item<2> it) {
      const int r = static_cast<int>(it.get_group(0)), hd = static_cast<int>(it.get_group(1)), d = static_cast<int>(it.get_local_id(1));
      const int o = hd / kG;
      const bf16 *qr = qb + (static_cast<size_t>(r) * kHq + hd) * kD;
      bf16 *out = qhi + (static_cast<size_t>(r) * kHq + hd) * kOd;
      float *w = ws + (static_cast<size_t>(r) * kHq + hd) * kWs;
      const float qv = static_cast<float>(qr[d]);
      // rope part (fp32, one rounding): q_hi[i][d] = a q0 + b q1, q_hi[i][32 + d] = -b q0 + a q1, a / b = rope_a / b[i][o][d]
      if (d < kHalf)
        for (int i = 0; i < kKv; ++i) {
          const float av = ra[(i * kKv + o) * kHalf + d], bv = rb[(i * kKv + o) * kHalf + d], q0 = qv, q1 = static_cast<float>(qr[kHalf + d]);
          out[i * kD + d] = bf16(q0 * av + q1 * bv);
          out[i * kD + kHalf + d] = bf16(-q0 * bv + q1 * av);
        }
      // q_nope and qn_u = bf16(q_nope bf16(rsqrt(mean q_nope^2 + 1e-6)))
      const float ss = sycl::reduce_over_group(it.get_group(), d >= kRot ? qv * qv : 0.f, sycl::plus<float>());
      const float inv = bfr(sycl::rsqrt(ss / kNope + 1e-6f));
      if (d >= kRot) {
        w[kWX + d - kRot] = qv;
        w[kWU + d - kRot] = bfr(qv * inv);
      }
    });
  });
  // qn = bf16(q_nope Mk[o]); a = bf16(bf16(silu(bf16(qn_u W1))) bf16(qn_u W3)); dq = bf16(a W2)
  auto e_mk = lkv_mm<false>(q, e_pre, rows, kQn, ws, MmOp{kWX, kNope, lk.mk_t, static_cast<size_t>(kNope) * kQn, kQn, kG}, MmOp{}, kWQN);
  auto e_a = lkv_mm<true>(q, e_mk, rows, R, ws, MmOp{kWU, kNope, lk.q1_b, static_cast<size_t>(kNope) * R, R, 1},
                          MmOp{kWU, kNope, lk.q3_b, static_cast<size_t>(kNope) * R, R, 1}, kWA);
  auto e_dq = lkv_mm<false>(q, e_a, rows, kQn, ws, MmOp{kWA, R, lk.q2_b, static_cast<size_t>(R) * kQn, kQn, 1}, MmOp{}, kWDQ);
  // q_hi's nope = bf16(qn + tanh(dq) rms(qn))
  return q.submit([&](sycl::handler &h) {
    h.depends_on(e_dq);
    h.parallel_for<LkvQfinK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kHq) * kD}, {1, kD}), [=](sycl::nd_item<2> it) {
      const int r = static_cast<int>(it.get_group(0)), hd = static_cast<int>(it.get_group(1)), d = static_cast<int>(it.get_local_id(1));
      const float *w = ws + (static_cast<size_t>(r) * kHq + hd) * kWs;
      bf16 *out = qhi + (static_cast<size_t>(r) * kHq + hd) * kOd;
      float sq = 0.f;
      for (int f2 = d; f2 < kQn; f2 += kD) sq += w[kWQN + f2] * w[kWQN + f2];
      const float rms = sycl::sqrt(sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>()) / kQn + 1e-6f);
      for (int f2 = d; f2 < kQn; f2 += kD) {
        const int i = f2 / kNope, f = f2 % kNope;
        out[i * kD + kRot + f] = bf16(w[kWQN + f2] + sycl::tanh(w[kWDQ + f2]) * rms);
      }
    });
  });
}

sycl::event qsa_lastkv_end(sycl::queue &q, const QsaShape &s, int rows, int ldy, const QsaCache &c, const int32_t *rec, int stride, int seg_rows,
                           const QsaScratch &sc, const QsaLastKv &lk, int base_tpw) {
  lkv_check(s, c, sc, lk);
  const LkvBufs B = lkv_bufs(sc, rows);
  const int R = lk.rank, win = lk.window, sink = lk.sink, slot_pages = c.slot_pages, dslot_pages = lk.donor.slot_pages;
  const bf16 *qb = sc.q, *qhi = sc.lkv_q;
  float *part = B.part, *ws = B.ws;
  const float *bpart = sc.part;
  const int32_t *rest = B.rest, *rest_n = B.rest_n, *own_n = B.own_n, *don = B.don, *don_n = B.don_n;
  const int bslots = qsa_part_slots(base_tpw);
  // the donor attention's tokens a partials' slot: base_tpw tiles, times G chunks on integer XMX (prefill batches)
  const int dg = base_tpw == kQsaPfTiles && s.kv != QsaKv::bf16 && lkv_doni() ? lkv_doni_g() : 1;
  const int dtpw = base_tpw * dg;
  const int ns = lkv_ns(dtpw);  // the partials' slots a (row, kv group)

  // ---- the rest's tiles: a work-group of 64 (a token each) per (row, kv group, tile of the rest blocks' tokens): both zones'
  // scores of the group's 8 heads (a straddling block's own tokens score q . k own), the tile's max / sum and o own | o donor ----
  auto tiles = [&](auto kvtag) {
    constexpr QsaKv KV = decltype(kvtag)::value;
    const uint8_t *ko = c.k, *vo = c.v, *kd = lk.donor.k, *vd = lk.donor.v;
    const float *kso = c.ks, *vso = c.vs, *ksd = lk.donor.ks, *vsd = lk.donor.vs;
    const int32_t *kvp0 = c.kv_pages, *dp0 = lk.donor.pages;
    return q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> qo(sycl::range<1>(kG * kD), h), qd(sycl::range<1>(kG * kOd), h);
      sycl::local_accessor<float, 1> pr(sycl::range<1>(kG * kTile), h), ss(sycl::range<1>(kG * kTile), h);
      sycl::local_accessor<int32_t, 1> slo(sycl::range<1>(kTile), h), sd0(sycl::range<1>(kTile), h);
      h.parallel_for<LkvAttnK<KV>>(sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(kKv), static_cast<size_t>(kTile)}, {1, 1, kTile}),
                                    [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
        const int r = static_cast<int>(it.get_group(0)), o = static_cast<int>(it.get_group(1)), t = static_cast<int>(it.get_group(2));
        const int i = static_cast<int>(it.get_local_id(2));
        const auto grp = it.get_group();
        const SegRow sr = seg_row(rec, stride, seg_rows, r);
        const int p = sr.pos, ntok = (p + 1) / kQsaCompress <= kQsaTopBlocks ? 0 : rest_n[r] * kQsaCompress;
        if (t * kTile >= ntok) return;  // the whole work-group
        for (int e = i; e < kG * kD; e += kTile) qo[e] = static_cast<float>(qb[(static_cast<size_t>(r) * kHq + o * kG) * kD + e]);
        for (int e = i; e < kG * kOd; e += kTile) qd[e] = static_cast<float>(qhi[(static_cast<size_t>(r) * kHq + o * kG) * kOd + e]);
        const int lt = t * kTile + i;
        const bool live = lt < ntok;
        const int tok = live ? rest[static_cast<size_t>(r) * kQsaTopBlocks + lt / kQsaCompress] * kQsaCompress + lt % kQsaCompress : 0;
        const bool own = tok > p - win || tok < sink;
        const int32_t *kvp = kvp0 + static_cast<size_t>(sr.slot) * slot_pages, *dp = dp0 + static_cast<size_t>(sr.slot) * dslot_pages;
        const size_t so = (static_cast<size_t>(kvp[tok >> 6]) * kKv + o) * kQsaPage + (tok & 63);
        const size_t s0 = (static_cast<size_t>(dp[tok >> 6]) * kKv + 0) * kQsaPage + (tok & 63);
        slo[i] = !live ? -1 : own ? static_cast<int32_t>(so) : -2;
        sd0[i] = static_cast<int32_t>(s0);  // kv head 1: s0 + 64 (the same page)
        const bool any_don = sycl::any_of_group(grp, live && !own);
        sycl::group_barrier(grp);
        // the scores: a sub-group of 16 per token (lanes over dims: coalesced K rows), 4 sub-groups over the tile
        {
          const auto sg = it.get_sub_group();
          const int sgi = static_cast<int>(sg.get_group_linear_id()), ln = static_cast<int>(sg.get_local_linear_id());
          for (int tt = sgi; tt < kTile; tt += kTile / 16) {
            const int32_t sl = slo[tt];
            float acc[kG];
            #pragma unroll
            for (int hh = 0; hh < kG; ++hh) acc[hh] = 0.f;
            if (sl >= 0) {
              #pragma unroll
              for (int j = 0; j < kD / 16; ++j) {
                const int dd = j * 16 + ln;
                const float kv = k_at<KV>(ko, kso, static_cast<size_t>(sl), dd);
                #pragma unroll
                for (int hh = 0; hh < kG; ++hh) acc[hh] += qo[hh * kD + dd] * kv;
              }
            } else if (sl == -2) {
              const size_t a0 = static_cast<size_t>(sd0[tt]), a1 = a0 + kQsaPage;
              #pragma unroll
              for (int j = 0; j < kD / 16; ++j) {
                const int dd = j * 16 + ln;
                const float k0 = k_at<KV>(kd, ksd, a0, dd), k1 = k_at<KV>(kd, ksd, a1, dd);
                #pragma unroll
                for (int hh = 0; hh < kG; ++hh) acc[hh] += qd[hh * kOd + dd] * k0 + qd[hh * kOd + kD + dd] * k1;
              }
            }
            #pragma unroll
            for (int hh = 0; hh < kG; ++hh) {
              const float v = sycl::reduce_over_group(sg, acc[hh], sycl::plus<float>());
              if (ln == 0) ss[hh * kTile + tt] = v;
            }
          }
        }
        sycl::group_barrier(grp);
        float *pb = part + ((static_cast<size_t>(r) * kKv + o) * ns + t) * kG * kPS;
        #pragma unroll
        for (int hh = 0; hh < kG; ++hh) {
          const float sv = live ? ss[hh * kTile + i] * (1.f / 16.f) : -INFINITY;
          const float mh = sycl::reduce_over_group(grp, sv, sycl::maximum<float>());
          const float pv = live ? sycl::exp(sv - mh) : 0.f;
          pr[hh * kTile + i] = pv;
          const float lh = sycl::reduce_over_group(grp, pv, sycl::plus<float>());
          if (i == 0) pb[hh * kPS + 0] = mh, pb[hh * kPS + 1] = lh;
        }
        sycl::group_barrier(grp);
        const int nt = sycl::min(ntok - t * kTile, kTile);
        // P V: three passes (o own | o donor kv 0 | kv 1; the donor's only with donor tokens in the tile), item i takes
        // dims i + 64 j (j < 4) of the pass, all 8 heads
        for (int pass = 0; pass < 3; ++pass) {
          float acc[4][kG];
          #pragma unroll
          for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int hh = 0; hh < kG; ++hh) acc[j][hh] = 0.f;
          if (pass == 0 || any_don)
            for (int tt = 0; tt < nt; ++tt) {
              const int32_t sl = slo[tt];
              if (pass == 0 ? sl < 0 : sl != -2) continue;
              const uint8_t *vb = pass == 0 ? vo : vd;
              const float *vsb = pass == 0 ? vso : vsd;
              const size_t slot = pass == 0 ? static_cast<size_t>(sl) : static_cast<size_t>(sd0[tt]) + (pass == 2 ? kQsaPage : 0);
              float p8[kG];
              #pragma unroll
              for (int hh = 0; hh < kG; ++hh) p8[hh] = pr[hh * kTile + tt];
              #pragma unroll
              for (int j = 0; j < 4; ++j) {
                const float vv = v_at<KV>(vb, vsb, slot, i + kTile * j);
                #pragma unroll
                for (int hh = 0; hh < kG; ++hh) acc[j][hh] += p8[hh] * vv;
              }
            }
          #pragma unroll
          for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int hh = 0; hh < kG; ++hh) pb[hh * kPS + 16 + pass * kD + i + kTile * j] = acc[j][hh];
        }
      });
    });
  };
  if (s.kv != QsaKv::i8v4 && s.kv != QsaKv::i8 && s.kv != QsaKv::bf16) throw std::invalid_argument("qsa_lastkv: KV int8, int8-v4 or bf16");
  // the straddling block (at most kQsaCompress tokens a row): in the fold (the default), or as SIMT tiles (XEN_LKV_REST_FOLD=0)
  const bool rfold = lkv_rest_fold();
  sycl::event e1;
  if (!rfold) {
    if (s.kv == QsaKv::i8v4) e1 = tiles(std::integral_constant<QsaKv, QsaKv::i8v4>{});
    else if (s.kv == QsaKv::i8) e1 = tiles(std::integral_constant<QsaKv, QsaKv::i8>{});
    else e1 = tiles(std::integral_constant<QsaKv, QsaKv::bf16>{});
  }
  // the wholly-donor blocks on XMX (slots 1 .. of part)
  {
    // (rfold: no tiles launch; the in-order queue orders the donor kernel after begin / the base attention, as it
    // ordered the tiles; an empty event must not be a dependency: step graphs refuse events from outside the graph)
    const std::vector<sycl::event> e_t = rfold ? std::vector<sycl::event>{} : std::vector<sycl::event>{e1};
    if (base_tpw == kQsaPfTiles && s.kv != QsaKv::bf16 && lkv_doni()) {
      const sycl::event e_c = lkv_qcode(q, e_t, rows, qhi, B.img);
      auto go = [&](auto gtag) {
        constexpr int G = decltype(gtag)::value;
        return s.kv == QsaKv::i8v4 ? lkv_donor_i<QsaKv::i8v4, G>(q, {e_c}, rows, lk, rec, stride, seg_rows, B.img, don, don_n, part)
                                   : lkv_donor_i<QsaKv::i8, G>(q, {e_c}, rows, lk, rec, stride, seg_rows, B.img, don, don_n, part);
      };
      e1 = dg == 4 ? go(std::integral_constant<int, 4>{}) : dg == 2 ? go(std::integral_constant<int, 2>{}) : go(std::integral_constant<int, 1>{});
    } else if (base_tpw == kQsaPfTiles) {
      if (s.kv == QsaKv::i8v4) e1 = lkv_donor_t<QsaKv::i8v4, kQsaPfTiles>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
      else if (s.kv == QsaKv::i8) e1 = lkv_donor_t<QsaKv::i8, kQsaPfTiles>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
      else e1 = lkv_donor_t<QsaKv::bf16, kQsaPfTiles>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
    } else if (base_tpw == 1) {
      if (s.kv == QsaKv::i8v4) e1 = lkv_donor_t<QsaKv::i8v4, 1>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
      else if (s.kv == QsaKv::i8) e1 = lkv_donor_t<QsaKv::i8, 1>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
      else e1 = lkv_donor_t<QsaKv::bf16, 1>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
    } else {
      throw std::invalid_argument("qsa_lastkv: the base attention's tiles per work-group are 1 or kQsaPfTiles");
    }
  }

  // ---- the fold: the base attention's own-zone tile groups (o[256] | max, sum) and the rest's tiles (LSE), out own / out
  // don (bf16), oh_u; then Mv, dyn o, the combine and the gate ----
  auto fold = [&](auto kvtag) {
   constexpr QsaKv KV = decltype(kvtag)::value;
   const uint8_t *ko = c.k, *vo = c.v, *kd = lk.donor.k, *vd = lk.donor.v;
   const float *kso = c.ks, *vso = c.vs, *ksd = lk.donor.ks, *vsd = lk.donor.vs;
   const int32_t *kvp0 = c.kv_pages, *dp0 = lk.donor.pages;
   return q.submit([&](sycl::handler &h) {
    h.depends_on(e1);  // the donor kernel's event (always launched)
    h.parallel_for<LkvFoldK<KV>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kHq) * kD}, {1, kD}), [=](sycl::nd_item<2> it) {
      const int r = static_cast<int>(it.get_group(0)), hd = static_cast<int>(it.get_group(1)), d = static_cast<int>(it.get_local_id(1));
      const int o = hd / kG, hh = hd % kG;
      const SegRow sr = seg_row(rec, stride, seg_rows, r);
      const int p = sr.pos, nblk = (p + 1) / kQsaCompress;
      const bool every = nblk <= kQsaTopBlocks;
      const int ntb = (every ? nblk : own_n[r]) * kQsaCompress + (p + 1 - nblk * kQsaCompress);  // >= 1 (the open block)
      const int nb = ((ntb + kTile - 1) / kTile + base_tpw - 1) / base_tpw;
      const int nr = every || rfold ? 0 : (rest_n[r] * kQsaCompress + kTile - 1) / kTile;  // 0 or 1 (slot 0)
      // rfold: the straddling block's tokens scored here (a group sum over the 256 items), own or donor by position
      const int nrt = every || !rfold ? 0 : sycl::min(rest_n[r], 1) * kQsaCompress;
      float rs[kQsaCompress];
      bool rown[kQsaCompress];
      size_t rso[kQsaCompress], rsd[kQsaCompress];
      {
        const float qo = static_cast<float>(qb[(static_cast<size_t>(r) * kHq + hd) * kD + d]);
        const float q0 = static_cast<float>(qhi[(static_cast<size_t>(r) * kHq + hd) * kOd + d]);
        const float q1 = static_cast<float>(qhi[(static_cast<size_t>(r) * kHq + hd) * kOd + kD + d]);
        const int32_t *kvp = kvp0 + static_cast<size_t>(sr.slot) * slot_pages, *dp = dp0 + static_cast<size_t>(sr.slot) * dslot_pages;
#pragma unroll
        for (int t = 0; t < kQsaCompress; ++t) {
          rs[t] = -INFINITY;
          rown[t] = false;
          rso[t] = rsd[t] = 0;
          if (t < nrt) {  // (uniform over the work-group)
            const int tok = rest[static_cast<size_t>(r) * kQsaTopBlocks] * kQsaCompress + t;
            rown[t] = tok > p - win || tok < sink;
            rso[t] = (static_cast<size_t>(kvp[tok >> 6]) * kKv + o) * kQsaPage + (tok & 63);
            rsd[t] = (static_cast<size_t>(dp[tok >> 6]) * kKv) * kQsaPage + (tok & 63);
            const float part_d = rown[t] ? qo * k_at<KV>(ko, kso, rso[t], d)
                                         : q0 * k_at<KV>(kd, ksd, rsd[t], d) + q1 * k_at<KV>(kd, ksd, rsd[t] + kQsaPage, d);
            rs[t] = sycl::reduce_over_group(it.get_group(), part_d, sycl::plus<float>()) * (1.f / 16.f);
          }
        }
      }
      const int nd = every ? 0 : ((don_n[r] * kQsaCompress + kTile - 1) / kTile + dtpw - 1) / dtpw;  // slots 1 ..
      const float *bb = bpart + (static_cast<size_t>(r * kKv + o) * bslots * kG + hh) * (kD + 16);
      const size_t bts = static_cast<size_t>(kG) * (kD + 16);
      const float *pb = part + ((static_cast<size_t>(r) * kKv + o) * ns) * kG * kPS + static_cast<size_t>(hh) * kPS;
      const size_t ts = static_cast<size_t>(kG) * kPS;
      float M = -INFINITY;
#pragma unroll 8
      for (int t = 0; t < nb; ++t) M = sycl::fmax(M, bb[t * bts + kD]);
#pragma unroll 8
      for (int t = 0; t < nr; ++t) M = sycl::fmax(M, pb[t * ts]);
#pragma unroll 8
      for (int t = 1; t <= nd; ++t) M = sycl::fmax(M, pb[t * ts]);
#pragma unroll
      for (int t = 0; t < kQsaCompress; ++t) M = sycl::fmax(M, rs[t]);
      float L = 0.f, Oo = 0.f, O0 = 0.f, O1 = 0.f;
#pragma unroll 8
      for (int t = 0; t < nb; ++t) {
        const float e = sycl::exp(bb[t * bts + kD] - M);
        L += bb[t * bts + kD + 1] * e;
        Oo += bb[t * bts + d] * e;
      }
#pragma unroll 8
      for (int t = 0; t < nr; ++t) {
        const float e = sycl::exp(pb[t * ts] - M);
        L += pb[t * ts + 1] * e;
        Oo += pb[t * ts + 16 + d] * e;
        O0 += pb[t * ts + 16 + kD + d] * e;
        O1 += pb[t * ts + 16 + 2 * kD + d] * e;
      }
#pragma unroll 8
      for (int t = 1; t <= nd; ++t) {  // the donor attention's tile groups (o donor only)
        const float e = sycl::exp(pb[t * ts] - M);
        L += pb[t * ts + 1] * e;
        O0 += pb[t * ts + 16 + kD + d] * e;
        O1 += pb[t * ts + 16 + 2 * kD + d] * e;
      }
#pragma unroll
      for (int t = 0; t < kQsaCompress; ++t) {
        if (t >= nrt) break;
        const float e = sycl::exp(rs[t] - M);
        L += e;
        if (rown[t]) {
          Oo += e * v_at<KV>(vo, vso, rso[t], d);
        } else {
          O0 += e * v_at<KV>(vd, vsd, rsd[t], d);
          O1 += e * v_at<KV>(vd, vsd, rsd[t] + kQsaPage, d);
        }
      }
      float *w = ws + (static_cast<size_t>(r) * kHq + hd) * kWs;
      const float h0 = bfr(O0 / L), h1 = bfr(O1 / L);
      w[kWOWN + d] = bfr(Oo / L);
      w[kWOH + d] = h0;
      w[kWOH + kD + d] = h1;
      // oh_u = bf16(out_don bf16(rsqrt(mean out_don^2 + 1e-6)))
      const float sqo = sycl::reduce_over_group(it.get_group(), h0 * h0 + h1 * h1, sycl::plus<float>());
      const float invo = bfr(sycl::rsqrt(sqo / kOd + 1e-6f));
      w[kWOHU + d] = bfr(h0 * invo);
      w[kWOHU + kD + d] = bfr(h1 * invo);
    });
  });
  };
  sycl::event e_fold = s.kv == QsaKv::i8v4 ? fold(std::integral_constant<QsaKv, QsaKv::i8v4>{})
                       : s.kv == QsaKv::i8 ? fold(std::integral_constant<QsaKv, QsaKv::i8>{})
                                           : fold(std::integral_constant<QsaKv, QsaKv::bf16>{});
  // o_lin = bf16(out_don Mv[:, (o, .)]); g = bf16(bf16(silu(bf16(oh_u Wo1))) bf16(qn_u Woq)); do = bf16(g Wo2)
  auto e_ol = lkv_mm<false>(q, e_fold, rows, kD, ws, MmOp{kWOH, kOd, lk.mv_b, static_cast<size_t>(kD), kOd, kG}, MmOp{}, kWOL);
  auto e_g = lkv_mm<true>(q, e_ol, rows, R, ws, MmOp{kWOHU, kOd, lk.o1_b, static_cast<size_t>(kOd) * R, R, 1},
                          MmOp{kWU, kNope, lk.oq_b, static_cast<size_t>(kNope) * R, R, 1}, kWG);
  auto e_do = lkv_mm<false>(q, e_g, rows, kD, ws, MmOp{kWG, R, lk.o2_b, static_cast<size_t>(R) * kD, kD, 1}, MmOp{}, kWDO);
  const float *y = sc.y;
  bf16 *attn = sc.attn;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(e_do);
    h.parallel_for<LkvOutK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kHq) * kD}, {1, kD}), [=](sycl::nd_item<2> it) {
      const int r = static_cast<int>(it.get_group(0)), hd = static_cast<int>(it.get_group(1)), d = static_cast<int>(it.get_local_id(1));
      const float *w = ws + (static_cast<size_t>(r) * kHq + hd) * kWs;
      const float ol = w[kWOL + d];
      const float olr = sycl::sqrt(sycl::reduce_over_group(it.get_group(), ol * ol, sycl::plus<float>()) / kD + 1e-6f);
      const float comb = bfr(w[kWOWN + d] + ol + sycl::tanh(w[kWDO + d]) * olr);
      const float gt = bfr(y[static_cast<size_t>(r) * ldy + hd * 2 * kD + kD + d]);
      const float sg = bfr(1.f / (1.f + sycl::exp(-gt)));
      attn[(static_cast<size_t>(r) * kHq + hd) * kD + d] = bf16(comb * sg);
    });
  });
}

}  // namespace xenithium::kernels
