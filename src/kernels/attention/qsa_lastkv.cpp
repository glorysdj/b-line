// Apache-2.0 (see LICENSE, NOTICE). LastKV-Qwen4 consumer attention for the B-Line port (qsa.hpp "LastKV consumers",
// docs/lastkv-qwen4.md): three launches after a consumer layer's prep / score / select:
//   lkv_qhi    the donor-aligned queries q_hi [row][head][2][256] (rope cross-head rotation, Mk nope projection, dyn q)
//   lkv_attn   per (row, kv group, 64-token tile of the selection): both zones' scores of the group's 8 heads, the tile's
//              max / sum and its unnormalised o own [256] | o donor [512]
//   lkv_merge  per (row, head): the tiles' LSE fold, out_own / out_don (bf16), Mv + dyn o, the sigmoid gate -> sc.attn
// Plain SYCL (no ESIMD), the rounding points of LastKV's reference (bf16 bmm outputs, fp32 softmax and combine).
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
constexpr int kOAll = kD + kOd;     // 768: o own | o donor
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

}  // namespace

size_t qsa_lastkv_q_elems(const QsaShape &s, int rows) { return static_cast<size_t>(rows) * s.hq() * kOd; }
size_t qsa_lastkv_part_floats(const QsaShape &s, int rows) {
  return static_cast<size_t>(rows) * s.hkv() * kT * kG * kPS + static_cast<size_t>(rows) * s.hq() * kWs +
         static_cast<size_t>(rows) * (3 * kQsaTopBlocks + 3);  // + the split selection (int32)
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
// decode steps (fewer than 8 rows): a row per work-group, 16 k slices (the weights' loads spread); else 8 rows, 4 slices
template <bool PAIR>
sycl::event lkv_mm(sycl::queue &q, sycl::event dep, int rows, int n, float *ws, MmOp a, MmOp b, int yoff) {
  return rows < 8 ? lkv_mm_k<PAIR, 1, 16>(q, dep, rows, n, ws, a, b, yoff) : lkv_mm_k<PAIR, 8, 4>(q, dep, rows, n, ws, a, b, yoff);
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
};
inline LkvBufs lkv_bufs(const QsaScratch &sc, int rows) {
  LkvBufs b;
  b.part = sc.lkv_part;
  b.ws = b.part + static_cast<size_t>(rows) * kKv * kT * kG * kPS;
  b.own = reinterpret_cast<int32_t *>(b.ws + static_cast<size_t>(rows) * kHq * kWs);
  b.own_n = b.own + static_cast<size_t>(rows) * kQsaTopBlocks;
  b.rest = b.own_n + rows;
  b.rest_n = b.rest + static_cast<size_t>(rows) * kQsaTopBlocks;
  b.don = b.rest_n + rows;
  b.don_n = b.don + static_cast<size_t>(rows) * kQsaTopBlocks;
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
// folded into P) into o donor. States to part[r][o][1 + tile group][head] (max, sum | o donor at 16 + 256). ----
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
template <QsaKv KV, int TPW>
class LkvDonK;

template <QsaKv KV, int TPW>
sycl::event lkv_donor(sycl::queue &q, sycl::event dep, int rows, const QsaLastKv &lk, const int32_t *rec, int stride, int seg_rows,
                      const bf16 *qhi, const int32_t *don, const int32_t *don_n, float *part) {
  constexpr bool I8 = KV != QsaKv::bf16;
  constexpr bool V4 = KV == QsaKv::i8v4;
  constexpr int kI = 32, kE = I8 ? 1 : 2;
  constexpr int kTokOff = 0, kKs0 = 64, kKs1 = 128, kVs0 = 192, kVs1 = 256, kSpOff = 320;  // floats / ints
  constexpr int kScOff = kSpOff + kI * kG * 16, kPvOff = kScOff + kG * kTile, kAlOff = kPvOff + kG * kTile;
  constexpr int kSlm = (kAlOff + 16) * 4;
  constexpr int kTG = (kT + TPW - 1) / TPW;
  const uint8_t *kp = lk.donor.k, *vp = lk.donor.v;
  const float *ksp = lk.donor.ks, *vsp = lk.donor.vs;
  const int32_t *pages0 = lk.donor.pages;
  const int slot_pages = lk.donor.slot_pages;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(dep);
    h.parallel_for<LkvDonK<KV, TPW>>(
        sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(kKv), static_cast<size_t>(kTG) * kI}, {1, 1, kI}),
        [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlm>();
          const int r = static_cast<int>(it.get_group(0)), o = static_cast<int>(it.get_group(1)), tg = static_cast<int>(it.get_group(2));
          const int i = static_cast<int>(it.get_local_id(2)), half = i / 16, d16 = i % 16;
          const SegRow srw = seg_row(rec, stride, seg_rows, r);
          const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
          const int ntok = nblk <= kQsaTopBlocks ? 0 : don_n[r] * kQsaCompress;
          if (tg * TPW * kTile >= ntok) return;
          const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
          auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
          // the A operand: q_hi of the group's 8 heads, this item's 16 dims [head][16]
          esimd::simd<bf16, kG * 16> qa;
#pragma unroll
          for (int hh = 0; hh < kG; ++hh)
            qa.template select<16, 1>(hh * 16) =
                esimd::block_load<bf16, 16>(qhi + (static_cast<size_t>(r) * kHq + o * kG + hh) * kOd + half * kD + d16 * 16);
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
          esimd::simd<float, 128> o8(0.f);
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
              esimd::simd<float, 128> c8(0.f);
              c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk, qa);
              esimd::slm_block_store<float, 128>(so(kSpOff + i * 128), c8);
              esimd::barrier();
              if (i < 16) {  // outputs [8 i, 8 i + 8) = head i / 2, tokens 8 (i % 2) ..: both halves' dim groups in order
                esimd::simd<float, 8> a0(0.f), a1(0.f);
#pragma unroll
                for (int dg = 0; dg < 16; ++dg) a0 += esimd::slm_block_load<float, 8>(so(kSpOff + dg * 128 + i * 8));
#pragma unroll
                for (int dg = 16; dg < 32; ++dg) a1 += esimd::slm_block_load<float, 8>(so(kSpOff + dg * 128 + i * 8));
                const int hh = i / 2, tl0 = (i % 2) * 8;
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
            if (i < kG) {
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
              for (int hh = 0; hh < kG; ++hh) o8.template select<16, 1>(hh * 16) *= al[hh];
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
              esimd::simd<float, 128> pw;
#pragma unroll
              for (int hh = 0; hh < kG; ++hh) pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + hh * kTile + sub * 16));
              if constexpr (V4) {
                const int gi = d16 / 2;  // this item's 16 dims: one 32-dim scale group
                const esimd::simd<uint32_t, 16> so4 =
                    (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kQsaV4Scales / 2) + static_cast<uint32_t>(gi / 2)) * 4u;
                const esimd::simd<uint32_t, 16> dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
                esimd::simd<uint32_t, 16> fb = (gi & 1 ? dw >> 16 : dw & 0xFFFFu) << 16;
                const esimd::simd<float, 16> vsg = fb.template bit_cast_view<float>();
#pragma unroll
                for (int hh = 0; hh < kG; ++hh) pw.template select<16, 1>(hh * 16) *= vsg;
              } else if constexpr (I8) {
                const esimd::simd<float, 16> vsg = esimd::slm_block_load<float, 16>(so((half ? kVs1 : kVs0) + sub * 16));
#pragma unroll
                for (int hh = 0; hh < kG; ++hh) pw.template select<16, 1>(hh * 16) *= vsg;
              }
              esimd::simd<bf16, 128> ph = pw;
              esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
              o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, bv, ph);
              o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, bv, pl);
            }
          }
          float *pb = part + ((static_cast<size_t>(r) * kKv + o) * kT + 1 + tg) * kG * kPS;
          if (i < kG) {
            esimd::simd<float, 2> ml;
            ml[0] = Mrun;
            ml[1] = Lrun;
            esimd::block_store<float, 2>(pb + i * kPS, ml);
          }
#pragma unroll
          for (int hh = 0; hh < kG; ++hh)
            esimd::block_store<float, 16>(pb + hh * kPS + 16 + kD + half * kD + d16 * 16, o8.template select<16, 1>(hh * 16));
        });
  });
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
        float *pb = part + ((static_cast<size_t>(r) * kKv + o) * kT + t) * kG * kPS;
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
  sycl::event e1;
  if (s.kv == QsaKv::i8v4) e1 = tiles(std::integral_constant<QsaKv, QsaKv::i8v4>{});
  else if (s.kv == QsaKv::i8) e1 = tiles(std::integral_constant<QsaKv, QsaKv::i8>{});
  else if (s.kv == QsaKv::bf16) e1 = tiles(std::integral_constant<QsaKv, QsaKv::bf16>{});
  else throw std::invalid_argument("qsa_lastkv: KV int8, int8-v4 or bf16");
  // the wholly-donor blocks on XMX (slots 1 .. of part)
  {
    const sycl::event e_t = e1;
    if (base_tpw == kQsaPfTiles) {
      if (s.kv == QsaKv::i8v4) e1 = lkv_donor<QsaKv::i8v4, kQsaPfTiles>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
      else if (s.kv == QsaKv::i8) e1 = lkv_donor<QsaKv::i8, kQsaPfTiles>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
      else e1 = lkv_donor<QsaKv::bf16, kQsaPfTiles>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
    } else if (base_tpw == 1) {
      if (s.kv == QsaKv::i8v4) e1 = lkv_donor<QsaKv::i8v4, 1>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
      else if (s.kv == QsaKv::i8) e1 = lkv_donor<QsaKv::i8, 1>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
      else e1 = lkv_donor<QsaKv::bf16, 1>(q, e_t, rows, lk, rec, stride, seg_rows, qhi, don, don_n, part);
    } else {
      throw std::invalid_argument("qsa_lastkv: the base attention's tiles per work-group are 1 or kQsaPfTiles");
    }
  }

  // ---- the fold: the base attention's own-zone tile groups (o[256] | max, sum) and the rest's tiles (LSE), out own / out
  // don (bf16), oh_u; then Mv, dyn o, the combine and the gate ----
  auto e_fold = q.submit([&](sycl::handler &h) {
    h.depends_on(e1);
    h.parallel_for<LkvFoldK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kHq) * kD}, {1, kD}), [=](sycl::nd_item<2> it) {
      const int r = static_cast<int>(it.get_group(0)), hd = static_cast<int>(it.get_group(1)), d = static_cast<int>(it.get_local_id(1));
      const int o = hd / kG, hh = hd % kG;
      const int p = seg_row(rec, stride, seg_rows, r).pos, nblk = (p + 1) / kQsaCompress;
      const bool every = nblk <= kQsaTopBlocks;
      const int ntb = (every ? nblk : own_n[r]) * kQsaCompress + (p + 1 - nblk * kQsaCompress);  // >= 1 (the open block)
      const int nb = ((ntb + kTile - 1) / kTile + base_tpw - 1) / base_tpw;
      const int nr = every ? 0 : (rest_n[r] * kQsaCompress + kTile - 1) / kTile;  // 0 or 1 (slot 0)
      const int nd = every ? 0 : ((don_n[r] * kQsaCompress + kTile - 1) / kTile + base_tpw - 1) / base_tpw;  // slots 1 ..
      const float *bb = bpart + (static_cast<size_t>(r * kKv + o) * bslots * kG + hh) * (kD + 16);
      const size_t bts = static_cast<size_t>(kG) * (kD + 16);
      const float *pb = part + ((static_cast<size_t>(r) * kKv + o) * kT) * kG * kPS + static_cast<size_t>(hh) * kPS;
      const size_t ts = static_cast<size_t>(kG) * kPS;
      float M = -INFINITY;
      for (int t = 0; t < nb; ++t) M = sycl::fmax(M, bb[t * bts + kD]);
      for (int t = 0; t < nr; ++t) M = sycl::fmax(M, pb[t * ts]);
      for (int t = 1; t <= nd; ++t) M = sycl::fmax(M, pb[t * ts]);
      float L = 0.f, Oo = 0.f, O0 = 0.f, O1 = 0.f;
      for (int t = 0; t < nb; ++t) {
        const float e = sycl::exp(bb[t * bts + kD] - M);
        L += bb[t * bts + kD + 1] * e;
        Oo += bb[t * bts + d] * e;
      }
      for (int t = 0; t < nr; ++t) {
        const float e = sycl::exp(pb[t * ts] - M);
        L += pb[t * ts + 1] * e;
        Oo += pb[t * ts + 16 + d] * e;
        O0 += pb[t * ts + 16 + kD + d] * e;
        O1 += pb[t * ts + 16 + 2 * kD + d] * e;
      }
      for (int t = 1; t <= nd; ++t) {  // the donor attention's tile groups (o donor only)
        const float e = sycl::exp(pb[t * ts] - M);
        L += pb[t * ts + 1] * e;
        O0 += pb[t * ts + 16 + kD + d] * e;
        O1 += pb[t * ts + 16 + 2 * kD + d] * e;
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
