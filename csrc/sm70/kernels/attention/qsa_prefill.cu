// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: SM70 Quantized QSA Sparse Prefill
// (Direct SMEM Bytemap + Hash Fallback Union Plan + 512t Split-D BM=64 BN=64
// HMMA884 Forward across FP16 / INT8 / FP8_E4M3 / TQ4_NC KV, G=8 [8x8] &
// G=4 [16x4], Optional Fused Sigmoid Gate). Zero getenv, regs <= 128, lmem == 0.

#include "dcp_hmma_common.cuh"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace onecat::qsa_detail {

size_t qsa_sparse_prefill_union_workspace_bytes(int32_t num_tokens,
                                                int32_t gqa_ratio,
                                                int32_t topk_num_pages);

OnecatStatus launch_qsa_sparse_prefill_union_d256(
    const OnecatQsaSparseAttnDesc* d, const __half* q_gate,
    cudaStream_t stream);

}  // namespace onecat::qsa_detail

namespace {

using onecat::dcp_detail::DcpKvPrefillBuf;
using onecat::dcp_detail::kDcpLog2E;

constexpr int32_t kQsaPrefillHashCap = 4096;
constexpr int32_t kQsaPrefillHashMask = kQsaPrefillHashCap - 1;

// ============================================================================
// Stage 1: 512-Thread Union Plan Kernel (kGroupToks = 8 for G%8==0, 16 for G%4)
//   - Fast path (same_seq && tile_active_pages <= 32768 [G=8] / 16384 [G=4]):
//     zero-collision direct SMEM bytemap/wordmap with warp-ballot compaction.
//   - Fallback path (multi-sequence boundary groups or >512K / >256K ctx):
//     64-bit (phys_block, logical_page) SMEM hash table (prefix-cache safe).
// ============================================================================

template <int32_t kGroupToks>
__global__ __launch_bounds__(512, 2) void qsa_sparse_page16_union_plan_kernel(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    int32_t* __restrict__ group_phys, int32_t* __restrict__ group_lp,
    typename std::conditional<(kGroupToks == 8), uint8_t, uint16_t>::type*
        __restrict__ group_qmask,
    int32_t* __restrict__ group_num_pages, int32_t num_seqs, int32_t num_tokens,
    int32_t topk_num_pages, int32_t max_blocks_per_seq,
    int32_t max_union_pages) {
  using MaskT =
      typename std::conditional<(kGroupToks == 8), uint8_t, uint16_t>::type;
  constexpr int32_t kThreads = 512;
  constexpr int32_t kBsWords = 8192;  // 32 KiB direct SMEM map
  constexpr int32_t kSlotsPerWord = (kGroupToks == 8) ? 4 : 2;
  constexpr int32_t kSlotShift = (kGroupToks == 8) ? 2 : 1;
  constexpr int32_t kSlotMask = kSlotsPerWord - 1;
  constexpr int32_t kDirectMaxPages = kBsWords * kSlotsPerWord;
  constexpr uint32_t kEntryMask = (kGroupToks == 8) ? 0xFFu : 0xFFFFu;
  constexpr unsigned long long kEmptyKey = 0xFFFFFFFFFFFFFFFFULL;

  __shared__ __align__(16) union {
    struct {
      uint32_t s_bs[kBsWords];                 // 32,768 B
      uint16_t s_used_lp[kQsaPrefillHashCap];  //  8,192 B
    } dir;
    struct {
      unsigned long long s_keys[kQsaPrefillHashCap];  // 32,768 B
      uint32_t s_masks[kQsaPrefillHashCap / 2];       //  8,192 B
    } ht;
  } sm;
  __shared__ int32_t s_q_lim[kGroupToks];
  __shared__ uint32_t s_count;
  __shared__ int32_t s_same_seq;
  __shared__ int32_t s_seq0;
  __shared__ int32_t s_tile_active_pages;
  // Total static SMEM <= 41.1 KiB <= 48 KiB (2 CTAs/SM on Volta SM70).

  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t q_tok_base = group_idx * kGroupToks;
  const int32_t q_cnt = (q_tok_base + kGroupToks <= num_tokens)
                            ? kGroupToks
                            : (num_tokens - q_tok_base);
  if (q_cnt <= 0) {
    if (tid == 0) {
      group_num_pages[group_idx] = 0;
    }
    return;
  }

  if (tid < 32) {
    int32_t seq = -1;
    int32_t lim = 0;
    if (lane < q_cnt) {
      const int32_t tok = q_tok_base + lane;
      seq = __ldg(token_to_seq + tok);
      if (seq >= 0 && seq < num_seqs) {
        const int32_t slen = __ldg(seq_lens + seq);
        const int32_t qpos = __ldg(query_positions + tok);
        lim = (qpos + 1 < slen) ? (qpos + 1) : slen;
        if (lim < 0) lim = 0;
      }
      s_q_lim[lane] = lim;
    }
    const int32_t seq0 = __shfl_sync(0xFFFFFFFFu, seq, 0);
    const bool ok_same =
        (lane >= q_cnt) || (seq == seq0 && seq >= 0 && seq < num_seqs);
    const int32_t all_same = __all_sync(0xFFFFFFFFu, ok_same) ? 1 : 0;
    int32_t max_lim = lim;
#pragma unroll
    for (int32_t off = 8; off > 0; off >>= 1) {
      max_lim = max(max_lim, __shfl_xor_sync(0xFFFFFFFFu, max_lim, off));
    }
    if (lane == 0) {
      s_count = 0u;
      s_same_seq = all_same;
      s_seq0 = seq0;
      const int32_t pages =
          (max_lim > 0) ? min(max_blocks_per_seq, (max_lim + 15) >> 4) : 0;
      s_tile_active_pages = pages;
    }
  }
  __syncthreads();

  int32_t* const out_phys =
      group_phys + static_cast<int64_t>(group_idx) * max_union_pages;
  int32_t* const out_lp =
      group_lp + static_cast<int64_t>(group_idx) * max_union_pages;
  MaskT* const out_qmask =
      group_qmask + static_cast<int64_t>(group_idx) * max_union_pages;

  const int32_t tile_active_pages = s_tile_active_pages;
  if (tile_active_pages <= 0) {
    if (tid == 0) {
      group_num_pages[group_idx] = 0;
    }
    return;
  }

  const int32_t total_pairs = q_cnt * topk_num_pages;
  const int32_t loop_end = (total_pairs + kThreads - 1) & ~(kThreads - 1);

  if (s_same_seq != 0 && tile_active_pages <= kDirectMaxPages) {
    const int32_t n_words =
        (tile_active_pages + kSlotsPerWord - 1) >> kSlotShift;
    const int32_t n_u4 = (n_words + 3) >> 2;
    uint4* const bs4 = reinterpret_cast<uint4*>(sm.dir.s_bs);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t i = tid; i < n_u4; i += kThreads) {
      bs4[i] = z4;
    }
    __syncthreads();

    const int32_t* const bt_row =
        block_table + static_cast<int64_t>(s_seq0) * max_blocks_per_seq;
    for (int32_t idx = tid; idx < loop_end; idx += kThreads) {
      bool is_new = false;
      int32_t lp = -1;
      if (idx < total_pairs) {
        const int32_t ql = idx / topk_num_pages;
        const int32_t p = idx - ql * topk_num_pages;
        const int32_t tok = q_tok_base + ql;
        lp = __ldg(topk_pages + static_cast<int64_t>(tok) * topk_num_pages + p);
        if (lp >= 0 && lp < tile_active_pages && (lp << 4) < s_q_lim[ql]) {
          if (__ldg(bt_row + lp) >= 0) {
            const uint32_t sh =
                static_cast<uint32_t>((lp & kSlotMask) * kGroupToks);
            const uint32_t prev = atomicOr(
                &sm.dir.s_bs[lp >> kSlotShift],
                (1u << static_cast<uint32_t>(ql)) << sh);
            is_new = (((prev >> sh) & kEntryMask) == 0u);
          }
        }
      }
      const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_new);
      if (ballot != 0u) {
        const int32_t leader = __ffs(ballot) - 1;
        uint32_t base = 0u;
        if (lane == leader) {
          base = atomicAdd(&s_count, static_cast<uint32_t>(__popc(ballot)));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (is_new) {
          const uint32_t dst =
              base + static_cast<uint32_t>(
                         __popc(ballot & ((1u << static_cast<uint32_t>(lane)) -
                                          1u)));
          if (static_cast<int32_t>(dst) < max_union_pages) {
            sm.dir.s_used_lp[dst] = static_cast<uint16_t>(lp);
          }
        }
      }
    }
    __syncthreads();

    const int32_t raw_cnt = static_cast<int32_t>(s_count);
    const int32_t cnt =
        (raw_cnt < max_union_pages) ? raw_cnt : max_union_pages;
    for (int32_t i = tid; i < cnt; i += kThreads) {
      const int32_t lp = static_cast<int32_t>(sm.dir.s_used_lp[i]);
      const uint32_t sh = static_cast<uint32_t>((lp & kSlotMask) * kGroupToks);
      out_lp[i] = lp;
      out_phys[i] = __ldg(bt_row + lp);
      out_qmask[i] =
          static_cast<MaskT>((sm.dir.s_bs[lp >> kSlotShift] >> sh) & kEntryMask);
    }
    if (tid == 0) {
      group_num_pages[group_idx] = cnt;
    }
    return;
  }

  // Fallback path: multi-sequence boundary group or >512K / >256K context.
#pragma unroll 2
  for (int32_t i = tid; i < kQsaPrefillHashCap; i += kThreads) {
    sm.ht.s_keys[i] = kEmptyKey;
  }
#pragma unroll 2
  for (int32_t i = tid; i < kQsaPrefillHashCap / 2; i += kThreads) {
    sm.ht.s_masks[i] = 0u;
  }
  __syncthreads();

  for (int32_t idx = tid; idx < total_pairs; idx += kThreads) {
    const int32_t ql = idx / topk_num_pages;
    const int32_t p = idx - ql * topk_num_pages;
    const int32_t tok = q_tok_base + ql;
    const int32_t seq = __ldg(token_to_seq + tok);
    if (seq < 0 || seq >= num_seqs) {
      continue;
    }
    const int32_t max_valid_pos = s_q_lim[ql];
    if (max_valid_pos <= 0) {
      continue;
    }
    const int32_t logical_page =
        __ldg(topk_pages + static_cast<int64_t>(tok) * topk_num_pages + p);
    if (logical_page < 0 || logical_page >= max_blocks_per_seq ||
        (logical_page << 4) >= max_valid_pos) {
      continue;
    }
    const int32_t phys_block = __ldg(
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq +
        logical_page);
    if (phys_block < 0) {
      continue;
    }

    const unsigned long long key =
        (static_cast<unsigned long long>(static_cast<uint32_t>(phys_block))
         << 32) |
        static_cast<unsigned long long>(static_cast<uint32_t>(logical_page));
    uint32_t slot =
        (static_cast<uint32_t>(phys_block) * 2654435761u ^
         static_cast<uint32_t>(logical_page) * 2246822519u) &
        static_cast<uint32_t>(kQsaPrefillHashMask);
    for (int32_t probe = 0; probe < kQsaPrefillHashCap; ++probe) {
      unsigned long long cur = sm.ht.s_keys[slot];
      if (cur == key) {
        atomicOr(&sm.ht.s_masks[slot >> 1],
                 (1u << static_cast<uint32_t>(ql)) << ((slot & 1u) << 4));
        break;
      }
      if (cur == kEmptyKey) {
        const unsigned long long prev =
            atomicCAS(&sm.ht.s_keys[slot], kEmptyKey, key);
        if (prev == kEmptyKey || prev == key) {
          atomicOr(&sm.ht.s_masks[slot >> 1],
                   (1u << static_cast<uint32_t>(ql)) << ((slot & 1u) << 4));
          break;
        }
      }
      slot = (slot + 1u) & static_cast<uint32_t>(kQsaPrefillHashMask);
    }
  }
  __syncthreads();

  for (int32_t i = tid; i < kQsaPrefillHashCap; i += kThreads) {
    const unsigned long long k = sm.ht.s_keys[i];
    const bool active = (k != kEmptyKey);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, active);
    if (ballot != 0u) {
      const int32_t leader = __ffs(ballot) - 1;
      uint32_t base = 0u;
      if (lane == leader) {
        base = atomicAdd(&s_count, static_cast<uint32_t>(__popc(ballot)));
      }
      base = __shfl_sync(0xFFFFFFFFu, base, leader);
      if (active) {
        const uint32_t dst =
            base + static_cast<uint32_t>(
                       __popc(ballot & ((1u << static_cast<uint32_t>(lane)) -
                                        1u)));
        if (static_cast<int32_t>(dst) < max_union_pages) {
          out_phys[dst] = static_cast<int32_t>(k >> 32);
          out_lp[dst] = static_cast<int32_t>(k & 0xFFFFFFFFULL);
          out_qmask[dst] = static_cast<MaskT>(
              (sm.ht.s_masks[i >> 1] >> ((i & 1) << 4)) & kEntryMask);
        }
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int32_t cnt = static_cast<int32_t>(s_count);
    group_num_pages[group_idx] =
        (cnt < max_union_pages) ? cnt : max_union_pages;
  }
}

// ============================================================================
// Stage 2: 512-Thread Split-D 2x128 BM=64 BN=64 HMMA884 Forward Kernel
//   - kGroupToks == 8:  8 tokens x 8 Q heads = 64 rows (1.0x KV for G=8!)
//   - kGroupToks == 16: 16 tokens x 4 Q heads = 64 rows (for G%4==0, G%8!=0)
//   - Register-pipelined DcpKvPrefillBuf<kCodec> for FP16/INT8/FP8/TQ4_NC
//   - 16-warp parallel softmax + half-tile QK & per-page PV skipping
//   - Coalesced uint4 writeback + optional bit-exact fused sigmoid gate
//   - LOCAL == 0B, STACK == 0B, regs <= 128 on Volta SM70.
// ============================================================================

template <int32_t kGroupToks>
struct __align__(16) SmemQsaUnionBn64D256 {
  using MaskT =
      typename std::conditional<(kGroupToks == 8), uint8_t, uint16_t>::type;
  __half s_q[64][264];          // 33,792 B (16B aligned, 0-conflict LDS.128)
  __half s_kv[64][256];         // 32,768 B (swizzle_c4, 4 pages = 64 KV tokens)
  float s_lo[64][68];           // 17,408 B (16B aligned, Split-D QK exchange)
  __half s_p[64][72];           //  9,216 B (16B aligned, 0-conflict LDS.128)
  int64_t s_slot_head[2][64];   //  1,024 B (double-buffered meta)
  int32_t s_kv_pos[2][64];      //    512 B (logical kv_pos; 0x7fffffff invalid)
  float s_ks[2][64];            //    512 B (per-token k_scale * scale_log2)
  float s_vs[2][64];            //    512 B (per-token v_scale * kVScaleMul)
  int32_t s_q_lim[kGroupToks];  //     32 B or 64 B (per-token causal limit)
  float s_alpha[64];            //    256 B (row-wise online softmax / inv_l)
  MaskT s_blk_msk[2][4];        //      8 B or 16 B (4 pages per BN=64 tile)
  uint8_t s_valid[2][64];       //    128 B
};

static_assert(sizeof(SmemQsaUnionBn64D256<8>) <= 98304u,
              "SmemQsaUnionBn64D256<8> must fit in 96 KiB SM70 SMEM");
static_assert(sizeof(SmemQsaUnionBn64D256<16>) <= 98304u,
              "SmemQsaUnionBn64D256<16> must fit in 96 KiB SM70 SMEM");

__device__ __forceinline__ uint4 qsa_apply_gate_u4_from_half(
    uint4 val, const __half* gate_ptr) {
  if (gate_ptr == nullptr) return val;
  const uint4 gr = __ldg(reinterpret_cast<const uint4*>(gate_ptr));
  auto gate_h2 = [](uint32_t v_bits, uint32_t g_bits) -> uint32_t {
    const half2 vh = *reinterpret_cast<const half2*>(&v_bits);
    const half2 gh = *reinterpret_cast<const half2*>(&g_bits);
    const float o0 = __low2float(vh) / (1.0f + __expf(-__low2float(gh)));
    const float o1 = __high2float(vh) / (1.0f + __expf(-__high2float(gh)));
    const half2 oh = __floats2half2_rn(o0, o1);
    return *reinterpret_cast<const uint32_t*>(&oh);
  };
  return make_uint4(gate_h2(val.x, gr.x), gate_h2(val.y, gr.y),
                    gate_h2(val.z, gr.z), gate_h2(val.w, gr.w));
}

template <OnecatKvCodec kCodec, int32_t kGroupToks>
__global__ __launch_bounds__(512, 1) void qsa_sparse_page16_union_bn64_d256_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const __half* __restrict__ q_gate,
    __half* __restrict__ output, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ group_phys,
    const int32_t* __restrict__ group_lp,
    const typename std::conditional<(kGroupToks == 8), uint8_t, uint16_t>::type*
        __restrict__ group_qmask,
    const int32_t* __restrict__ group_num_pages, int32_t num_seqs,
    int32_t num_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t max_union_pages, float scale_log2) {
  using MaskT =
      typename std::conditional<(kGroupToks == 8), uint8_t, uint16_t>::type;
  constexpr int32_t kThreads = 512;
  constexpr int32_t kBN = 64;
  constexpr int32_t kHeadsPerCta = 64 / kGroupToks;  // 8 (G=8) or 4 (G=4)
  constexpr int32_t kHeadShift = (kGroupToks == 8) ? 3 : 2;
  constexpr int32_t kHeadMask = kHeadsPerCta - 1;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<SmemQsaUnionBn64D256<kGroupToks>*>(smem_raw);

  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t group_linear = static_cast<int32_t>(blockIdx.y);
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> kHeadShift;
  const int32_t kv_h = group_linear / groups_per_kv;
  const int32_t sub_group = group_linear - kv_h * groups_per_kv;
  const int32_t q_head_base = kv_h * gqa_ratio + sub_group * kHeadsPerCta;
  const int32_t q_tok_base = group_idx * kGroupToks;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_half = wid >> 3;  // 0 or 1
  const int32_t q_w = wid & 7;      // 0..7

  // Stage per-token causal token limits into SMEM.
  if (tid < kGroupToks) {
    const int32_t tok = q_tok_base + tid;
    int32_t lim = 0;
    if (tok < num_tokens) {
      const int32_t seq = __ldg(token_to_seq + tok);
      const int32_t slen =
          (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
      const int32_t qpos = __ldg(query_positions + tok);
      lim = (qpos + 1 < slen) ? (qpos + 1) : slen;
      if (lim < 0) lim = 0;
    }
    sm.s_q_lim[tid] = lim;
  }

  // Coalesced load of Q[64][256] (2048 uint4s / 512 threads = 4 uint4s/thread).
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t vid = tid + i * kThreads;
    const int32_t qr = vid >> 5;
    const int32_t dc8 = (vid & 31) << 3;
    const int32_t q_loc = qr >> kHeadShift;
    const int32_t h_loc = qr & kHeadMask;
    const int32_t tok = q_tok_base + q_loc;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (tok < num_tokens) {
      const int64_t q_off =
          (static_cast<int64_t>(tok) * num_q_heads + (q_head_base + h_loc)) *
              256 +
          dc8;
      qv = __ldg(reinterpret_cast<const uint4*>(q + q_off));
    }
    *reinterpret_cast<uint4*>(&sm.s_q[qr][dc8]) = qv;
  }

  const int32_t num_pages = __ldg(group_num_pages + group_idx);
  const int32_t* const g_phys_row =
      group_phys + static_cast<int64_t>(group_idx) * max_union_pages;
  const int32_t* const g_lp_row =
      group_lp + static_cast<int64_t>(group_idx) * max_union_pages;
  const MaskT* const g_qmask_row =
      group_qmask + static_cast<int64_t>(group_idx) * max_union_pages;

  __syncthreads();  // sm.s_q_lim[0..kGroupToks-1] visible to resolve_u4_meta.

  // Resolve 4 pages (64 KV tokens) of metadata in 2 warps (tid < 64) with
  // exact 16-lane warp-shuffle max_lim so uninitialized tail KV slots are
  // never loaded (s_valid == 0).
  auto resolve_u4_meta = [&](int32_t page_base, int32_t slot) {
    if (tid < kBN) {
      const int32_t bi = tid >> 4;    // 0..3
      const int32_t boff = tid & 15;  // 0..15
      const int32_t pi = page_base + bi;
      uint8_t valid = 0u;
      int32_t kv_pos = 0x7fffffff;
      int64_t sh = 0;
      float ks = scale_log2;
      float vs = 1.0f;
      MaskT msk = static_cast<MaskT>(0u);
      int32_t pb = -1;
      int32_t lp = 0;
      if (pi < num_pages) {
        msk = __ldg(g_qmask_row + pi);
        if (msk != 0u) {
          pb = __ldg(g_phys_row + pi);
          lp = __ldg(g_lp_row + pi);
        }
      }
      int32_t page_lim =
          (boff < kGroupToks &&
           ((static_cast<uint32_t>(msk) >> boff) & 1u) != 0u)
              ? sm.s_q_lim[boff]
              : 0;
#pragma unroll
      for (int32_t off = 8; off > 0; off >>= 1) {
        page_lim = max(page_lim, __shfl_xor_sync(0xFFFFFFFFu, page_lim, off));
      }
      if (pb >= 0 && msk != 0u) {
        const int32_t kp = (lp << 4) + boff;
        if (kp < page_lim) {
          valid = 1u;
          kv_pos = kp;
          sh = (static_cast<int64_t>(pb) * 16 + boff) * num_kv_heads + kv_h;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(k_scales + sh) * scale_log2;
            vs = __ldg(v_scales + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(k_scales + sh) * (256.0f * scale_log2);
            vs = __ldg(v_scales + sh) * 256.0f;
          } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
            ks = __ldg(k_scales + sh) * scale_log2;
            vs = __ldg(v_scales + sh);
          }
        }
      }
      sm.s_valid[slot][tid] = valid;
      sm.s_kv_pos[slot][tid] = kv_pos;
      sm.s_slot_head[slot][tid] = sh;
      sm.s_ks[slot][tid] = ks;
      sm.s_vs[slot][tid] = vs;
      if (boff == 0) sm.s_blk_msk[slot][bi] = msk;
    }
  };

  if (num_pages > 0) {
    resolve_u4_meta(0, 0);
  }
  __syncthreads();

  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row_smem = q_w * 8 + in_quad;
  const int32_t k_row0 = quad * 8 + in_quad;
  const int32_t k_row1 = 32 + k_row0;
  const int32_t r_e = q_w * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t r_my = (d_half == 0) ? r_e : r_o;
  const int32_t c0 = quad * 8 + (lane & 2);
  const int32_t c_hi = c0 + 32;
  const int32_t p_lo = c0 >> 4;
  const int32_t p_hi = p_lo + 2;
  const int32_t v_k_sub = lane & 3;
  const int32_t d_c4_base = d_half << 5;
  const int32_t pv_base_c4 = d_c4_base + quad * 2 + ((lane & 16) >> 4);
  const int32_t km0 = swizzle_c4(k_row0, 0);
  const int32_t km1 = swizzle_c4(k_row1, 0);
  const int32_t my_tok_loc = r_my >> kHeadShift;
  const int32_t my_q_hi = sm.s_q_lim[my_tok_loc];
  const MaskT my_tok_bit = static_cast<MaskT>(1u << my_tok_loc);
  const uint32_t w_tok_mask =
      (kGroupToks == 8) ? (1u << static_cast<uint32_t>(q_w))
                        : (3u << static_cast<uint32_t>(q_w * 2));

  const __half* const q_ptr = &sm.s_q[q_row_smem][d_half << 7];
  const __half* const k0_ptr = &sm.s_kv[k_row0][0];
  const __half* const k1_ptr = &sm.s_kv[k_row1][0];
  const __half* const p_row = &sm.s_p[q_row_smem][0];

  FlashOAccum<128> o_acc;
  o_acc.zero();
  float m_my = -FLT_MAX;
  float l_my = 0.0f;

  DcpKvPrefillBuf<kCodec> kv_buf;
  if (num_pages > 0) {
    kv_buf.load(k_cache, sm.s_slot_head[0], sm.s_valid[0], wid, lane);
    kv_buf.store_swizzled(&sm.s_kv[0][0], wid, lane);
    __syncthreads();

    int32_t cur_slot = 0;
    for (int32_t page_base = 0; page_base < num_pages; page_base += 4) {
      const int32_t next_slot = cur_slot ^ 1;
      const int32_t next_pb = page_base + 4;

      // Stage 1: Prefetch V[64][256] overlapped with Split-D QK^T HMMA884.
      kv_buf.load(v_cache, sm.s_slot_head[cur_slot], sm.s_valid[cur_slot], wid,
                  lane);

      const uint32_t p_vis_bits =
          (((static_cast<uint32_t>(sm.s_blk_msk[cur_slot][0]) & w_tok_mask) !=
            0u)
               ? 1u
               : 0u) |
          (((static_cast<uint32_t>(sm.s_blk_msk[cur_slot][1]) & w_tok_mask) !=
            0u)
               ? 2u
               : 0u) |
          (((static_cast<uint32_t>(sm.s_blk_msk[cur_slot][2]) & w_tok_mask) !=
            0u)
               ? 4u
               : 0u) |
          (((static_cast<uint32_t>(sm.s_blk_msk[cur_slot][3]) & w_tok_mask) !=
            0u)
               ? 8u
               : 0u);
      const bool do_lo = (p_vis_bits & 3u) != 0u;
      const bool do_hi = (p_vis_bits & 12u) != 0u;

      float a0 = 0.0f, a1 = 0.0f, a4 = 0.0f, a5 = 0.0f;
      float b0 = 0.0f, b1 = 0.0f, b4 = 0.0f, b5 = 0.0f;
      if (do_lo || do_hi) {
        MmaTile8x32 s_lo;
        MmaTile8x32 s_hi;
        s_lo.zero();
        s_hi.zero();
        if (do_lo && do_hi) {
#pragma unroll 1
          for (int32_t k_u4 = 0; k_u4 < 16; ++k_u4) {
            const uint4 qa =
                *reinterpret_cast<const uint4*>(q_ptr + (k_u4 << 3));
            const int32_t dc4_0 = d_c4_base + (k_u4 << 1);
            const uint2 kb0_a =
                *reinterpret_cast<const uint2*>(k0_ptr + ((dc4_0 ^ km0) << 2));
            const uint2 kb1_a =
                *reinterpret_cast<const uint2*>(k1_ptr + ((dc4_0 ^ km1) << 2));
            s_lo.mma_rc(qa.x, qa.y, kb0_a.x, kb0_a.y);
            s_hi.mma_rc(qa.x, qa.y, kb1_a.x, kb1_a.y);

            const int32_t dc4_1 = dc4_0 + 1;
            const uint2 kb0_b =
                *reinterpret_cast<const uint2*>(k0_ptr + ((dc4_1 ^ km0) << 2));
            const uint2 kb1_b =
                *reinterpret_cast<const uint2*>(k1_ptr + ((dc4_1 ^ km1) << 2));
            s_lo.mma_rc(qa.z, qa.w, kb0_b.x, kb0_b.y);
            s_hi.mma_rc(qa.z, qa.w, kb1_b.x, kb1_b.y);
          }
          if (d_half == 0) {
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c0 + 0]) =
                make_float2(s_lo.v2, s_lo.v3);
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c0 + 4]) =
                make_float2(s_lo.v6, s_lo.v7);
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c_hi + 0]) =
                make_float2(s_hi.v2, s_hi.v3);
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c_hi + 4]) =
                make_float2(s_hi.v6, s_hi.v7);
            a0 = s_lo.v0;
            a1 = s_lo.v1;
            a4 = s_lo.v4;
            a5 = s_lo.v5;
            b0 = s_hi.v0;
            b1 = s_hi.v1;
            b4 = s_hi.v4;
            b5 = s_hi.v5;
          } else {
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c0 + 0]) =
                make_float2(s_lo.v0, s_lo.v1);
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c0 + 4]) =
                make_float2(s_lo.v4, s_lo.v5);
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c_hi + 0]) =
                make_float2(s_hi.v0, s_hi.v1);
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c_hi + 4]) =
                make_float2(s_hi.v4, s_hi.v5);
            a0 = s_lo.v2;
            a1 = s_lo.v3;
            a4 = s_lo.v6;
            a5 = s_lo.v7;
            b0 = s_hi.v2;
            b1 = s_hi.v3;
            b4 = s_hi.v6;
            b5 = s_hi.v7;
          }
        } else {
          const __half* const k_one = do_lo ? k0_ptr : k1_ptr;
          const int32_t km_one = do_lo ? km0 : km1;
#pragma unroll 1
          for (int32_t k_u4 = 0; k_u4 < 16; ++k_u4) {
            const uint4 qa =
                *reinterpret_cast<const uint4*>(q_ptr + (k_u4 << 3));
            const int32_t dc4_0 = d_c4_base + (k_u4 << 1);
            const uint2 kb_a = *reinterpret_cast<const uint2*>(
                k_one + ((dc4_0 ^ km_one) << 2));
            const uint2 kb_b = *reinterpret_cast<const uint2*>(
                k_one + (((dc4_0 + 1) ^ km_one) << 2));
            s_lo.mma_rc(qa.x, qa.y, kb_a.x, kb_a.y);
            s_hi.mma_rc(qa.z, qa.w, kb_b.x, kb_b.y);
          }
          s_lo.v0 += s_hi.v0;
          s_lo.v1 += s_hi.v1;
          s_lo.v2 += s_hi.v2;
          s_lo.v3 += s_hi.v3;
          s_lo.v4 += s_hi.v4;
          s_lo.v5 += s_hi.v5;
          s_lo.v6 += s_hi.v6;
          s_lo.v7 += s_hi.v7;
          const int32_t c_dst = do_lo ? c0 : c_hi;
          if (d_half == 0) {
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c_dst + 0]) =
                make_float2(s_lo.v2, s_lo.v3);
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c_dst + 4]) =
                make_float2(s_lo.v6, s_lo.v7);
            if (do_lo) {
              a0 = s_lo.v0;
              a1 = s_lo.v1;
              a4 = s_lo.v4;
              a5 = s_lo.v5;
            } else {
              b0 = s_lo.v0;
              b1 = s_lo.v1;
              b4 = s_lo.v4;
              b5 = s_lo.v5;
            }
          } else {
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c_dst + 0]) =
                make_float2(s_lo.v0, s_lo.v1);
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c_dst + 4]) =
                make_float2(s_lo.v4, s_lo.v5);
            if (do_lo) {
              a0 = s_lo.v2;
              a1 = s_lo.v3;
              a4 = s_lo.v6;
              a5 = s_lo.v7;
            } else {
              b0 = s_lo.v2;
              b1 = s_lo.v3;
              b4 = s_lo.v6;
              b5 = s_lo.v7;
            }
          }
        }
      }

      if (next_pb < num_pages) {
        resolve_u4_meta(next_pb, next_slot);
      }
      __syncthreads();  // Barrier #1: K_cur dead, sm.s_lo & meta[next] ready.

      // Stage 2: Commit V[64][256] into SMEM + 16-warp parallel online softmax.
      kv_buf.store_swizzled(&sm.s_kv[0][0], wid, lane);

      float alpha_my = 1.0f;
      if (do_lo || do_hi) {
        if (do_lo) {
          const float2 p01 =
              *reinterpret_cast<const float2*>(&sm.s_lo[r_my][c0 + 0]);
          const float2 p45 =
              *reinterpret_cast<const float2*>(&sm.s_lo[r_my][c0 + 4]);
          a0 += p01.x;
          a1 += p01.y;
          a4 += p45.x;
          a5 += p45.y;
        }
        if (do_hi) {
          const float2 q01 =
              *reinterpret_cast<const float2*>(&sm.s_lo[r_my][c_hi + 0]);
          const float2 q45 =
              *reinterpret_cast<const float2*>(&sm.s_lo[r_my][c_hi + 4]);
          b0 += q01.x;
          b1 += q01.y;
          b4 += q45.x;
          b5 += q45.y;
        }

        const int32_t* const cur_pos = sm.s_kv_pos[cur_slot];
        const float* const cur_ks = sm.s_ks[cur_slot];
        const bool vis_lo =
            do_lo && ((sm.s_blk_msk[cur_slot][p_lo] & my_tok_bit) != 0u);
        const bool vis_hi =
            do_hi && ((sm.s_blk_msk[cur_slot][p_hi] & my_tok_bit) != 0u);
        const bool ok0 = vis_lo && (cur_pos[c0 + 0] < my_q_hi);
        const bool ok1 = vis_lo && (cur_pos[c0 + 1] < my_q_hi);
        const bool ok4 = vis_lo && (cur_pos[c0 + 4] < my_q_hi);
        const bool ok5 = vis_lo && (cur_pos[c0 + 5] < my_q_hi);
        const bool ok32 = vis_hi && (cur_pos[c_hi + 0] < my_q_hi);
        const bool ok33 = vis_hi && (cur_pos[c_hi + 1] < my_q_hi);
        const bool ok36 = vis_hi && (cur_pos[c_hi + 4] < my_q_hi);
        const bool ok37 = vis_hi && (cur_pos[c_hi + 5] < my_q_hi);

        auto sc_col = [&](float v, int32_t c, bool ok) -> float {
          if (!ok) return -FLT_MAX;
          return v * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : cur_ks[c]);
        };
        const float s0 = sc_col(a0, c0 + 0, ok0);
        const float s1 = sc_col(a1, c0 + 1, ok1);
        const float s4 = sc_col(a4, c0 + 4, ok4);
        const float s5 = sc_col(a5, c0 + 5, ok5);
        const float s32 = sc_col(b0, c_hi + 0, ok32);
        const float s33 = sc_col(b1, c_hi + 1, ok33);
        const float s36 = sc_col(b4, c_hi + 4, ok36);
        const float s37 = sc_col(b5, c_hi + 5, ok37);

        const float tile_max = row_reduce_max_8(
            fmaxf(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)),
                  fmaxf(fmaxf(s32, s33), fmaxf(s36, s37))));
        const bool has = (tile_max > -1e30f);
        const float m_new = has ? fmaxf(m_my, tile_max) : m_my;
        alpha_my =
            has ? ((l_my > 0.0f)
                       ? ((m_new > m_my) ? fast_exp2(m_my - m_new) : 1.0f)
                       : 0.0f)
                : 1.0f;

        const float p0 = (has && ok0) ? fast_exp2(s0 - m_new) : 0.0f;
        const float p1 = (has && ok1) ? fast_exp2(s1 - m_new) : 0.0f;
        const float p4 = (has && ok4) ? fast_exp2(s4 - m_new) : 0.0f;
        const float p5 = (has && ok5) ? fast_exp2(s5 - m_new) : 0.0f;
        const float p32 = (has && ok32) ? fast_exp2(s32 - m_new) : 0.0f;
        const float p33 = (has && ok33) ? fast_exp2(s33 - m_new) : 0.0f;
        const float p36 = (has && ok36) ? fast_exp2(s36 - m_new) : 0.0f;
        const float p37 = (has && ok37) ? fast_exp2(s37 - m_new) : 0.0f;
        const float tile_l = row_reduce_sum_8(((p0 + p1) + (p4 + p5)) +
                                              ((p32 + p33) + (p36 + p37)));
        if (has) {
          l_my = fmaf(l_my, alpha_my, tile_l);
          m_my = m_new;
        }

        auto store_p2 = [&](int32_t col, float pa, float pb, bool oka,
                            bool okb) {
          if constexpr (kCodec == ONECAT_KV_FP16) {
            (void)oka;
            (void)okb;
            *reinterpret_cast<half2*>(&sm.s_p[r_my][col]) =
                __floats2half2_rn(pa, pb);
          } else {
            const float* const cur_vs = sm.s_vs[cur_slot];
            *reinterpret_cast<half2*>(&sm.s_p[r_my][col]) = __floats2half2_rn(
                (has && oka) ? (pa * cur_vs[col + 0]) : 0.0f,
                (has && okb) ? (pb * cur_vs[col + 1]) : 0.0f);
          }
        };
        if (do_lo) {
          store_p2(c0 + 0, p0, p1, ok0, ok1);
          store_p2(c0 + 4, p4, p5, ok4, ok5);
        }
        if (do_hi) {
          store_p2(c_hi + 0, p32, p33, ok32, ok33);
          store_p2(c_hi + 4, p36, p37, ok36, ok37);
        }
      }
      if ((lane & 14) == 0) {
        sm.s_alpha[r_my] = alpha_my;
      }
      __syncthreads();  // Barrier #2: V_cur, sm.s_p, sm.s_alpha ready.

      // Stage 3: Prefetch NEXT K[64][256] overlapped with Split-D PV HMMA884.
      if (next_pb < num_pages) {
        kv_buf.load(k_cache, sm.s_slot_head[next_slot], sm.s_valid[next_slot],
                    wid, lane);
      }

      if (p_vis_bits != 0u) {
        const float alpha_e = (d_half == 0) ? alpha_my : sm.s_alpha[r_e];
        const float alpha_o = (d_half == 1) ? alpha_my : sm.s_alpha[r_o];
        if (alpha_e != 1.0f || alpha_o != 1.0f) {
          o_acc.scale_rows(alpha_e, alpha_o);
        }

        auto pv_substep = [&](int32_t v_row, uint32_t pa0, uint32_t pa1) {
          const __half* const v_ptr = &sm.s_kv[v_row][0];
          const int32_t vm = swizzle_c4(v_row, 0);
          const uint2 vb0 = *reinterpret_cast<const uint2*>(
              v_ptr + (((0 + pv_base_c4) ^ vm) << 2));
          const uint2 vb1 = *reinterpret_cast<const uint2*>(
              v_ptr + (((8 + pv_base_c4) ^ vm) << 2));
          const uint2 vb2 = *reinterpret_cast<const uint2*>(
              v_ptr + (((16 + pv_base_c4) ^ vm) << 2));
          const uint2 vb3 = *reinterpret_cast<const uint2*>(
              v_ptr + (((24 + pv_base_c4) ^ vm) << 2));
          o_acc.t0.mma_rr(pa0, pa1, vb0.x, vb0.y);
          o_acc.t1.mma_rr(pa0, pa1, vb1.x, vb1.y);
          o_acc.t2.mma_rr(pa0, pa1, vb2.x, vb2.y);
          o_acc.t3.mma_rr(pa0, pa1, vb3.x, vb3.y);
        };
        if (p_vis_bits == 15u) {
#pragma unroll 1
          for (int32_t kt = 0; kt < kBN; kt += 8) {
            const uint4 pa = *reinterpret_cast<const uint4*>(p_row + kt);
            pv_substep(kt + v_k_sub, pa.x, pa.y);
            pv_substep(kt + 4 + v_k_sub, pa.z, pa.w);
          }
        } else {
#pragma unroll 1
          for (int32_t bi = 0; bi < 4; ++bi) {
            if ((p_vis_bits & (1u << bi)) == 0u) continue;
            const int32_t kt0 = bi << 4;
            const uint4 pa0 = *reinterpret_cast<const uint4*>(p_row + kt0);
            pv_substep(kt0 + v_k_sub, pa0.x, pa0.y);
            pv_substep(kt0 + 4 + v_k_sub, pa0.z, pa0.w);
            const uint4 pa1 = *reinterpret_cast<const uint4*>(p_row + kt0 + 8);
            pv_substep(kt0 + 8 + v_k_sub, pa1.x, pa1.y);
            pv_substep(kt0 + 12 + v_k_sub, pa1.z, pa1.w);
          }
        }
      }

      cur_slot = next_slot;
      if (next_pb < num_pages) {
        __syncthreads();  // Barrier #3: V_cur dead.
        kv_buf.store_swizzled(&sm.s_kv[0][0], wid, lane);
        __syncthreads();  // Barrier #4: K_next ready.
      }
    }
  }

  // Coalesced FP16 + optional fused sigmoid gate epilogue (reusing sm.s_q).
  constexpr float kVDiv =
      (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
  if ((lane & 14) == 0) {
    sm.s_alpha[r_my] = (l_my > 0.0f) ? (1.0f / (l_my * kVDiv)) : 0.0f;
  }
  __syncthreads();

  const float inv_l_e = sm.s_alpha[r_e];
  const float inv_l_o = sm.s_alpha[r_o];
  const int32_t d_col_base = (d_half << 7) + c0;
  o_acc.t0.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 0,
                           inv_l_e, inv_l_o);
  o_acc.t1.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 32,
                           inv_l_e, inv_l_o);
  o_acc.t2.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 64,
                           inv_l_e, inv_l_o);
  o_acc.t3.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 96,
                           inv_l_e, inv_l_o);
  __syncthreads();

#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const int32_t r = wid + (k << 4);
    const int32_t q_loc = r >> kHeadShift;
    const int32_t h_loc = r & kHeadMask;
    const int32_t out_tok = q_tok_base + q_loc;
    if (out_tok < num_tokens) {
      const int32_t c8 = lane << 3;
      const uint4 val = *reinterpret_cast<const uint4*>(&sm.s_q[r][c8]);
      const int64_t out_off =
          (static_cast<int64_t>(out_tok) * num_q_heads +
           (q_head_base + h_loc)) *
              256 +
          c8;
      const __half* const g_ptr =
          (q_gate != nullptr) ? (q_gate + out_off) : nullptr;
      *reinterpret_cast<uint4*>(output + out_off) =
          qsa_apply_gate_u4_from_half(val, g_ptr);
    }
  }
}

template <OnecatKvCodec kCodec, int32_t kGroupToks>
OnecatStatus launch_qsa_prefill_union_typed(
    const OnecatQsaSparseAttnDesc* d, const __half* q_gate,
    cudaStream_t stream) {
  using MaskT =
      typename std::conditional<(kGroupToks == 8), uint8_t, uint16_t>::type;
  constexpr int32_t kHeadShift = (kGroupToks == 8) ? 3 : 2;
  const int32_t gqa_ratio = d->num_q_heads / d->num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> kHeadShift;
  const int32_t num_groups =
      (d->num_tokens + kGroupToks - 1) / kGroupToks;
  int32_t max_union_pages = kGroupToks * d->topk_num_pages;
  if (max_union_pages > kQsaPrefillHashCap) {
    max_union_pages = kQsaPrefillHashCap;
  }

  const size_t phys_bytes =
      ((static_cast<size_t>(num_groups) * max_union_pages * sizeof(int32_t) +
        255u) &
       ~size_t(255));
  const size_t lp_bytes = phys_bytes;
  const size_t mask_bytes =
      ((static_cast<size_t>(num_groups) * max_union_pages * sizeof(MaskT) +
        255u) &
       ~size_t(255));
  const size_t cnt_bytes =
      ((static_cast<size_t>(num_groups) * sizeof(int32_t) + 255u) &
       ~size_t(255));
  const size_t need_bytes = phys_bytes + lp_bytes + mask_bytes + cnt_bytes;
  if (d->workspace == nullptr || d->workspace_bytes < need_bytes) {
    onecat::detail::set_last_error(
        "qsa_sparse_prefill_union_d256: workspace too small");
    return ONECAT_ERR_INVALID_ARG;
  }

  auto* const base = static_cast<uint8_t*>(d->workspace);
  int32_t* const group_phys = reinterpret_cast<int32_t*>(base);
  int32_t* const group_lp = reinterpret_cast<int32_t*>(base + phys_bytes);
  MaskT* const group_qmask =
      reinterpret_cast<MaskT*>(base + phys_bytes + lp_bytes);
  int32_t* const group_num_pages =
      reinterpret_cast<int32_t*>(base + phys_bytes + lp_bytes + mask_bytes);

  qsa_sparse_page16_union_plan_kernel<kGroupToks>
      <<<static_cast<unsigned int>(num_groups), 512, 0, stream>>>(
          d->block_table, d->topk_pages, d->token_to_seq, d->seq_lens,
          d->query_positions, group_phys, group_lp, group_qmask,
          group_num_pages, d->num_seqs, d->num_tokens, d->topk_num_pages,
          d->max_blocks_per_seq, max_union_pages);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "qsa_sparse_prefill_union(plan)");
  if (st != ONECAT_OK) {
    return st;
  }

  static std::atomic<uint32_t> s_attr_mask{0u};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 32) {
    const uint32_t bit = 1u << static_cast<unsigned int>(dev);
    if ((s_attr_mask.load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(
          qsa_sparse_page16_union_bn64_d256_kernel<kCodec, kGroupToks>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SmemQsaUnionBn64D256<kGroupToks>)));
      cudaFuncSetAttribute(
          qsa_sparse_page16_union_bn64_d256_kernel<kCodec, kGroupToks>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_attr_mask.fetch_or(bit, std::memory_order_release);
    }
  }

  const dim3 fwd_grid(static_cast<unsigned int>(num_groups),
                      static_cast<unsigned int>(d->num_kv_heads * groups_per_kv),
                      1u);
  const float scale_log2 = d->softmax_scale * kDcpLog2E;
  qsa_sparse_page16_union_bn64_d256_kernel<kCodec, kGroupToks>
      <<<fwd_grid, 512, sizeof(SmemQsaUnionBn64D256<kGroupToks>), stream>>>(
          static_cast<const __half*>(d->q), d->k_cache, d->v_cache,
          static_cast<const float*>(d->k_scales),
          static_cast<const float*>(d->v_scales), q_gate,
          static_cast<__half*>(d->output), d->token_to_seq, d->seq_lens,
          d->query_positions, group_phys, group_lp, group_qmask,
          group_num_pages, d->num_seqs, d->num_tokens, d->num_q_heads,
          d->num_kv_heads, max_union_pages, scale_log2);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "qsa_sparse_prefill_union(fwd_bn64)");
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_qsa_prefill_union_codec(const OnecatQsaSparseAttnDesc* d,
                                            const __half* q_gate,
                                            cudaStream_t stream) {
  const int32_t gqa_ratio = d->num_q_heads / d->num_kv_heads;
  if ((gqa_ratio & 7) == 0) {
    return launch_qsa_prefill_union_typed<kCodec, 8>(d, q_gate, stream);
  }
  return launch_qsa_prefill_union_typed<kCodec, 16>(d, q_gate, stream);
}

}  // namespace

namespace onecat::qsa_detail {

size_t qsa_sparse_prefill_union_workspace_bytes(int32_t num_tokens,
                                                int32_t gqa_ratio,
                                                int32_t topk_num_pages) {
  if (num_tokens <= 0 || gqa_ratio <= 0 || topk_num_pages <= 0) {
    return 0;
  }
  const bool use_g8 = ((gqa_ratio & 7) == 0);
  const int32_t group_toks = use_g8 ? 8 : 16;
  const size_t mask_elem_bytes = use_g8 ? sizeof(uint8_t) : sizeof(uint16_t);
  const int32_t num_groups = (num_tokens + group_toks - 1) / group_toks;
  int32_t max_u = group_toks * topk_num_pages;
  if (max_u > kQsaPrefillHashCap) {
    max_u = kQsaPrefillHashCap;
  }
  const size_t phys_bytes =
      ((static_cast<size_t>(num_groups) * max_u * sizeof(int32_t) + 255u) &
       ~size_t(255));
  const size_t mask_bytes =
      ((static_cast<size_t>(num_groups) * max_u * mask_elem_bytes + 255u) &
       ~size_t(255));
  const size_t cnt_bytes =
      ((static_cast<size_t>(num_groups) * sizeof(int32_t) + 255u) &
       ~size_t(255));
  return phys_bytes * 2u + mask_bytes + cnt_bytes;
}

OnecatStatus launch_qsa_sparse_prefill_union_d256(
    const OnecatQsaSparseAttnDesc* d, const __half* q_gate,
    cudaStream_t stream) {
  switch (d->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_qsa_prefill_union_codec<ONECAT_KV_FP16>(d, q_gate, stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_qsa_prefill_union_codec<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          d, q_gate, stream);
    case ONECAT_KV_FP8_E4M3:
      return launch_qsa_prefill_union_codec<ONECAT_KV_FP8_E4M3>(d, q_gate,
                                                                stream);
    case ONECAT_KV_TQ4_NC:
      return launch_qsa_prefill_union_codec<ONECAT_KV_TQ4_NC>(d, q_gate,
                                                              stream);
    default:
      onecat::detail::set_last_error(
          "qsa_sparse_prefill_union_d256: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::qsa_detail

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_qsa_sparse_prefill_union_d256(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  const bool codec_ok =
      (desc->kv_codec == ONECAT_KV_FP16 ||
       desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
       desc->kv_codec == ONECAT_KV_FP8_E4M3 ||
       desc->kv_codec == ONECAT_KV_TQ4_NC);
  if (!codec_ok || desc->head_dim != 256 || desc->block_size != 16 ||
      desc->num_kv_heads <= 0 ||
      (desc->num_q_heads % (desc->num_kv_heads * 4)) != 0 ||
      desc->topk_num_pages <= 0) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256: unsupported config");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int32_t max_topk = ((gqa_ratio & 7) == 0) ? 256 : 192;
  if (desc->topk_num_pages > max_topk) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256: topk_num_pages exceeds cap");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->q == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->block_table == nullptr ||
      desc->topk_pages == nullptr || desc->token_to_seq == nullptr ||
      desc->seq_lens == nullptr || desc->query_positions == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->kv_codec != ONECAT_KV_FP16 &&
      (desc->k_scales == nullptr || desc->v_scales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256: quantized KV requires "
        "k_scales/v_scales");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_qsa_sparse_prefill_union_d256");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  return onecat::qsa_detail::launch_qsa_sparse_prefill_union_d256(
      desc, static_cast<const __half*>(q_gate), cu_stream);
}

OnecatStatus onecat_qsa_sparse_prefill_union_d256_fp16(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->kv_codec != ONECAT_KV_FP16) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256_fp16: requires ONECAT_KV_FP16");
    return ONECAT_ERR_UNSUPPORTED;
  }
  return onecat_qsa_sparse_prefill_union_d256(sess, desc, q_gate, stream);
}

}  // extern "C"
