#include <cfloat>
#include <cmath>
#include <cstdint>

#include "common.cuh"
#include "sample-top-kp.cuh"

static __device__ __forceinline__ float block_reduce_sum_256(float val, float * s_warp) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset, WARP_SIZE);
    }
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        s_warp[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        val = (lane < 256 / WARP_SIZE) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, offset, WARP_SIZE);
        }
        if (lane == 0) {
            s_warp[0] = val;
        }
    }
    __syncthreads();
    return s_warp[0];
}

static __device__ __forceinline__ float block_reduce_max_256(float val, float * s_warp) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset, WARP_SIZE));
    }
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        s_warp[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        val = (lane < 256 / WARP_SIZE) ? s_warp[lane] : -INFINITY;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset, WARP_SIZE));
        }
        if (lane == 0) {
            s_warp[0] = val;
        }
    }
    __syncthreads();
    return s_warp[0];
}

static __device__ __forceinline__ int block_reduce_sum_int_256(int val, int32_t * s_warp_i) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset, WARP_SIZE);
    }
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        s_warp_i[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        val = (lane < 256 / WARP_SIZE) ? s_warp_i[lane] : 0;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, offset, WARP_SIZE);
        }
        if (lane == 0) {
            s_warp_i[0] = val;
        }
    }
    __syncthreads();
    return s_warp_i[0];
}

// Fast bitonic sort on P_sort <= 256 pairs in shared memory (descending by val, tie-break smaller idx).
static __device__ __forceinline__ void bitonic_sort_desc_small(float * s_val, uint16_t * s_idx, int P_sort, int tid) {
    const int half_P = P_sort >> 1;
    for (int k = 2; k <= P_sort; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            if (tid < half_P) {
                const int      i          = ((tid & ~mask) << 1) | (tid & mask);
                const int      ixj        = i | j;
                const bool     descending = ((i & k) == 0);
                const float    va         = s_val[i];
                const float    vb         = s_val[ixj];
                const uint16_t ia         = s_idx[i];
                const uint16_t ib         = s_idx[ixj];
                const bool     a_before   = (va > vb) || (va == vb && ia < ib);
                if (descending != a_before) {
                    s_val[i]   = vb;
                    s_val[ixj] = va;
                    s_idx[i]   = ib;
                    s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

// Fast bitonic sort on P_sort <= 256 pairs ascending by idx (for exact vocab-ID CDF scan).
static __device__ __forceinline__ void bitonic_sort_idx_asc_small(float * s_prob, uint16_t * s_idx, int P_sort, int tid) {
    const int half_P = P_sort >> 1;
    for (int k = 2; k <= P_sort; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            if (tid < half_P) {
                const int      i         = ((tid & ~mask) << 1) | (tid & mask);
                const int      ixj       = i | j;
                const bool     ascending = ((i & k) == 0);
                const uint16_t ia        = s_idx[i];
                const uint16_t ib        = s_idx[ixj];
                const bool     a_before  = (ia < ib);
                if (ascending != a_before) {
                    const float pa = s_prob[i];
                    const float pb = s_prob[ixj];
                    s_prob[i]      = pb;
                    s_prob[ixj]    = pa;
                    s_idx[i]       = ib;
                    s_idx[ixj]     = ia;
                }
            }
            __syncthreads();
        }
    }
}

template <int P>
static __global__ void sample_top_kp_f32_kernel(const float * __restrict__ logits,
                                                const float * __restrict__ u_arr,
                                                const float * __restrict__ params_arr,
                                                int32_t * __restrict__ dst,
                                                const int V) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float * row_logits  = logits + (int64_t) row * V;
    const float   temperature = params_arr[row * 3 + 0];
    const int     top_k       = (int) params_arr[row * 3 + 1];
    const float   top_p       = params_arr[row * 3 + 2];
    const float   u           = u_arr[row];

    __shared__ float    s_val[P];
    __shared__ uint16_t s_idx[P];
    __shared__ float    s_prob[P];
    __shared__ float   s_warp[8];
    __shared__ int     s_keep;
    __shared__ int     s_cnt;

    // Greedy path: temperature <= 0 -> exact argmax (lowest index wins ties)
    if (temperature <= 0.0f) {
        float best_val = -INFINITY;
        int   best_idx = 0;
        for (int i = tid; i < V; i += 256) {
            const float v = row_logits[i];
            if (v > best_val || (v == best_val && i < best_idx)) {
                best_val = v;
                best_idx = i;
            }
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, offset, WARP_SIZE);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, offset, WARP_SIZE);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        const int lane = tid & (WARP_SIZE - 1);
        const int warp = tid / WARP_SIZE;
        if (lane == 0) {
            s_warp[warp] = best_val;
            s_idx[warp]  = (uint16_t) best_idx;
        }
        __syncthreads();
        if (warp == 0) {
            if (lane < 256 / WARP_SIZE) {
                best_val = s_warp[lane];
                best_idx = (int) s_idx[lane];
            } else {
                best_val = -INFINITY;
                best_idx = V;
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, offset, WARP_SIZE);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, offset, WARP_SIZE);
                if (ov > best_val || (ov == best_val && oi < best_idx)) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
            if (lane == 0) {
                dst[row] = best_idx;
            }
        }
        return;
    }

    const float inv_temp = 1.0f / temperature;

    // 1) Cache scaled logits in registers (P/256 <= 16 regs per thread) and find max_logit & min_logit
    constexpr int EPT = P / 256;
    float         r_val[EPT];
    float         local_max = -INFINITY;
    float         local_min = INFINITY;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int   idx = tid + e * 256;
        const float v   = (idx < V) ? (row_logits[idx] * inv_temp) : -INFINITY;
        r_val[e]        = v;
        if (v > local_max) {
            local_max = v;
        }
        if (idx < V && v < local_min) {
            local_min = v;
        }
    }
    const float max_logit = block_reduce_max_256(local_max, s_warp);
    const float min_logit = -block_reduce_max_256(-local_min, s_warp);

    // 2) Determine tight filter threshold so <= 256 candidates survive (~100% hit rate!):
    //    - Start with cutoff = max_logit - 16.0f (any element below has exp(-16) < 1.1e-7).
    //    - If top_k > 0 && top_k <= 200 and > 256 elements pass cutoff, binary search in
    //      registers (14 iters, ~4 us) to bracket the exact top_k threshold!
    const float cutoff = max_logit - 16.0f;
    float       filter_thresh = cutoff;

    int local_cnt = 0;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        if (r_val[e] >= filter_thresh) {
            local_cnt++;
        }
    }
    int K = block_reduce_sum_int_256(local_cnt, reinterpret_cast<int32_t *>(s_warp));

    if (K > 256 && top_k > 0 && top_k <= 200) {
        float lo = fmaxf(cutoff, min_logit);
        float hi = max_logit;
        for (int it = 0; it < 14; ++it) {
            const float mid = 0.5f * (lo + hi);
            int         c   = 0;
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                if (r_val[e] >= mid) {
                    c++;
                }
            }
            const int tot = block_reduce_sum_int_256(c, reinterpret_cast<int32_t *>(s_warp));
            if (tot >= top_k) {
                lo = mid;
                if (tot <= 256) {
                    K = tot;
                    break;
                }
            } else {
                hi = mid;
            }
        }
        filter_thresh = lo;
        int c2 = 0;
#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            if (r_val[e] >= filter_thresh) {
                c2++;
            }
        }
        K = block_reduce_sum_int_256(c2, reinterpret_cast<int32_t *>(s_warp));
    }

    if (K > 0 && K <= 256) {
        if (tid == 0) {
            s_cnt = 0;
        }
        __syncthreads();

#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            if (r_val[e] >= filter_thresh) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < 256) {
                    s_val[pos] = r_val[e];
                    s_idx[pos] = (uint16_t) (tid + e * 256);
                }
            }
        }
        __syncthreads();

        int P_small = 32;
        if (K > 128) {
            P_small = 256;
        } else if (K > 64) {
            P_small = 128;
        } else if (K > 32) {
            P_small = 64;
        }

        if (tid >= K && tid < P_small) {
            s_val[tid] = -INFINITY;
            s_idx[tid] = (uint16_t) V;
        }
        __syncthreads();

        // Sort compacted candidates descending
        bitonic_sort_desc_small(s_val, s_idx, P_small, tid);

        // Apply top_k mask if active and K > top_k
        if (top_k > 0 && top_k < K) {
            const float thresh = s_val[top_k - 1];
            if (tid < P_small && s_val[tid] < thresh) {
                s_val[tid] = -INFINITY;
            }
            __syncthreads();
        }

        // Compute exponentials & sum_exp
        float e = 0.0f;
        if (tid < P_small && s_val[tid] > -INFINITY) {
            e = expf(s_val[tid] - max_logit);
        }
        if (tid < P_small) {
            s_prob[tid] = e;
        }
        const float sum_exp = block_reduce_sum_256(e, s_warp);

        // Apply top_p nucleus cutoff in descending order
        if (tid == 0) {
            int keep = K;
            if (top_k > 0 && top_k < K) {
                keep = top_k;
                while (keep < K && s_val[keep] > -INFINITY) {
                    keep++;
                }
            }
            if (top_p > 0.0f && top_p < 1.0f && sum_exp > 0.0f) {
                const float inv_sum = 1.0f / sum_exp;
                float       cum     = 0.0f;
                int         p_keep  = 0;
                for (int i = 0; i < keep; ++i) {
                    if (i > 0 && cum >= top_p) {
                        break;
                    }
                    cum += s_prob[i] * inv_sum;
                    p_keep = i + 1;
                }
                keep = p_keep;
            }
            s_keep = keep;
        }
        __syncthreads();

        const int keep_n = s_keep;
        if (tid < P_small && tid >= keep_n) {
            s_prob[tid] = 0.0f;
            s_idx[tid]  = (uint16_t) V;
        }
        __syncthreads();

        // Sort surviving keep_n entries ascending by vocab ID for exact CDF order
        bitonic_sort_idx_asc_small(s_prob, s_idx, P_small, tid);

        float       final_local = (tid < keep_n) ? s_prob[tid] : 0.0f;
        const float final_sum   = block_reduce_sum_256(final_local, s_warp);

        if (tid == 0) {
            const float r      = u * final_sum;
            float       acc    = 0.0f;
            int         chosen = (keep_n > 0) ? (int) s_idx[keep_n - 1] : (V - 1);
            for (int i = 0; i < keep_n; ++i) {
                acc += s_prob[i];
                if (acc >= r) {
                    chosen = (int) s_idx[i];
                    break;
                }
            }
            dst[row] = chosen;
        }
        return;
    }

    // 3) General fallback (K > 256 or K == 0): full P-element bitonic sort
    for (int i = tid; i < P; i += 256) {
        s_val[i] = (i < V) ? (row_logits[i] * inv_temp) : -INFINITY;
        s_idx[i] = (uint16_t) i;
    }
    __syncthreads();

    constexpr int half_P = P / 2;
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            for (int pair = tid; pair < half_P; pair += 256) {
                const int      i          = ((pair & ~mask) << 1) | (pair & mask);
                const int      ixj        = i | j;
                const bool     descending = ((i & k) == 0);
                const float    va         = s_val[i];
                const float    vb         = s_val[ixj];
                const uint16_t ia         = s_idx[i];
                const uint16_t ib         = s_idx[ixj];
                const bool     a_before   = (va > vb) || (va == vb && ia < ib);
                if (descending != a_before) {
                    s_val[i]   = vb;
                    s_val[ixj] = va;
                    s_idx[i]   = ib;
                    s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (top_k > 0 && top_k < V) {
        const float thresh = s_val[top_k - 1];
        for (int i = tid; i < P; i += 256) {
            if (s_val[i] < thresh) {
                s_val[i] = -INFINITY;
            }
        }
        __syncthreads();
    }

    float local_sum = 0.0f;
    for (int i = tid; i < P; i += 256) {
        const float v = s_val[i];
        const float e = (v > -INFINITY) ? expf(v - max_logit) : 0.0f;
        s_prob[i]     = e;
        local_sum += e;
    }
    const float sum_exp = block_reduce_sum_256(local_sum, s_warp);

    if (tid == 0) {
        if (top_p > 0.0f && top_p < 1.0f && sum_exp > 0.0f) {
            const float inv_sum = 1.0f / sum_exp;
            float       cum     = 0.0f;
            int         keep    = 0;
            for (int i = 0; i < V; ++i) {
                if (s_val[i] < cutoff) {
                    break;
                }
                if (i > 0 && cum >= top_p) {
                    break;
                }
                cum += s_prob[i] * inv_sum;
                keep = i + 1;
            }
            s_keep = keep;
        } else {
            s_keep = V;
        }
    }
    __syncthreads();

    for (int i = tid; i < P; i += 256) {
        s_val[i] = 0.0f;
    }
    __syncthreads();

    const int keep_n = s_keep;
    for (int i = tid; i < keep_n; i += 256) {
        const float p = s_prob[i];
        if (p > 0.0f) {
            s_val[s_idx[i]] = p;
        }
    }
    __syncthreads();

    float final_local_sum = 0.0f;
    for (int i = tid; i < V; i += 256) {
        final_local_sum += s_val[i];
    }
    const float final_sum = block_reduce_sum_256(final_local_sum, s_warp);

    if (tid == 0) {
        const float r      = u * final_sum;
        float       acc    = 0.0f;
        int         chosen = V - 1;
        for (int i = 0; i < V; ++i) {
            acc += s_val[i];
            if (acc >= r) {
                chosen = i;
                break;
            }
        }
        dst[row] = chosen;
    }
}

void ggml_cuda_sample_top_kp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // logits [V, N] f32
    const ggml_tensor * src1 = dst->src[1]; // u      [N]    f32
    const ggml_tensor * src2 = dst->src[2]; // params [3, N] f32

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(src2));

    const int     V     = (int) src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * src2_d = (const float *) src2->data;
    int32_t *     dst_d  = (int32_t *) dst->data;

    cudaStream_t stream = ctx.stream();
    const dim3   blocks_num((unsigned int) nrows, 1, 1);
    const dim3   blocks_dim(256, 1, 1);

    if (V <= 2048) {
        sample_top_kp_f32_kernel<2048><<<blocks_num, blocks_dim, 0, stream>>>(src0_d, src1_d, src2_d, dst_d, V);
    } else if (V <= 4096) {
        sample_top_kp_f32_kernel<4096><<<blocks_num, blocks_dim, 0, stream>>>(src0_d, src1_d, src2_d, dst_d, V);
    } else {
        GGML_ABORT("ggml_cuda_sample_top_kp: unsupported vocab size V=%d (>4096)", V);
    }
}
