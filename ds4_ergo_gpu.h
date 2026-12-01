/* Metal primitives for the Ergo decoder. */
#ifndef DS4_ERGO_GPU_H
#define DS4_ERGO_GPU_H
#include "ds4_gpu.h"
int ds4_gpu_ergo_round_bf16(ds4_gpu_tensor *tensor, uint32_t n);
int ds4_gpu_ergo_relu2(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t n);
int ds4_gpu_ergo_residual(ds4_gpu_tensor *out, const ds4_gpu_tensor *branch,
    const ds4_gpu_tensor *residual, const ds4_gpu_tensor *gate, uint32_t n);
/* One token at absolute pos. Local layers use a window-sized ring; global
 * layers retain all keys. Consume output only after every visible key is
 * populated (normally start at pos zero; long-position probes warm the ring). */
int ds4_gpu_ergo_attention(ds4_gpu_tensor *out, const ds4_gpu_tensor *qkv,
    const ds4_gpu_tensor *qn, const ds4_gpu_tensor *kn,
    ds4_gpu_tensor *q, ds4_gpu_tensor *kc, ds4_gpu_tensor *vc,
    uint32_t heads, uint32_t kv_heads, uint32_t dim, uint32_t pos,
    uint32_t capacity, uint32_t window, float eps, float theta, bool bf16);
#include "ds4_ergo_cache.h"

typedef struct {
    ds4_ergo_tensor up, up_scales, down, down_scales;
} ds4_ergo_expert_weights;

/* Execute the two resident projections and their ReLU² activation. The
 * caller applies per-expert RMS normalization before weighting the route. */
int ds4_gpu_ergo_encode_expert(const void *arena, uint64_t arena_bytes,
    uint64_t up, uint64_t down, uint32_t down_type, uint32_t hidden, uint32_t intermediate,
    const ds4_gpu_tensor *input, ds4_gpu_tensor *mid, ds4_gpu_tensor *output, bool bf16);
int ds4_gpu_ergo_cached_expert(ds4_ergo_cache *cache,
    const void *arena, uint64_t arena_bytes, const ds4_ergo_expert_weights *weights,
    uint32_t layer, uint32_t expert, uint32_t hidden, uint32_t intermediate,
    const ds4_gpu_tensor *input, ds4_gpu_tensor *mid, ds4_gpu_tensor *output, bool bf16);
#endif
