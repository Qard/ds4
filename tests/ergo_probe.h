/* Experimental Ergo block primitives, not a model-loading API. */
#ifndef DS4_ERGO_PROBE_H
#define DS4_ERGO_PROBE_H
#include "../ds4_gpu.h"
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
    uint32_t capacity, uint32_t window, float eps, float theta);
#endif
