#ifndef DS4_ERGO_WEIGHTS_H
#define DS4_ERGO_WEIGHTS_H

#include "ds4_ergo_gpu.h"

enum {
    DS4_ERGO_LAYERS = 64, DS4_ERGO_HIDDEN = 8192, DS4_ERGO_HEADS = 64,
    DS4_ERGO_KV_HEADS = 8, DS4_ERGO_HEAD_DIM = 128, DS4_ERGO_WINDOW = 512,
    DS4_ERGO_EXPERTS = 256, DS4_ERGO_TOP_K = 8, DS4_ERGO_INTERMEDIATE = 4096,
    DS4_ERGO_VOCAB = 262144, DS4_ERGO_DENSE = 32768, DS4_ERGO_SHARED = 8192
};

typedef struct {
    ds4_ergo_tensor qkv, attention_output, query_norm, key_norm;
    ds4_ergo_tensor attention_norm, post_attention_norm, attention_gate;
    ds4_ergo_tensor ffn_norm, post_ffn_norm, ffn_gate;
    ds4_ergo_tensor up, down, shared_norm, expert_norm, router, router_bias;
    ds4_ergo_expert_weights experts;
} ds4_ergo_layer;

typedef struct {
    ds4_ergo_tensor embedding, output, output_norm;
    ds4_ergo_layer layers[DS4_ERGO_LAYERS];
    uint64_t resident_bytes;
} ds4_ergo_weights;

/* Bind the released 55B-active MXFP4 layout. Output is published only after
 * every required tensor has been validated. The checkpoint owns all fds. */
bool ds4_ergo_weights_bind(const ds4_ergo_checkpoint *checkpoint,
                           ds4_ergo_weights *out, char *err, size_t errlen);
#endif
