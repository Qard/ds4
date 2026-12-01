#include "ds4_ergo_weights.h"
#include <stdio.h>
#include <string.h>

static bool bind(const ds4_ergo_checkpoint *checkpoint, int layer,
                 const char *suffix, ds4_ergo_tensor *out, ds4_ergo_dtype dtype,
                 unsigned rank, uint64_t a, uint64_t b, uint64_t c,
                 char *err, size_t errlen) {
    char name[128];
    if (layer < 0) snprintf(name, sizeof(name), "%s", suffix);
    else snprintf(name, sizeof(name), "layers.%d.%s", layer, suffix);
    if (!ds4_ergo_checkpoint_tensor(checkpoint, name, out) ||
        out->dtype != dtype || out->rank != rank || out->shape[0] != a ||
        (rank >= 2 && out->shape[1] != b) || (rank >= 3 && out->shape[2] != c)) {
        snprintf(err, errlen, "Ergo: missing or incompatible tensor %s", name);
        return false;
    }
    return true;
}

bool ds4_ergo_weights_bind(const ds4_ergo_checkpoint *checkpoint,
                           ds4_ergo_weights *out, char *err, size_t errlen) {
    if (!checkpoint || !out) return false;
    const uint64_t hidden = DS4_ERGO_HIDDEN, vocab = DS4_ERGO_VOCAB;
    const uint64_t head = DS4_ERGO_HEAD_DIM, experts = DS4_ERGO_EXPERTS;
    const uint64_t qkv = (DS4_ERGO_HEADS + 2 * DS4_ERGO_KV_HEADS) * head;
    const uint64_t ffn = DS4_ERGO_INTERMEDIATE;
    ds4_ergo_weights weights = {0};
    int layer = -1;
#define BIND(field, name, type, rank, a, b, c) \
    do { \
        if (!bind(checkpoint, layer, name, &(field), type, rank, a, b, c, err, errlen)) \
            return false; \
        if (type != DS4_ERGO_U8) weights.resident_bytes += (field).bytes; \
    } while (0)
#define VECTOR(field, name, length) BIND(field, name, DS4_ERGO_F32, 1, length, 0, 0)
#define MATRIX(field, name, rows, cols) BIND(field, name, DS4_ERGO_BF16, 2, rows, cols, 0)
    BIND(weights.embedding, "tok_embeddings.weight", DS4_ERGO_F32, 2, vocab, hidden, 0);
    MATRIX(weights.output, "output.weight", vocab, hidden);
    VECTOR(weights.output_norm, "norm.weight", hidden);
    for (layer = 0; layer < DS4_ERGO_LAYERS; layer++) {
        ds4_ergo_layer *w = &weights.layers[layer];
        MATRIX(w->qkv, "attention.wqkv.weight", qkv, hidden);
        MATRIX(w->attention_output, "attention.wo.weight", hidden, hidden);
        VECTOR(w->query_norm, "attention.q_norm.weight", head);
        VECTOR(w->key_norm, "attention.k_norm.weight", head);
        VECTOR(w->attention_norm, "attention_norm.weight", hidden);
        VECTOR(w->post_attention_norm, "post_attention_norm.weight", hidden);
        VECTOR(w->attention_gate, "post_attention_residual.scale", hidden);
        VECTOR(w->ffn_norm, "ffn_norm.weight", hidden);
        VECTOR(w->post_ffn_norm, "post_ffn_norm.weight", hidden);
        VECTOR(w->ffn_gate, "post_ffn_residual.scale", hidden);
        if (!layer) {
            MATRIX(w->up, "feed_forward.up.weight", DS4_ERGO_DENSE, hidden);
            MATRIX(w->down, "feed_forward.down.weight", hidden, DS4_ERGO_DENSE);
            continue;
        }
        MATRIX(w->up, "feed_forward.shared_up_proj", DS4_ERGO_SHARED, hidden);
        MATRIX(w->down, "feed_forward.shared_down_proj", hidden, DS4_ERGO_SHARED);
        VECTOR(w->shared_norm, "feed_forward.shared_expert_output_norm.scale", hidden);
        BIND(w->expert_norm, "feed_forward.expert_output_norm.scale", DS4_ERGO_F32, 2, experts, hidden, 0);
        /* Native router is input-major, unlike the other dense matrices. */
        MATRIX(w->router, "feed_forward.gate_kernel", hidden, experts);
        VECTOR(w->router_bias, "feed_forward.router_bias", experts);
        BIND(w->experts.up, "feed_forward.up_proj", DS4_ERGO_U8, 3, experts, ffn, hidden / 2);
        BIND(w->experts.up_scales, "feed_forward.up_proj_scale", DS4_ERGO_U8, 3, experts, ffn, hidden / 32);
        BIND(w->experts.down, "feed_forward.down_proj", DS4_ERGO_U8, 3, experts, hidden, ffn / 2);
        BIND(w->experts.down_scales, "feed_forward.down_proj_scale", DS4_ERGO_U8, 3, experts, hidden, ffn / 32);
    }
#undef MATRIX
#undef VECTOR
#undef BIND
    *out = weights;
    return true;
}
