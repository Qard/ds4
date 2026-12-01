#ifndef DS4_ERGO_RUNTIME_H
#define DS4_ERGO_RUNTIME_H
#include "ds4_ergo_weights.h"

typedef struct {
    uint64_t limit, weights, kv, scratch, expert_arena;
    uint32_t expert_slots;
} ds4_ergo_memory_plan;

uint64_t ds4_ergo_expert_slot_bytes(void);
bool ds4_ergo_plan_memory(uint64_t physical, uint64_t metal_limit,
                          uint64_t resident, uint32_t context,
                          uint64_t expert_limit, ds4_ergo_memory_plan *out);

typedef struct {
    uint64_t qkv, attention_output, query_norm, key_norm;
    uint64_t attention_norm, post_attention_norm, attention_gate;
    uint64_t ffn_norm, post_ffn_norm, ffn_gate;
    uint64_t up, down, shared_norm, expert_norm, router, router_bias;
} ds4_ergo_resident_layer;

typedef struct {
    void *arena;
    uint64_t bytes, gpu_offset, gpu_max_tensor_bytes;
    uint64_t embedding, output, output_norm;
    ds4_ergo_resident_layer layers[DS4_ERGO_LAYERS];
} ds4_ergo_resident;

bool ds4_ergo_resident_load(const ds4_ergo_weights *weights,
                            ds4_ergo_resident *out, char *err, size_t errlen);
bool ds4_ergo_resident_map(const ds4_ergo_resident *resident);
/* Release after the engine has stopped and destroyed its Metal views. */
void ds4_ergo_resident_free(ds4_ergo_resident *resident);

typedef struct ds4_ergo_decoder ds4_ergo_decoder;
ds4_ergo_decoder *ds4_ergo_decoder_create(const ds4_ergo_weights *weights,
    const ds4_ergo_resident *resident, const ds4_ergo_memory_plan *memory,
    uint32_t context, char *err, size_t errlen);
void ds4_ergo_decoder_free(ds4_ergo_decoder *decoder);
void ds4_ergo_decoder_reset(ds4_ergo_decoder *decoder);
/* A failed forward invalidates KV until reset. */
bool ds4_ergo_decoder_eval(ds4_ergo_decoder *decoder, uint32_t token,
                           float *logits, char *err, size_t errlen);
#endif
